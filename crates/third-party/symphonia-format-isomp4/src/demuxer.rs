// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use symphonia_core::codecs::CodecParameters;
use symphonia_core::support_format;

use symphonia_core::errors::{
    Error, Result, SeekErrorKind, decode_error, seek_error, unsupported_error,
};
use symphonia_core::formats::prelude::*;
use symphonia_core::formats::TrackType;
use symphonia_core::formats::probe::{ProbeFormatData, ProbeableFormat, Score, Scoreable};
use symphonia_core::formats::well_known::FORMAT_ID_ISOMP4;
use symphonia_core::io::*;
use symphonia_core::meta::{Metadata, MetadataLog};
use symphonia_core::units::Time;

use std::collections::HashMap;
use std::io::{Read, Write, Seek, SeekFrom};
use std::num::NonZero;
use std::sync::Arc;

use crate::atoms::{AtomError, AtomIterator, AtomType, ReadAtom};
use crate::atoms::{FtypAtom, MetaAtom, MoofAtom, MoovAtom, SidxAtom, TrakAtom};
use crate::stream::*;

use log::{debug, info, trace, warn};

/// Seekable request-scoped storage used for duplicate batch track ordinals.
pub trait BatchTrackStorage: Read + Write + Seek + Send + Sync {}
impl<T: Read + Write + Seek + Send + Sync> BatchTrackStorage for T {}

const ISOMP4_FORMAT_INFO: FormatInfo = FormatInfo {
    format: FORMAT_ID_ISOMP4,
    short_name: "isomp4",
    long_name: "ISO Base Media File Format",
};

#[derive(Clone, Copy)]
pub struct TrackState {
    /// The track number.
    track_num: usize,
    /// The track ID.
    track_id: u32,
    /// The current segment.
    cur_seg: usize,
    /// The current sample index relative to the track.
    next_sample: u32,
    /// The current sample byte position relative to the start of the track.
    next_sample_pos: u64,
}

impl TrackState {
    pub fn make(track_num: usize, trak: &TrakAtom, timespan: &TimeSpan) -> (Self, Track) {
        let mut track = Track::new(trak.tkhd.id);

        // Create the codec parameters using the sample description atom.
        if let Some(codec_params) = trak.mdia.minf.stbl.stsd.make_codec_params() {
            track.with_codec_params(codec_params);
        }

        // Populate timing information.
        track
            .with_time_base(TimeBase::from_recip(timespan.timescale))
            .with_duration(timespan.duration);

        // If the track is an audio track, and the timescale is equal to the sample rate, then the
        // number of frames is equal to the duration. This is the case for almost all audio tracks.
        // If not, there is no generic, low overhead, & precise way to determine the number of
        // frames.
        if let Some(CodecParameters::Audio(audio)) = &track.codec_params {
            if let Some(sample_rate) = audio.sample_rate {
                if sample_rate == timespan.timescale.get() {
                    track.with_num_frames(timespan.duration.get());
                }
            }
        }

        let state = Self {
            track_num,
            track_id: trak.tkhd.id,
            cur_seg: 0,
            next_sample: 0,
            next_sample_pos: 0,
        };

        (state, track)
    }
}

/// Information regarding the next sample.
#[derive(Debug)]
struct NextSampleInfo {
    /// The track number of the next sample.
    track_num: usize,
    /// The track id.
    track_id: u32,
    /// The timestamp of the next sample.
    ts: Timestamp,
    /// The timestamp expressed in seconds.
    time: Time,
    /// The duration of the next sample.
    dur: Duration,
    /// The segment containing the next sample.
    seg_idx: usize,
}

/// Information regarding a sample.
#[derive(Debug)]
struct SampleDataInfo {
    /// The position of the sample in the track.
    pos: u64,
    /// The length of the sample.
    len: u32,
}

/// A representation of time, defining a duration relative to a specific frequency
#[derive(Clone, Copy, Debug)]
pub struct TimeSpan {
    pub timescale: NonZero<u32>,
    pub duration: Duration,
}

impl Default for TimeSpan {
    fn default() -> Self {
        Self { timescale: NonZero::new(1).expect("1 is non-zero"), duration: Duration::ZERO }
    }
}

impl TimeSpan {
    pub fn new(timescale: NonZero<u32>, duration: Duration) -> Self {
        TimeSpan { timescale, duration }
    }
}

/// Replay a bounded prefix to calculate one reference ID's SIDX timespan.
/// All entries are parsed on their original pass; this pass keeps one scalar.
fn replay_sidx_timespan(
    it: &mut AtomIterator<MediaSourceStream<'_>>, start: u64, end: u64, id: u32,
) -> Result<Option<TimeSpan>> {
    Ok(it.replay_range(start, end, |cursor| {
        let mut span: Option<TimeSpan> = None;
        while let Some(header) = cursor.next_header()? {
            if header.atom_type() != AtomType::SegmentIndex { continue; }
            let sidx = cursor.read_atom::<SidxAtom>()?;
            if sidx.reference_id != id { continue; }
            let value = span.get_or_insert(TimeSpan::new(sidx.timescale, Duration::ZERO));
            if value.timescale != sidx.timescale {
                return Err(Error::Unsupported("isomp4: different sidx timescale for the same track").into());
            }
            value.duration = value.duration.checked_add(Duration::new(sidx.total_duration))
                .ok_or(Error::DecodeError("isomp4: sidx total duration overflow"))?;
        }
        Ok(span)
    })?)
}

/// Find the earliest deterministic SIDX failure before the normal parse reaches it.
/// The first walk determines the normal top-level scan horizon; subsequent
/// min-greater walks use O(1) state per distinct reference ID.
fn preflight_sidx(
    it: &mut AtomIterator<MediaSourceStream<'_>>, start: u64, end: u64,
) -> Result<Option<(u64, Error)>> {
    let (horizon, mut earliest) = it.replay_range(start, end, |cursor| {
        cursor.ensure_header_seekback();
        let mut seen_ftyp = false;
        let mut seen_moov = false;
        let mut semantic = None;
        loop {
            let next_position = cursor.next_header_start();
            let header = match cursor.next_header() {
                Ok(Some(header)) => header,
                Ok(None) => break,
                Err(AtomError::Other(Error::IoError(error))) => {
                    if error.kind() == std::io::ErrorKind::UnexpectedEof
                        && cursor.truncated_extended_header_at_end(next_position, end)? {
                        return Ok((next_position, semantic));
                    }
                    return Err(error.into());
                }
                Err(_) => return Ok((next_position, semantic)),
            };
            let position = header.pos();
            match header.atom_type() {
                AtomType::FileType => seen_ftyp = true,
                AtomType::Movie => seen_moov = true,
                AtomType::MediaData | AtomType::MovieFragment if seen_ftyp && seen_moov => {
                    return Ok((position, semantic));
                }
                AtomType::SegmentIndex => {
                    if let Err(err) = cursor.read_atom::<SidxAtom>() {
                        let err: Error = err.into();
                        if matches!(err, Error::IoError(_)) { return Err(err.into()); }
                        semantic = Some((position, err));
                        return Ok((position, semantic));
                    }
                }
                _ => (),
            }
        }
        Ok((cursor.structural_position(), semantic))
    })?;
    let mut lower = None;
    loop {
        let (next, failure) = it.replay_range(start, horizon, |cursor| {
            let mut next: Option<u32> = None;
            let mut span: Option<TimeSpan> = None;
            let mut failure = None;
            while let Some(header) = cursor.next_header()? {
                if header.atom_type() != AtomType::SegmentIndex { continue; }
                let position = header.pos();
                let sidx = cursor.read_atom::<SidxAtom>()?;
                if lower.is_some_and(|lower| sidx.reference_id <= lower) { continue; }
                if next.is_none_or(|id| sidx.reference_id < id) {
                    next = Some(sidx.reference_id);
                    span = Some(TimeSpan::new(sidx.timescale, Duration::ZERO));
                    failure = None;
                }
                if next != Some(sidx.reference_id) { continue; }
                let current = span.as_mut().expect("candidate span");
                if failure.is_none() {
                    if current.timescale != sidx.timescale {
                        failure = Some((position, Error::Unsupported("isomp4: different sidx timescale for the same track")));
                    } else if let Some(duration) = current.duration.checked_add(Duration::new(sidx.total_duration)) {
                        current.duration = duration;
                    } else {
                        failure = Some((position, Error::DecodeError("isomp4: sidx total duration overflow")));
                    }
                }
            }
            Ok((next, failure))
        })?;
        if let Some(failure) = failure {
            if earliest.as_ref().is_none_or(|(position, _)| failure.0 < *position) {
                earliest = Some(failure);
            }
        }
        match next {
            Some(u32::MAX) | None => break,
            Some(id) => lower = Some(id),
        }
    }
    Ok(earliest)
}

/// ISO Base Media File Format (MP4, M4A, MOV, etc.) demultiplexer.
///
/// `IsoMp4Reader` implements a demuxer for the ISO Base Media File Format.
pub struct IsoMp4Reader<'s> {
    iter: AtomIterator<MediaSourceStream<'s>>,
    media_info: MediaInfo,
    tracks: Vec<Track>,
    metadata: MetadataLog,
    /// Segments of the movie. Sorted in ascending order by sequence number.
    segs: Vec<Box<dyn StreamSegment>>,
    retain_consumed_segments: bool,
    deferred_tables: bool,
    selected_track: Option<u32>,
    packet_terminal: bool,
    batch_storage: Option<Box<dyn BatchTrackStorage>>,
    batch_track_count: Option<usize>,
    batch_pcm_frame_bytes: Option<u64>,
    batch_pcm: Option<BatchPcm>,
    pending_pcm: Option<PendingPcm>,
    sample_tables: Vec<TrackTables>,
    batch_table_cache: Option<TrackTables>,
    /// State tracker for each track.
    track_states: Vec<TrackState>,
    /// Optional, movie extends atom used for fragmented streams.
    moov: Arc<MoovAtom>,
}

struct BatchInit {
    track: Track,
    single_state: Option<TrackState>,
    storage: Option<Box<dyn BatchTrackStorage>>,
    count: usize,
    pcm_frame_bytes: Option<u64>,
}

struct BatchPcm {
    track_id: u32,
    frame_bytes: u64,
    max_frames: u64,
    require_complete_frames: bool,
}

struct PendingPcm {
    track_id: u32,
    pos: u64,
    packet_len: u64,
    total_frames: u64,
    consumed_frames: u64,
    pts: Timestamp,
    duration: Duration,
}

const SZ_BLOCK: u32 = 1024;

#[derive(Default)]
struct TableBlock {
    offset: Option<u64>,
    bytes: Box<[u8]>,
}

impl TableBlock {
    fn record(&mut self, iter: &mut AtomIterator<MediaSourceStream<'_>>,
        first: u64, index: u32, count: u32, width: u32) -> Result<&[u8]> {
        if index >= count {
            return decode_error("isomp4: missing source-backed table entry");
        }
        let block_first = (index / SZ_BLOCK) * SZ_BLOCK;
        let offset = first + u64::from(block_first) * u64::from(width);
        let width = usize::try_from(width).map_err(|_| Error::DecodeError("table width exceeds usize"))?;
        if self.offset != Some(offset) {
            let count = usize::try_from((count - block_first).min(SZ_BLOCK))
                .map_err(|_| Error::DecodeError("table block count exceeds usize"))?;
            let bytes = count * width;
            self.bytes = iter.read_packet_at(offset, bytes)?;
            self.offset = Some(offset);
        }
        let index = usize::try_from(index - block_first)
            .map_err(|_| Error::DecodeError("table block index exceeds usize"))?;
        let pos = index * width;
        self.bytes.get(pos..pos + width).ok_or(Error::DecodeError("invalid table block"))
    }

    fn read(&mut self, iter: &mut AtomIterator<MediaSourceStream<'_>>,
        first: u64, index: u32, count: u32, width: u32) -> Result<u64> {
        let record = self.record(iter, first, index, count, width)?;
        match width {
            4 => Ok(u64::from(u32::from_be_bytes(record.try_into().expect("read a full u32")))),
            8 => Ok(u64::from_be_bytes(record.try_into().expect("read a full u64"))),
            _ => decode_error("unexpected mp4 table width"),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BatchDescriptor {
    pub timescale: NonZero<u32>,
    pub stts: (u64, u32),
    pub total_duration: u64,
    pub stsc: (u64, u32),
    pub sample_count: u32,
    pub sample_size: (bool, u64, u32),
    pub chunk_offsets: Option<(u64, u32, u32)>,
    pub trex: Option<(u32, u32, u32, u32, u32)>,
}

impl BatchDescriptor {
    fn from_track(trak: &TrakAtom, track: &Track, trex: Option<&crate::atoms::TrexAtom>) -> Result<Self> {
        use crate::atoms::stsz::SampleSize;
        let stbl = &trak.mdia.minf.stbl;
        let sample_size = match stbl.stsz.sample_sizes {
            SampleSize::Constant(size) => (false, u64::from(size), stbl.stsz.sample_count),
            SampleSize::Source { start, count } => (true, start, count),
            SampleSize::Variable(_) => return decode_error("isomp4: expected source-backed sample sizes"),
        };
        let chunk_offsets = if let Some(stco) = &stbl.stco {
            Some(stco.source.map(|(start, count)| (start, count, 4))
                .ok_or(Error::DecodeError("isomp4: expected source-backed chunk offsets"))?)
        } else if let Some(co64) = &stbl.co64 {
            Some(co64.source.map(|(start, count)| (start, count, 8))
                .ok_or(Error::DecodeError("isomp4: expected source-backed chunk offsets"))?)
        } else { None };
        Ok(Self {
            timescale: track.time_base.ok_or(Error::DecodeError("isomp4: missing track timebase"))?.denom,
            stts: stbl.stts.source.ok_or(Error::DecodeError("isomp4: expected source-backed timing"))?,
            total_duration: stbl.stts.total_duration,
            stsc: stbl.stsc.source.ok_or(Error::DecodeError("isomp4: expected source-backed chunks"))?,
            sample_count: stbl.stsz.sample_count,
            sample_size,
            chunk_offsets,
            trex: trex.map(|trex| (trex.track_id, trex.default_sample_desc_idx,
                trex.default_sample_duration, trex.default_sample_size, trex.default_sample_flags)),
        })
    }
}

#[derive(Default)]
struct TrackTables {
    blocks: [TableBlock; 2],
    tab: [Option<u64>; 2],
    chunk_run: Option<ChunkRun>,
    timing: TimingCursor,
    active_run: TableBlock,
    run_clock: Option<RunClock>,
    fragment_cursor: Option<FragmentCursor>,
    sequence: Option<SequenceInfo>,
    sequence_previous: Option<SequenceInfo>,
    sequence_for_previous: bool,
    descriptor: Option<BatchDescriptor>,

}

impl TrackTables {
    fn read(
        &mut self,
        iter: &mut AtomIterator<MediaSourceStream<'_>>,
        start: u64,
        index: u32,
        count: u32,
        width: u32,
    ) -> Result<u64> {
        let slot = match self.tab.iter().position(|table| *table == Some(start)) {
            Some(slot) => slot,
            None => {
                let slot = self.tab.iter().position(Option::is_none).unwrap_or(0);
                self.tab[slot] = Some(start);
                self.blocks[slot] = TableBlock::default();
                slot
            }
        };
        self.blocks[slot].read(iter, start, index, count, width)
    }
}

struct ChunkRun {
    start: u64,
    index: u32,
    current: crate::atoms::stsc::StscEntry,
    next: Option<crate::atoms::stsc::StscEntry>,
}

struct ReaderTables<'a, 's> {
    tables: &'a mut TrackTables,
    iter: &'a mut AtomIterator<MediaSourceStream<'s>>,
}

fn chunk_run_at(
    iter: &mut AtomIterator<MediaSourceStream<'_>>,
    start: u64,
    index: u32,
) -> Result<crate::atoms::stsc::StscEntry> {
    let location = start + u64::from(index) * 12;
    let bytes = iter.read_packet_at(location, 12)?;
    let get = |offset| u32::from_be_bytes(bytes[offset..offset + 4].try_into().expect("read full entry"));
    Ok(crate::atoms::stsc::StscEntry::new(get(0), get(4), get(8))?)
}

struct RunClock {
    start: u64,
    prefix_sample: u32,
    prefix_time: u64,
}

struct FragmentCursor {
    start: u64,
    next_atom: u64,
    following_sample: u32,
    following_time: u64,
    following_byte: u64,
    current: Option<crate::stream::LocatedRun>,
    current_start: Option<u64>,
}

impl crate::stream::TableLookup for ReaderTables<'_, '_> {
    fn sequence_info(&self) -> Option<SequenceInfo> {
        if self.tables.sequence_for_previous { self.tables.sequence_previous } else { self.tables.sequence }
    }
    fn batch_descriptor(&self) -> Option<BatchDescriptor> { self.tables.descriptor }
    fn batch_timing(&mut self, start: u64, count: u32, sample: u32) -> Result<Option<SampleTiming>> {
        self.tables.timing.sample(self.iter, start, count, sample)
    }
    fn fixed(&mut self, start: u64, index: u32, count: u32, width: u32) -> Result<u64> {
        self.tables.read(self.iter, start, index, count, width)
    }

    fn run_value(&mut self, run: crate::atoms::trun::RunFields, sample: u32,
        offset: usize) -> Result<u32> {
        let record = self.tables.active_run.record(self.iter, run.start, sample, run.count, run.width)?;
        let bytes = record.get(offset..offset + 4).ok_or(Error::DecodeError("invalid trun field"))?;
        Ok(u32::from_be_bytes(bytes.try_into().expect("validated field width")))
    }

    fn run_time(&mut self, run: crate::atoms::trun::RunFields, sample: u32) -> Result<(u64, u32)> {
        let offset = run.duration_offset.ok_or(Error::DecodeError("missing trun duration"))?;
        let mut clock = match self.tables.run_clock.take() {
            Some(clock) if clock.start == run.start && clock.prefix_sample <= sample => clock,
            _ => RunClock { start: run.start, prefix_sample: 0, prefix_time: 0 },
        };
        while clock.prefix_sample < sample {
            let duration = self.run_value(run, clock.prefix_sample, offset)?;
            clock.prefix_sample += 1;
            clock.prefix_time = clock.prefix_time.checked_add(u64::from(duration))
                .ok_or(Error::DecodeError("trun duration overflow"))?;
        }
        let time = clock.prefix_time;
        self.tables.run_clock = Some(clock);
        Ok((time, self.run_value(run, sample, offset)?))
    }

    fn fragment_run(&mut self, track: crate::stream::FragmentRuns, sample: u32)
        -> Result<Option<crate::stream::LocatedRun>> {
        let reset = self.tables.fragment_cursor.as_ref().is_none_or(|cursor| {
            cursor.start != track.range.start || cursor.current.as_ref().is_some_and(|run| sample < run.first_sample)
        });
        if reset {
            self.tables.fragment_cursor = Some(FragmentCursor {
                start: track.range.start, next_atom: track.range.start, following_sample: 0,
                following_time: 0, following_byte: track.base_pos, current: None, current_start: None,
            });
        }
        let cursor = self.tables.fragment_cursor.as_mut().expect("initialized");
        while cursor.current.is_none() || sample >= cursor.following_sample {
            let current_start = cursor.next_atom;
            let Some((run, next)) = self.iter.next_deferred_run(current_start, track.range.end)?
            else { return Ok(None) };
            let first_byte = match run.data_offset {
                Some(offset) => track.base_pos.checked_add_signed(i64::from(offset))
                    .ok_or(Error::DecodeError("isomp4: invalid signed run byte offset"))?,
                None => cursor.following_byte,
            };
            let first_sample = cursor.following_sample;
            let first_time = cursor.following_time;
            cursor.next_atom = next;
            cursor.following_sample += run.sample_count;
            cursor.following_time += run.total_duration(track.default_dur);
            cursor.following_byte = first_byte.checked_add(run.total_size(track.default_size))
                .ok_or(Error::DecodeError("isomp4: run byte offset overflow"))?;
            cursor.current = Some(crate::stream::LocatedRun { run, first_sample, first_time, first_byte });
            cursor.current_start = Some(current_start);
        }
        Ok(cursor.current.clone())
    }

    fn chunk_run(
        &mut self, start: u64, count: u32, sample: u32,
    ) -> Result<Option<crate::atoms::stsc::StscEntry>> {
        if count == 0 {
            return Ok(None);
        }
        let reset = self.tables.chunk_run.as_ref().is_none_or(|run| {
            run.start != start || (run.index != 0 && sample <= run.current.first_sample)
        });
        if reset {
            let current = chunk_run_at(self.iter, start, 0)?;
            let next = if count > 1 {
                Some(chunk_run_at(self.iter, start, 1)?.after(current)?)
            } else {
                None
            };
            self.tables.chunk_run = Some(ChunkRun { start, index: 0, current, next });
        }
        let run = self.tables.chunk_run.as_mut().expect("initialized above");
        while let Some(next) = run.next {
            if next.first_sample >= sample {
                break;
            }
            run.current = next;
            run.index += 1;
            run.next = if run.index + 1 < count {
                Some(chunk_run_at(self.iter, start, run.index + 1)?.after(next)?)
            } else {
                None
            };
        }
        Ok(Some(run.current))
    }
}

#[derive(Default)]
struct TimingCursor {
    block: TableBlock,
    index: u32,
    first_sample: u64,
    first_ts: u64,
    count: u32,
    delta: u32,
    loaded: bool,
}

impl TimingCursor {
    fn sample(&mut self, iter: &mut AtomIterator<MediaSourceStream<'_>>, start: u64, count: u32, sample: u32) -> Result<Option<crate::stream::SampleTiming>> {
        let sample = u64::from(sample);
        if sample < self.first_sample { *self = Self::default(); }
        loop {
            if !self.loaded {
                if self.index >= count { return Ok(None); }
                let entry = self.block.read(iter, start, self.index, count, 8)?;
                let [a, b, c, d, e, f, g, h] = entry.to_be_bytes();
                self.count = u32::from_be_bytes([a, b, c, d]);
                self.delta = u32::from_be_bytes([e, f, g, h]);
                self.loaded = true;
            }
            let end = self.first_sample.checked_add(u64::from(self.count)).ok_or(Error::DecodeError("isomp4: stts sample overflow"))?;
            if sample < end {
                let ts = self.first_ts.checked_add((sample - self.first_sample) * u64::from(self.delta)).ok_or(Error::DecodeError("isomp4: stts timestamp overflow"))?;
                return Ok(Some(crate::stream::SampleTiming { ts, dur: self.delta }));
            }
            self.first_ts = self.first_ts.checked_add(u64::from(self.count) * u64::from(self.delta)).ok_or(Error::DecodeError("isomp4: stts timestamp overflow"))?;
            self.first_sample = end;
            self.index += 1;
            self.loaded = false;
        }
    }
}


impl<'s> IsoMp4Reader<'s> {
    pub fn try_new(mss: MediaSourceStream<'s>, opts: FormatOptions) -> Result<Self> {
        Self::try_new_with_table_storage(mss, opts, false)
    }

    pub fn try_new_with_table_storage(
        mss: MediaSourceStream<'s>,
        opts: FormatOptions,
        defer_sizes: bool,
    ) -> Result<Self> {
        Self::try_new_inner(mss, opts, defer_sizes, None)
    }

    /// Open a seekable batch source and select the first known audio codec.
    /// The factory is called only if more than one ordinal has its track ID.
    pub fn try_new_batch_with_storage<F>(
        mss: MediaSourceStream<'s>, opts: FormatOptions, factory: F,
    ) -> Result<Self>
    where F: FnOnce() -> Result<Box<dyn BatchTrackStorage>> {
        if !mss.is_seekable() {
            return unsupported_error("isomp4: batch source must be seekable");
        }
        let mut factory = Some(factory);
        let mut open_storage = || {
            let factory = factory.take().ok_or(Error::DecodeError("isomp4: storage factory already used"))?;
            factory()
        };
        let mut reader = Self::try_new_inner(mss, opts, true, Some(&mut open_storage))?;
        let id = reader.first_track_known_codec(TrackType::Audio)
            .ok_or(Error::Unsupported("no audio track"))?.id;
        reader.select_for_batch(id)?;
        Ok(reader)
    }

    fn try_new_inner(
        mut mss: MediaSourceStream<'s>,
        opts: FormatOptions,
        defer_sizes: bool,
        mut batch_factory: Option<&mut dyn FnMut() -> Result<Box<dyn BatchTrackStorage>>>,
    ) -> Result<Self> {
        let select_source_tracks = batch_factory.is_some();
        // To get to beginning of the atom.
        mss.seek_buffered_rel(-4);

        let is_seekable = mss.is_seekable();
        let scan_start = mss.pos();

        let mut ftyp = None;
        let mut moov = None;

        // Get the total length of the stream, if possible.
        let total_len = if is_seekable {
            let pos = mss.pos();
            let len = mss.seek(SeekFrom::End(0))?;
            mss.seek(SeekFrom::Start(pos))?;
            info!("stream is seekable with len={len} bytes.");
            Some(len)
        }
        else {
            None
        };

        let mut metadata = opts.external_data.metadata.unwrap_or_default();

        // Parse all atoms if the stream is seekable, otherwise parse all atoms up-to the mdat atom.
        let mut it = AtomIterator::new(mss, total_len);
        if defer_sizes {
            it.use_deferred_sample_sizes();
        }
        if select_source_tracks { it.select_audio_metadata(); }
        // Maps each track id to its cumulative duration (TimeSpan) as parsed from the segment
        // index.
        let mut sidx_timespans: HashMap<u32, TimeSpan> = HashMap::new();
        let mut has_sidx = false;
        let mut sidx_failure = if select_source_tracks {
            preflight_sidx(&mut it, scan_start, total_len.expect("seekable batch source"))?
        } else { None };

        while let Some(header) = it.next_header()? {
            // Top-level atoms.
            match header.atom_type() {
                AtomType::FileType => {
                    ftyp = Some(it.read_atom::<FtypAtom>()?);
                }
                AtomType::Movie => {
                    moov = Some(if select_source_tracks {
                        it.read_atom_using(MoovAtom::read_for_batch)?
                    } else {
                        it.read_atom::<MoovAtom>()?
                    });
                }
                AtomType::SegmentIndex => {
                    has_sidx = true;
                    let position = header.pos();
                    let sidx = it.read_atom::<SidxAtom>()?;
                    if select_source_tracks {
                        if sidx_failure.as_ref().is_some_and(|(at, _)| *at == position) {
                            return Err(sidx_failure.take().expect("matched failure").1);
                        }
                    } else {
                        let sidx_timespan = sidx_timespans.entry(sidx.reference_id)
                            .or_insert(TimeSpan::new(sidx.timescale, Duration::ZERO));
                        if sidx_timespan.timescale != sidx.timescale {
                            return unsupported_error("isomp4: different sidx timescale for the same track");
                        }
                        sidx_timespan.duration = sidx_timespan.duration
                            .checked_add(Duration::new(sidx.total_duration))
                            .ok_or(Error::DecodeError("isomp4: sidx total duration overflow"))?;
                    }
                }
                AtomType::MediaData | AtomType::MovieFragment => {
                    // The mdat atom contains the codec bitstream data. For fragmented streams, a
                    // moof + mdat pair is required. If the ftyp and moov atoms have been read, then
                    // the top-level atom scan can exit here and begin playback immediately as an
                    // optimization. If not, then the scan must continue.
                    //
                    // The scan must also exit if the source is unseekable because in that case
                    // the format reader cannot skip past these atoms without dropping packets.
                    let is_playable = moov.is_some() && ftyp.is_some();

                    if is_playable || !is_seekable {
                        if !is_playable {
                            warn!("mp4 is not streamable.");
                        }
                        break;
                    }
                }
                AtomType::Meta => {
                    if it.omit_user_metadata() {
                        // Ancillary metadata is not consumed by the seekable batch adapter.
                        it.skip_atom()?;
                    }
                    else {
                        let mut meta = it.read_atom::<MetaAtom>()?;
                        if let Some(rev) = meta.take_metadata() {
                            metadata.push(rev);
                        }
                    }
                }
                AtomType::Free => (),
                AtomType::Skip => (),
                _ => {
                    info!("skipping top-level atom: {:?}.", header.atom_type());
                }
            }
        }

        let scan_end = it.structural_position();

        if ftyp.is_none() {
            return unsupported_error("isomp4: missing ftyp atom");
        }

        if moov.is_none() {
            return unsupported_error("isomp4: missing moov atom");
        }

        // If the top-level atom scan iterated across the entire source (e.g., if moov was the last
        // atom), then the iterator must return to the first moof or mdat atom. This is only
        // possible if the source is seekable. If it's not, then the media will be effectively
        // unplayable.
        if is_seekable && it.pending().is_none() {
            let mut mss = it.into_inner();
            mss.seek(SeekFrom::Start(0))?;

            it = AtomIterator::new(mss, total_len);
            if defer_sizes {
                it.use_deferred_sample_sizes();
            }
            if select_source_tracks { it.select_audio_metadata(); }

            while let Some(header) = it.next_header()? {
                if let AtomType::MovieFragment | AtomType::MediaData = header.atom_type() {
                    break;
                }
            }
        }

        // Fragments (moof + mdat pairs) are streamed. So if the pending atom is a moof, seek the
        // iterator to the start of the moof atom.
        if let Some(atom) = it.pending() {
            if atom.atom_type() == AtomType::MovieFragment {
                it.seek_atom_start()?;
            }
        }

        let mut moov = moov.expect("moov is checked for None above");

        if moov.is_fragmented() {
            if has_sidx {
                info!("stream is segmented with a segment index.");
            }
            else {
                info!("stream is segmented without a segment index.");
            }
        }

        if let Some(rev) = moov.take_metadata() {
            metadata.push(rev);
        }

        // Validate the original counts before reducing to the selected cohort.
        if let Some(mvex) = &moov.mvex {
            if moov.original_trex_count.unwrap_or(mvex.trexs.len())
                != moov.original_track_count.unwrap_or(moov.traks.len()) {
                return decode_error("isomp4: mvex and moov track number mismatch");
            }
        }
        let batch_sidx_span = if select_source_tracks && moov.is_fragmented() {
            match moov.batch_selected {
                Some(id) => replay_sidx_timespan(&mut it, scan_start, scan_end, id)?,
                None => None,
            }
        } else { None };
        let batch_init = if let Some(factory) = batch_factory.as_mut() {
            Some(Self::prepare_batch_cohort(&mut it, &mut moov, batch_sidx_span, &mut **factory)?)
        } else { None };
        let mut tracks = Vec::with_capacity(if select_source_tracks { 1 } else { moov.traks.len() });
        let mut track_states = Vec::with_capacity(if select_source_tracks { 1 } else { moov.traks.len() });
        let (batch_storage, batch_track_count, batch_pcm_frame_bytes) = if let Some(init) = batch_init {
            tracks.push(init.track);
            if let Some(state) = init.single_state { track_states.push(state); }
            let count = if init.storage.is_some() { Some(init.count) } else { None };
            (init.storage, count, init.pcm_frame_bytes)
        } else {
        for (t, trak) in moov.traks.iter().enumerate() {
            // Determine the timespan of the track.
            let timespan = if moov.is_fragmented() {
                // If fragmented, prefer the duration from the sidx, if it is provided. Otherwise,
                // fallback to the mdhd.
                let sidx_span = sidx_timespans.get(&trak.tkhd.id)
                    .map(|span| TimeSpan::new(span.timescale, span.duration));
                sidx_span.unwrap_or_else(|| {
                    TimeSpan::new(trak.mdia.mdhd.timescale, trak.mdia.mdhd.duration.into())
                })
            }
            else {
                // If non-fragmented, use the total duration (media timescale) from the track's
                // stts atom. Since edits are not currently supported, this is the duration of all
                // samples that will be yielded.
                //
                // TODO: Support edits. Once supported, prefer the tkhd duration.
                let duration = Duration::from(trak.mdia.minf.stbl.stts.total_duration);

                TimeSpan::new(trak.mdia.mdhd.timescale, duration)
            };

            let (track_state, track) = TrackState::make(t, trak, &timespan);

            tracks.push(track);
            track_states.push(track_state);
        }

            (None, None, None)
        };

        let moov = Arc::new(moov);
        let segs: Vec<Box<dyn StreamSegment>> = if batch_storage.is_some() {
            let all_ended = !moov.is_fragmented() && moov.batch_all_tracks_ended.unwrap_or(false);
            vec![Box::new(BatchMoovSegment::new(all_ended))]
        } else { vec![Box::new(MoovSegment::new(moov.clone()))] };

        // Populate media information.
        let mut media_info = MediaInfo::new();
        media_info.with_time_base(TimeBase::from_recip(moov.mvhd.timescale));
        media_info.with_duration(Duration::new(moov.mvhd.duration));

        let sample_tables = if batch_storage.is_some() { Vec::new() }
            else { (0..tracks.len()).map(|_| TrackTables::default()).collect() };
        let batch_table_cache = if batch_storage.is_some() { Some(TrackTables::default()) } else { None };
        Ok(IsoMp4Reader {
            iter: it,
            media_info,
            tracks,
            metadata,
            track_states,
            segs,
            retain_consumed_segments: true,
            deferred_tables: defer_sizes && is_seekable,
            selected_track: None,
            packet_terminal: false,
            batch_storage,
            batch_track_count,
            batch_pcm_frame_bytes,
            batch_pcm: None,
            pending_pcm: None,
            sample_tables,
            batch_table_cache,
            moov,
        })
    }

    /// Releases consumed fragment history and disallows timestamp seeks.
    /// Underlying byte seeks remain available for interleaved packets.
    pub fn read_sequentially(&mut self) {
        self.retain_consumed_segments = false;
    }

    /// Walks source-backed fragments for one explicitly chosen track.
    pub fn select_for_batch(&mut self, track_id: u32) -> Result<()> {
        if !self.deferred_tables || self.tracks.iter().all(|track| track.id != track_id) {
            return unsupported_error("isomp4: selected-track batch requires a seekable source");
        }
        self.selected_track = Some(track_id);
        self.read_sequentially();
        Ok(())
    }

    fn write_initial_batch_record(
        storage: &mut dyn BatchTrackStorage, index: usize, state: TrackState,
        descriptor: BatchDescriptor, source_ordinal: usize,
    ) -> Result<()> {
        Self::write_track_record(storage, index, state)?;
        let tables = TrackTables { descriptor: Some(descriptor), ..Default::default() };
        let mut bytes = Self::encode_table_state(&tables)?;
        let ordinal = u64::try_from(source_ordinal).map_err(|_| Error::DecodeError("isomp4: source ordinal overflow"))?;
        bytes[59 * 8..60 * 8].copy_from_slice(&ordinal.to_be_bytes());
        storage.write_all(&bytes)?;
        Ok(())
    }

    fn batch_source_ordinal(storage: &mut dyn BatchTrackStorage, index: usize) -> Result<u64> {
        let offset = Self::track_record_offset(index)?.checked_add(32 + 59 * 8)
            .ok_or(Error::DecodeError("isomp4: source ordinal offset overflow"))?;
        storage.seek(SeekFrom::Start(offset))?;
        let mut bytes = [0u8; 8];
        storage.read_exact(&mut bytes)?;
        Ok(u64::from_be_bytes(bytes))
    }

    fn batch_write_trex(storage: &mut dyn BatchTrackStorage, index: usize, trex: &crate::atoms::TrexAtom) -> Result<()> {
        let offset = Self::track_record_offset(index)?.checked_add(32 + 53 * 8)
            .ok_or(Error::DecodeError("isomp4: trex record offset overflow"))?;
        storage.seek(SeekFrom::Start(offset))?;
        for value in [1, u64::from(trex.track_id), u64::from(trex.default_sample_duration),
            u64::from(trex.default_sample_size), u64::from(trex.default_sample_desc_idx), u64::from(trex.default_sample_flags)] {
            storage.write_all(&value.to_be_bytes())?;
        }
        Ok(())
    }

    fn prepare_batch_cohort(
        it: &mut AtomIterator<MediaSourceStream<'_>>, moov: &mut MoovAtom,
        sidx: Option<TimeSpan>, factory: &mut dyn FnMut() -> Result<Box<dyn BatchTrackStorage>>,
    ) -> Result<BatchInit> {
        let selected = moov.batch_selected.ok_or(Error::Unsupported("no audio track"))?;
        let source = moov.batch_source.ok_or(Error::DecodeError("isomp4: missing movie source"))?;
        let fragmented = moov.is_fragmented();
        let mut first: Option<(TrakAtom, TrackState, BatchDescriptor, usize)> = None;
        let mut elected = None;
        let mut storage: Option<Box<dyn BatchTrackStorage>> = None;
        let mut count = 0usize;
        let mut first_pcm = None;
        it.replay_children(&source, |cursor| {
            let mut ordinal = 0usize;
            while let Some(header) = cursor.next_header()? {
                if header.atom_type() != AtomType::Track { continue; }
                let trak = cursor.read_atom::<TrakAtom>()?;
                if trak.tkhd.id == selected {
                    let timespan = if fragmented {
                        sidx.unwrap_or_else(|| TimeSpan::new(trak.mdia.mdhd.timescale, trak.mdia.mdhd.duration.into()))
                    } else {
                        TimeSpan::new(trak.mdia.mdhd.timescale, Duration::new(trak.mdia.minf.stbl.stts.total_duration))
                    };
                    let (state, track) = TrackState::make(count, &trak, &timespan);
                    if elected.is_none() && matches!(&track.codec_params,
                        Some(CodecParameters::Audio(params)) if params.codec != symphonia_core::codecs::audio::CODEC_ID_NULL_AUDIO) {
                        elected = Some(track.clone());
                    }
                    if count == 0 { first_pcm = trak.mdia.minf.stbl.stsd.interleaved_pcm_frame_bytes(); }
                    let descriptor = BatchDescriptor::from_track(&trak, &track, None)?;
                    if count == 0 {
                        first = Some((trak, state, descriptor, ordinal));
                    } else {
                        if storage.is_none() {
                            let mut file = factory()?;
                            let (_, initial, descriptor, original) = first.take().expect("first cohort ordinal");
                            Self::write_initial_batch_record(&mut *file, 0, initial, descriptor, original)?;
                            storage = Some(file);
                        }
                        Self::write_initial_batch_record(&mut **storage.as_mut().expect("cohort storage"), count, state, descriptor, ordinal)?;
                    }
                    count = count.checked_add(1).ok_or(Error::LimitError("isomp4: cohort exceeds address space"))?;
                }
                ordinal = ordinal.checked_add(1).ok_or(Error::LimitError("isomp4: track count exceeds address space"))?;
            }
            Ok(())
        })?;
        let track = elected.ok_or(Error::Unsupported("no audio track"))?;
        if let Some(source) = moov.batch_mvex_source {
            let mut next = 0usize;
            let mut wanted = if let Some(file) = &mut storage {
                Some(Self::batch_source_ordinal(&mut **file, 0)?)
            } else { first.as_ref().map(|(_, _, _, ordinal)| *ordinal as u64) };
            let mut single_trex = None;
            let movie_source = moov.batch_source.ok_or(Error::DecodeError("isomp4: missing movie source"))?;
            it.replay_children_with_ancestor(&movie_source, &source, |cursor| {
                let mut ordinal = 0u64;
                while let Some(header) = cursor.next_header()? {
                    if header.atom_type() != AtomType::TrackExtends { continue; }
                    let trex = cursor.read_atom::<crate::atoms::TrexAtom>()?;
                    if wanted == Some(ordinal) {
                        if let Some(file) = &mut storage {
                            Self::batch_write_trex(&mut **file, next, &trex)?;
                            next += 1;
                            wanted = if next < count { Some(Self::batch_source_ordinal(&mut **file, next)?) } else { None };
                        } else { single_trex = Some(trex); wanted = None; }
                    }
                    ordinal = ordinal.checked_add(1).ok_or(Error::LimitError("isomp4: trex ordinal overflow"))?;
                }
                Ok(())
            })?;
            if wanted.is_some() { return decode_error("isomp4: missing positional trex"); }
            if let (Some(mvex), Some(trex)) = (&mut moov.mvex, single_trex) { mvex.trexs.push(trex); }
        }
        let single_state = if let Some((trak, state, _, _)) = first {
            moov.traks.push(trak);
            Some(state)
        } else { None };
        Ok(BatchInit { track, single_state, storage, count, pcm_frame_bytes: first_pcm })
    }

    const TRACK_RECORD_BYTES: u64 = 672;

    fn track_record_offset(index: usize) -> Result<u64> {
        u64::try_from(index).ok().and_then(|index| index.checked_mul(Self::TRACK_RECORD_BYTES))
            .ok_or(Error::DecodeError("isomp4: track record offset overflow"))
    }

    fn write_track_record(storage: &mut dyn BatchTrackStorage, index: usize, state: TrackState) -> Result<()> {
        let ordinal = u64::try_from(state.track_num).map_err(|_| Error::DecodeError("isomp4: track ordinal overflow"))?;
        let segment = u64::try_from(state.cur_seg).map_err(|_| Error::DecodeError("isomp4: segment ordinal overflow"))?;
        let mut record = [0u8; 32];
        record[..8].copy_from_slice(&ordinal.to_be_bytes());
        record[8..12].copy_from_slice(&state.track_id.to_be_bytes());
        record[12..20].copy_from_slice(&segment.to_be_bytes());
        record[20..24].copy_from_slice(&state.next_sample.to_be_bytes());
        record[24..32].copy_from_slice(&state.next_sample_pos.to_be_bytes());
        storage.seek(SeekFrom::Start(Self::track_record_offset(index)?))?;
        storage.write_all(&record)?;
        Ok(())
    }

    fn read_track_state(&mut self, index: usize) -> Result<TrackState> {
        let Some(storage) = &mut self.batch_storage else {
            return self.track_states.get(index).copied().ok_or(Error::DecodeError("isomp4: missing track state"));
        };
        storage.seek(SeekFrom::Start(Self::track_record_offset(index)?))?;
        let mut record = [0u8; 32];
        storage.read_exact(&mut record)?;
        let ordinal = u64::from_be_bytes(record[..8].try_into().expect("fixed record"));
        let segment = u64::from_be_bytes(record[12..20].try_into().expect("fixed record"));
        let track_num = usize::try_from(ordinal).map_err(|_| Error::DecodeError("isomp4: invalid track ordinal"))?;
        if track_num != index { return decode_error("isomp4: invalid track record order"); }
        let track_id = u32::from_be_bytes(record[8..12].try_into().expect("fixed record"));
        if self.selected_track.is_some_and(|selected| selected != track_id) {
            return decode_error("isomp4: invalid track record ID");
        }
        Ok(TrackState {
            track_num,
            track_id,
            cur_seg: usize::try_from(segment).map_err(|_| Error::DecodeError("isomp4: invalid segment ordinal"))?,
            next_sample: u32::from_be_bytes(record[20..24].try_into().expect("fixed record")),
            next_sample_pos: u64::from_be_bytes(record[24..32].try_into().expect("fixed record")),
        })
    }

    fn track_count(&self) -> usize { self.batch_track_count.unwrap_or(self.tracks.len()) }

    fn batch_time_base(&mut self, index: usize) -> Result<TimeBase> {
        let offset = Self::track_record_offset(index)?.checked_add(32 + 40 * 8)
            .ok_or(Error::DecodeError("isomp4: timebase record overflow"))?;
        let storage = self.batch_storage.as_mut().ok_or(Error::DecodeError("isomp4: missing track storage"))?;
        storage.seek(SeekFrom::Start(offset))?;
        let mut bytes = [0u8; 8];
        storage.read_exact(&mut bytes)?;
        let timescale = u32::try_from(u64::from_be_bytes(bytes)).ok().and_then(NonZero::new)
            .ok_or(Error::DecodeError("isomp4: invalid descriptor timescale"))?;
        Ok(TimeBase::from_recip(timescale))
    }

    fn write_track_state(&mut self, index: usize, state: TrackState) -> Result<()> {
        if let Some(storage) = &mut self.batch_storage {
            Self::write_track_record(&mut **storage, index, state)
        } else {
            *self.track_states.get_mut(index).ok_or(Error::DecodeError("isomp4: missing track state"))? = state;
            Ok(())
        }
    }

    fn load_table_state(&mut self, index: usize) -> Result<TrackTables> {
        if self.batch_storage.is_none() {
            return Ok(std::mem::take(self.sample_tables.get_mut(index)
                .ok_or(Error::DecodeError("isomp4: missing table state"))?));
        }
        let mut bytes = [0u8; 640];
        let offset = Self::track_record_offset(index)?.checked_add(32)
            .ok_or(Error::DecodeError("isomp4: table record offset overflow"))?;
        let storage = self.batch_storage.as_mut().expect("checked storage");
        storage.seek(SeekFrom::Start(offset))?;
        storage.read_exact(&mut bytes)?;
        let mut word = [0u64; 80];
        for (value, bytes) in word.iter_mut().zip(bytes.chunks_exact(8)) {
            *value = u64::from_be_bytes(bytes.try_into().expect("eight-byte word"));
        }
        let to_u32 = |value| u32::try_from(value).map_err(|_| Error::DecodeError("isomp4: invalid table state"));
        let entry = |start: usize| -> Result<crate::atoms::stsc::StscEntry> {
            Ok(crate::atoms::stsc::StscEntry {
                first_chunk: to_u32(word[start])?, first_sample: to_u32(word[start + 1])?,
                samples_per_chunk: to_u32(word[start + 2])?, sample_desc_index: to_u32(word[start + 3])?,
            })
        };
        if word[0] & !63 != 0 || (word[0] & 2 != 0 && word[0] & 1 == 0)
            || (word[0] & 32 != 0 && word[0] & 16 == 0) {
            return decode_error("isomp4: invalid table state flags");
        }
        let mut tables = self.batch_table_cache.take().ok_or(Error::DecodeError("isomp4: missing table cache"))?;
        tables.chunk_run = if word[0] & 1 != 0 {
            Some(ChunkRun { start: word[1], index: to_u32(word[2])?, current: entry(3)?,
                next: if word[0] & 2 != 0 { Some(entry(7)?) } else { None } })
        } else { None };
        tables.timing.index = to_u32(word[11])?;
        tables.timing.first_sample = word[12];
        tables.timing.first_ts = word[13];
        tables.timing.count = to_u32(word[14])?;
        tables.timing.delta = to_u32(word[15])?;
        tables.timing.loaded = word[0] & 4 != 0;
        tables.run_clock = if word[0] & 8 != 0 {
            Some(RunClock { start: word[16], prefix_sample: to_u32(word[17])?, prefix_time: word[18] })
        } else { None };
        tables.fragment_cursor = if word[0] & 16 != 0 {
            let current = if word[0] & 32 != 0 {
                let run = crate::atoms::TrunAtom::from_batch_snapshot(&word[60..76])?;
                Some(crate::stream::LocatedRun {
                    run, first_sample: to_u32(word[25])?, first_time: word[26], first_byte: word[27],
                })
            } else { None };
            Some(FragmentCursor { start: word[19], next_atom: word[20], following_sample: to_u32(word[21])?,
                following_time: word[22], following_byte: word[23], current,
                current_start: if word[0] & 32 != 0 { Some(word[24]) } else { None } })
        } else { None };
        tables.sequence = if word[28] & 1 != 0 {
            if word[28] & !3 != 0 { return decode_error("isomp4: invalid sequence flags"); }
            Some(SequenceInfo {
                first_sample: to_u32(word[29])?, first_ts: word[30], total_sample_duration: word[31],
                total_sample_count: to_u32(word[32])?,
                traf_idx: if word[28] & 2 != 0 { Some(usize::try_from(word[33]).map_err(|_| Error::DecodeError("isomp4: invalid traf index"))?) } else { None },
            })
        } else { None };
        tables.sequence_previous = if word[34] & 1 != 0 {
            if word[34] & !3 != 0 { return decode_error("isomp4: invalid previous sequence flags"); }
            Some(SequenceInfo {
                first_sample: to_u32(word[35])?, first_ts: word[36], total_sample_duration: word[37],
                total_sample_count: to_u32(word[38])?,
                traf_idx: if word[34] & 2 != 0 { Some(usize::try_from(word[39]).map_err(|_| Error::DecodeError("isomp4: invalid previous traf index"))?) } else { None },
            })
        } else { None };
        tables.descriptor = if word[40] != 0 {
            let timescale = NonZero::new(to_u32(word[40])?).ok_or(Error::DecodeError("isomp4: invalid descriptor timescale"))?;
            let chunk_offsets = match word[50] {
                0 => None,
                1 | 2 => Some((word[51], to_u32(word[52])?, if word[50] == 1 { 4 } else { 8 })),
                _ => return decode_error("isomp4: invalid chunk descriptor"),
            };
            let trex = match word[53] {
                0 => None,
                1 => Some((to_u32(word[54])?, to_u32(word[57])?, to_u32(word[55])?, to_u32(word[56])?, to_u32(word[58])?)),
                _ => return decode_error("isomp4: invalid trex descriptor"),
            };
            if word[47] > 1 { return decode_error("isomp4: invalid sample size descriptor"); }
            Some(BatchDescriptor { timescale, stts: (word[41], to_u32(word[42])?), total_duration: word[43],
                stsc: (word[44], to_u32(word[45])?), sample_count: to_u32(word[46])?,
                sample_size: (word[47] == 1, word[48], to_u32(word[49])?), chunk_offsets, trex })
        } else { None };
        tables.sequence_for_previous = false;
        Ok(tables)
    }

    fn store_table_state(&mut self, index: usize, tables: TrackTables) -> Result<()> {
        if self.batch_storage.is_none() {
            *self.sample_tables.get_mut(index).ok_or(Error::DecodeError("isomp4: missing table state"))? = tables;
            return Ok(());
        }
        let bytes = Self::encode_table_state(&tables)?;
        let offset = Self::track_record_offset(index)?.checked_add(32)
            .ok_or(Error::DecodeError("isomp4: table record offset overflow"))?;
        let storage = self.batch_storage.as_mut().expect("checked storage");
        storage.seek(SeekFrom::Start(offset))?;
        storage.write_all(&bytes)?;
        self.batch_table_cache = Some(tables);
        Ok(())
    }

    fn encode_table_state(tables: &TrackTables) -> Result<[u8; 640]> {
        let mut word = [0u64; 80];
        if let Some(run) = &tables.chunk_run {
            word[0] |= 1; word[1] = run.start; word[2] = u64::from(run.index);
            let mut set_entry = |start: usize, entry: crate::atoms::stsc::StscEntry| {
                word[start] = u64::from(entry.first_chunk); word[start + 1] = u64::from(entry.first_sample);
                word[start + 2] = u64::from(entry.samples_per_chunk); word[start + 3] = u64::from(entry.sample_desc_index);
            };
            set_entry(3, run.current);
            if let Some(next) = run.next { set_entry(7, next); word[0] |= 2; }
        }
        if tables.timing.loaded { word[0] |= 4; }
        word[11] = u64::from(tables.timing.index); word[12] = tables.timing.first_sample;
        word[13] = tables.timing.first_ts; word[14] = u64::from(tables.timing.count); word[15] = u64::from(tables.timing.delta);
        if let Some(run) = &tables.run_clock {
            word[0] |= 8; word[16] = run.start; word[17] = u64::from(run.prefix_sample); word[18] = run.prefix_time;
        }
        if let Some(cursor) = &tables.fragment_cursor {
            word[0] |= 16; word[19] = cursor.start; word[20] = cursor.next_atom;
            word[21] = u64::from(cursor.following_sample); word[22] = cursor.following_time; word[23] = cursor.following_byte;
            if let Some(current) = &cursor.current {
                word[0] |= 32; word[24] = cursor.current_start.ok_or(Error::DecodeError("isomp4: missing run source"))?;
                word[25] = u64::from(current.first_sample); word[26] = current.first_time; word[27] = current.first_byte;
                word[60..76].copy_from_slice(&current.run.batch_snapshot()?);
            }
        }
        if let Some(sequence) = tables.sequence {
            word[28] = 1; word[29] = u64::from(sequence.first_sample); word[30] = sequence.first_ts;
            word[31] = sequence.total_sample_duration; word[32] = u64::from(sequence.total_sample_count);
            if let Some(index) = sequence.traf_idx {
                word[28] |= 2; word[33] = u64::try_from(index).map_err(|_| Error::DecodeError("isomp4: traf index overflow"))?;
            }
        }
        if let Some(sequence) = tables.sequence_previous {
            word[34] = 1; word[35] = u64::from(sequence.first_sample); word[36] = sequence.first_ts;
            word[37] = sequence.total_sample_duration; word[38] = u64::from(sequence.total_sample_count);
            if let Some(index) = sequence.traf_idx {
                word[34] |= 2; word[39] = u64::try_from(index).map_err(|_| Error::DecodeError("isomp4: previous traf index overflow"))?;
            }
        }
        if let Some(descriptor) = tables.descriptor {
            word[40] = u64::from(descriptor.timescale.get());
            word[41] = descriptor.stts.0; word[42] = u64::from(descriptor.stts.1); word[43] = descriptor.total_duration;
            word[44] = descriptor.stsc.0; word[45] = u64::from(descriptor.stsc.1); word[46] = u64::from(descriptor.sample_count);
            word[47] = u64::from(descriptor.sample_size.0); word[48] = descriptor.sample_size.1; word[49] = u64::from(descriptor.sample_size.2);
            if let Some((start, count, width)) = descriptor.chunk_offsets {
                word[50] = match width { 4 => 1, 8 => 2, _ => return decode_error("isomp4: invalid chunk width") };
                word[51] = start; word[52] = u64::from(count);
            }
            if let Some((id, desc, duration, size, flags)) = descriptor.trex {
                word[53] = 1; word[54] = u64::from(id); word[55] = u64::from(duration); word[56] = u64::from(size);
                word[57] = u64::from(desc); word[58] = u64::from(flags);
            }
        }
        let mut bytes = [0u8; 640];
        for (chunk, value) in bytes.chunks_exact_mut(8).zip(word) { chunk.copy_from_slice(&value.to_be_bytes()); }
        Ok(bytes)
    }

    /// Advance the selected timing and sample cursors before reading its payload.
    fn prepare_sample(&mut self) -> Result<Option<(NextSampleInfo, SampleDataInfo)>> {
        // Get the index of the track with the next-nearest (minimum) timestamp.
        let next_sample_info = loop {
            // Using the current set of segments, try to get the next sample info.
            if let Some(info) = self.next_sample_info()? {
                break info;
            }
            else {
                // The inner reader of the atom iterator has been used/seeked around to read
                // packets, so resync the reader and iterator by seeking to the end of the current
                // pending atom. Under regular circumstances, no actual expensive seek operation is
                // performed since the reader should be at the end of the last iterated atom if we
                // are trying to read another.
                match self.iter.seek_atom_end() {
                    Ok(_) | Err(AtomError::NoPendingAtom) => (),
                    Err(err) if self.selected_track.is_some() => return Err(err.into()),
                    Err(_) => return decode_error("sync lost"),
                };

                // No more segments. If the stream is unseekable, it may be the case that there are
                // more segments coming. If the stream is seekable it might be fragmented and no
                // segments are found in the moov atom. Iterate atoms until a new segment is found
                // or the end-of-stream is reached
                self.release_consumed_segments()?;
                if !self.try_read_more_segments()? {
                    return Ok(None);
                }
            }
        };

        // Get the position and length information of the next sample.
        let sample_info = match self.consume_next_sample(&next_sample_info)? {
            Some(s) => s,
            None => return decode_error("isomp4: failed to get next sample data"),
        };

        Ok(Some((next_sample_info, sample_info)))
    }

    fn next_packet_inner(&mut self) -> Result<Option<Packet>> {
        if self.pending_pcm.is_some() {
            return self.next_pcm_packet().map(Some);
        }
        let Some((next_sample_info, sample_info)) = self.prepare_sample()? else { return Ok(None) };

        if let Some(layout) = &self.batch_pcm {
            let packet_len = u64::from(sample_info.len);
            let total_frames = packet_len / layout.frame_bytes;
            if next_sample_info.track_id == layout.track_id && total_frames > layout.max_frames {
                self.iter.validate_packet_extent(sample_info.pos, packet_len)?;
                self.pending_pcm = Some(PendingPcm {
                    track_id: next_sample_info.track_id,
                    pos: sample_info.pos,
                    packet_len,
                    total_frames,
                    consumed_frames: 0,
                    pts: next_sample_info.ts,
                    duration: next_sample_info.dur,
                });
                return self.next_pcm_packet().map(Some);
            }
        }
        let len = usize::try_from(sample_info.len)
            .map_err(|_| Error::DecodeError("isomp4: packet size exceeds usize"))?;
        let data = if self.selected_track.is_some() {
            self.iter.read_packet_at(sample_info.pos, len)?
        } else {
            self.iter.read_raw_boxed_slice_exact(sample_info.pos, len)?
        };

        Ok(Some(Packet::new(
            next_sample_info.track_id,
            next_sample_info.ts,
            next_sample_info.dur,
            data,
        )))
    }

    /// Caps batch reads at the frame width consumed by the selected PCM decoder.
    /// The caller verifies the codec and supplies the decoder's complete frame width.
    pub fn enable_batch_pcm(
        &mut self,
        track_id: u32,
        frame_bytes: std::num::NonZeroUsize,
        max_frames: std::num::NonZeroUsize,
    ) -> Result<()> {
        if !self.deferred_tables || self.selected_track != Some(track_id) {
            return unsupported_error("isomp4: PCM batch track is not selected");
        }
        if self.pending_pcm.is_some() {
            return decode_error("isomp4: PCM batch mode must be enabled before reading");
        }
        let mut first_track = None;
        for index in 0..self.track_count() {
            let track = self.read_track_state(index)?;
            if track.track_id == track_id {
                if track.next_sample != 0 { return decode_error("isomp4: PCM batch mode must be enabled before reading"); }
                first_track.get_or_insert(track.track_num);
            }
        }
        let width = u64::try_from(frame_bytes.get()).map_err(|_| Error::DecodeError("isomp4: PCM frame width exceeds u64"))?;
        if frame_bytes.get().checked_mul(max_frames.get())
            .and_then(|bytes| bytes.checked_add(frame_bytes.get() - 1)).is_none() {
            return decode_error("isomp4: invalid PCM frame geometry");
        }
        let max_frames = u64::try_from(max_frames.get()).map_err(|_| Error::DecodeError("isomp4: PCM frame limit exceeds u64"))?;
        let track_num = first_track.ok_or(Error::DecodeError("isomp4: selected PCM track is missing"))?;
        let declared = if self.batch_storage.is_some() { self.batch_pcm_frame_bytes }
            else { self.moov.traks[track_num].mdia.minf.stbl.stsd.interleaved_pcm_frame_bytes() };
        // Keep the previous alignment policy for verified layouts. Other layouts
        // still use the decoder's frame width to bound reads.
        let require_complete_frames = declared == Some(width);
        self.batch_pcm = Some(BatchPcm { track_id, frame_bytes: width, max_frames, require_complete_frames });
        Ok(())
    }

    fn next_pcm_packet(&mut self) -> Result<Packet> {
        let layout = self.batch_pcm.as_ref().ok_or(Error::DecodeError("isomp4: PCM layout missing"))?;
        let pending = self.pending_pcm.as_mut().ok_or(Error::DecodeError("isomp4: PCM range missing"))?;
        let end_frame = pending.consumed_frames.checked_add(layout.max_frames)
            .unwrap_or(u64::MAX).min(pending.total_frames);
        let offset = pending.consumed_frames.checked_mul(layout.frame_bytes)
            .ok_or(Error::DecodeError("isomp4: PCM offset overflow"))?;
        let pos = pending.pos.checked_add(offset).ok_or(Error::DecodeError("isomp4: PCM position overflow"))?;
        // Include the original packet remainder only in the last read. The decoder
        // consumes complete frames and already discards any terminal remainder.
        let end = if end_frame == pending.total_frames {
            pending.packet_len
        } else {
            end_frame.checked_mul(layout.frame_bytes)
                .ok_or(Error::DecodeError("isomp4: PCM offset overflow"))?
        };
        let len = usize::try_from(end - offset).map_err(|_| Error::DecodeError("isomp4: PCM chunk too large"))?;
        // Both factors are u64, so their product fits u128. Split packets
        // contain more than the configured nonzero number of frames. Ordered
        // frame indices produce monotonic floor-rounded tick edges.
        let edge = |index: u64| -> Result<u64> {
            let ticks = u128::from(pending.duration.get()) * u128::from(index) / u128::from(pending.total_frames);
            u64::try_from(ticks).map_err(|_| Error::DecodeError("isomp4: PCM time overflow"))
        };
        let first_tick = edge(pending.consumed_frames)?;
        let last_tick = edge(end_frame)?;
        let pts = pending.pts.checked_add(Duration::new(first_tick))
            .ok_or(Error::DecodeError("isomp4: PCM timestamp overflow"))?;
        let data = self.iter.read_packet_at(pos, len)?;
        let track_id = pending.track_id;
        pending.consumed_frames = end_frame;
        if end_frame == pending.total_frames { self.pending_pcm = None; }
        Ok(Packet::new(track_id, pts, Duration::new(last_tick - first_tick), data))
    }

    fn release_consumed_segments(&mut self) -> Result<()> {
        if !self.retain_consumed_segments && self.segs.len() > 1 {
            // Called only when every track has exhausted the known segments.
            // Keep the latest segment to carry timing into the next fragment.
            let last = self.segs.pop().expect("more than one segment");
            self.segs.clear();
            self.segs.push(last);
            for index in 0..self.track_count() {
                let mut track = self.read_track_state(index)?;
                track.cur_seg = 0;
                self.write_track_state(index, track)?;
            }
        }
        Ok(())
    }

    /// Idempotently gets information regarding the next sample of the media stream. This function
    /// selects the next sample with the lowest timestamp of all tracks.
    fn next_sample_info(&mut self) -> Result<Option<NextSampleInfo>> {
        let mut earliest = None;

        // TODO: Consider returning samples based on lowest byte position in the track instead of
        // timestamp. This may be important if video tracks are ever decoded (i.e., DTS vs. PTS).

        for index in 0..self.track_count() {
            let state = self.read_track_state(index)?;
            if self.selected_track.is_some_and(|id| id != state.track_id) {
                continue;
            }
            // Get the timebase of the track used to calculate the presentation time.
            let tb = if self.batch_storage.is_some() { self.batch_time_base(index)? }
                else { self.tracks[index].time_base.expect("track always created with a timebase") };

            // Get the next timestamp for the next sample of the current track. The next sample may
            // be in a future segment.
            if state.cur_seg > self.segs.len() { return decode_error("isomp4: invalid track segment"); }
            for seg_idx in state.cur_seg..self.segs.len() {
                let timing = if self.batch_storage.is_some() {
                    // Load only this ordinal's cursors while sharing a bounded table cache.
                    let mut tables = self.load_table_state(state.track_num)?;
                    tables.sequence_for_previous = self.segs.len() > 1 && seg_idx == 0;
                    let seg = &self.segs[seg_idx];
                    let timing = if let Some((start, count)) = seg.timing_source(state.track_num) {
                        tables.timing.sample(&mut self.iter, start, count, state.next_sample)?
                    } else {
                        let mut lookup = ReaderTables { tables: &mut tables, iter: &mut self.iter };
                        seg.sample_timing(state.track_num, state.next_sample, &mut lookup)?
                    };
                    self.store_table_state(state.track_num, tables)?;
                    timing
                } else {
                    let seg = &self.segs[seg_idx];
                    if let Some((start, count)) = seg.timing_source(state.track_num) {
                        self.sample_tables[state.track_num].timing.sample(&mut self.iter, start, count, state.next_sample)?
                    } else {
                        let mut lookup = ReaderTables { tables: &mut self.sample_tables[state.track_num], iter: &mut self.iter };
                        seg.sample_timing(state.track_num, state.next_sample, &mut lookup)?
                    }
                };
                if let Some(timing) = timing {
                    // Calculate the presentation time using the timestamp.
                    let Some(ts) = timing.ts.try_into().ok()
                    else {
                        return Ok(None);
                    };

                    let Some(sample_time) = tb.calc_time(ts)
                    else {
                        return Ok(None);
                    };

                    // Compare the presentation time of the sample from this track to other tracks,
                    // and select the track with the earliest presentation time.
                    match earliest {
                        Some(NextSampleInfo { time, .. }) if time <= sample_time => {
                            // Earliest is less than or equal to the track's next sample
                            // presentation time. No need to update earliest.
                        }
                        _ => {
                            // Earliest was either None, or greater than the track's next sample
                            // presentation time. Update earliest.
                            earliest = Some(NextSampleInfo {
                                track_num: state.track_num,
                                track_id: state.track_id,
                                ts,
                                time: sample_time,
                                dur: Duration::from(timing.dur),
                                seg_idx,
                            });
                        }
                    }

                    // Either the next sample of the track had the earliest presentation time seen
                    // thus far, or it was greater than those from other tracks, but there is no
                    // reason to check samples in future segments.
                    break;
                }
            }
        }

        Ok(earliest)
    }

    fn consume_next_sample(&mut self, info: &NextSampleInfo) -> Result<Option<SampleDataInfo>> {
        // Get the track state.
        let mut track = self.read_track_state(info.track_num)?;

        // Get the sample data descriptor with the selected ordinal's saved cursors.
        let sample_data_desc = if self.batch_storage.is_some() {
            let mut tables = self.load_table_state(track.track_num)?;
            tables.sequence_for_previous = self.segs.len() > 1 && info.seg_idx == 0;
            let seg = &self.segs[info.seg_idx];
            let mut lookup = ReaderTables { tables: &mut tables, iter: &mut self.iter };
            let data = seg.sample_data(track.track_num, track.next_sample, false, &mut lookup)?;
            self.store_table_state(track.track_num, tables)?;
            data
        } else {
            let seg = &self.segs[info.seg_idx];
            let mut lookup = ReaderTables { tables: &mut self.sample_tables[track.track_num], iter: &mut self.iter };
            seg.sample_data(track.track_num, track.next_sample, false, &mut lookup)?
        };
        if let Some(layout) = &self.batch_pcm {
            if layout.require_complete_frames
                && info.track_id == layout.track_id
                && u64::from(sample_data_desc.size) % layout.frame_bytes != 0
            {
                return decode_error("isomp4: PCM sample has incomplete interleaved frames");
            }
        }

        // The sample base position in the sample data descriptor remains constant if the sample
        // followed immediately after the previous sample. In this case, the track state's
        // next_sample_pos is the position of the current sample. If the base position has jumped,
        // then the base position is the position of current the sample.
        let pos = if sample_data_desc.base_pos > track.next_sample_pos {
            sample_data_desc.base_pos
        }
        else {
            track.next_sample_pos
        };

        let next_sample_pos = pos.checked_add(u64::from(sample_data_desc.size))
            .ok_or(Error::DecodeError("isomp4: sample extent overflows"))?;

        // Advance the track's current segment to the next sample's segment.
        track.cur_seg = info.seg_idx;

        // Advance the track's next sample number and position.
        track.next_sample += 1;
        track.next_sample_pos = next_sample_pos;
        self.write_track_state(info.track_num, track)?;

        Ok(Some(SampleDataInfo { pos, len: sample_data_desc.size }))
    }

    fn install_batch_fragment(&mut self, moof: MoofAtom) -> Result<()> {
        let previous_sequence = self.segs.last().expect("initial segment").sequence_num();
        if moof.mfhd.sequence_number <= previous_sequence {
            warn!("moof fragment has a non-monotonic sequence number.");
        }
        for index in 0..self.track_count() {
            let mut tables = self.load_table_state(index)?;
            let (first_sample, first_ts) = match tables.sequence {
                Some(previous) => (
                    previous.first_sample.checked_add(previous.total_sample_count)
                        .ok_or(Error::DecodeError("isomp4: fragment sample overflow"))?,
                    previous.first_ts.checked_add(previous.total_sample_duration)
                        .ok_or(Error::DecodeError("isomp4: fragment timestamp overflow"))?,
                ),
                None => {
                    let descriptor = tables.descriptor.ok_or(Error::DecodeError("isomp4: missing batch descriptor"))?;
                    (descriptor.sample_count, descriptor.total_duration)
                }
            };
            let (trex_id, _, trex_duration, _, _) = tables.descriptor
                .and_then(|descriptor| descriptor.trex)
                .ok_or(Error::DecodeError("isomp4: missing batch trex descriptor"))?;
            let mut sequence = SequenceInfo { first_sample, first_ts, ..Default::default() };
            for (traf_idx, traf) in moof.trafs.iter().enumerate() {
                if traf.tfhd.track_id != trex_id { continue; }
                let default_duration = traf.tfhd.default_sample_duration.unwrap_or(trex_duration);
                sequence.total_sample_duration = if let Some(runs) = traf.deferred {
                    runs.duration(default_duration)
                } else {
                    traf.truns.iter().map(|run| run.total_duration(default_duration)).sum()
                };
                sequence.total_sample_count = traf.total_sample_count;
                sequence.traf_idx = Some(traf_idx);
            }
            tables.sequence_previous = tables.sequence;
            tables.sequence = Some(sequence);
            self.store_table_state(index, tables)?;
        }
        self.segs.push(Box::new(MoofSegment::new_batch(moof, self.moov.clone())));
        Ok(())
    }

    fn try_read_more_segments(&mut self) -> Result<bool> {
        // If all tracks ended in the last segment, then do not try to read anymore segments.
        //
        // Note, there will always be one segment because the moov atom was converted into a segment
        // when the reader was instantiated.
        let last_seg = self.segs.last().expect("always at least one segment from moov atom");
        if last_seg.all_tracks_ended() {
            return Ok(false);
        }

        // Continue iterating over atoms until a segment (a moof + mdat atom pair) is found. All
        // other atoms will be ignored.
        loop {
            let header = match self.iter.next_header() {
                Ok(Some(header)) => header,
                Ok(None) => break,
                // If fragmented, an EOF is the only way to truly detect the end of stream.
                Err(AtomError::Other(Error::IoError(err)))
                    if self.moov.is_fragmented()
                        && err.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    break;
                }
                // Passthrough other errors.
                Err(err) => return Err(err.into()),
            };

            match header.atom_type() {
                AtomType::MediaData => {
                    if self.selected_track.is_none() {
                        return Ok(true);
                    }
                }
                AtomType::MovieFragment => {
                    let track = self.selected_track;
                    let moof = self.iter.read_atom_using(|iter, header| {
                        MoofAtom::read_for_track(iter, header, track)
                    })?;

                    // A moof segment can only be created if the media is fragmented.
                    if self.moov.is_fragmented() {
                        if self.batch_storage.is_some() {
                            self.install_batch_fragment(moof)?;
                            return Ok(true);
                        }
                        // Get the last segment.
                        let last_seg =
                            self.segs.last().expect("always at least one segment from moov atom");

                        // Create a new segment for the moof atom.
                        let seg = MoofSegment::new(moof, self.moov.clone(), last_seg.as_ref());

                        // Segments should have a monotonic sequence number.
                        if seg.sequence_num() <= last_seg.sequence_num() {
                            warn!("moof fragment has a non-monotonic sequence number.");
                        }

                        // Push the segment.
                        self.segs.push(Box::new(seg));
                        if self.selected_track.is_some() {
                            return Ok(true);
                        }
                    }
                    else {
                        return decode_error("isomp4: moof atom present without mvex atom");
                    }
                }
                _ => {
                    trace!("skipping atom: {:?}.", header.atom_type());
                }
            }
        }

        // If no atoms were returned above, then the end-of-stream has been reached.
        Ok(false)
    }

    fn seek_track_by_time(&mut self, track_num: usize, time: Time) -> Result<SeekedTo> {
        // Convert time to timestamp for the track.
        if let Some(track) = self.tracks.get(track_num) {
            let tb = track.time_base.expect("track always created with a timebase");
            let ts = tb.calc_timestamp(time).ok_or(Error::SeekError(SeekErrorKind::OutOfRange))?;
            self.seek_track_by_ts(track_num, ts)
        }
        else {
            seek_error(SeekErrorKind::Unseekable)
        }
    }

    fn seek_track_by_ts(&mut self, track_num: usize, ts: Timestamp) -> Result<SeekedTo> {
        debug!("seeking track_num={track_num} to frame_ts={ts}");

        struct SeekLocation {
            seg_idx: usize,
            sample_num: u32,
        }

        // Can only seek to 0 or positive timestamps.
        if ts.is_negative() {
            return seek_error(SeekErrorKind::OutOfRange);
        }

        let mut seg_skip = 0;

        let seek_loc = 'locate: loop {
            // Iterate over all segments and attempt to find the segment and sample number that
            // contains the desired timestamp. Skip segments already examined.
            for (seg_idx, seg) in self.segs.iter().enumerate().skip(seg_skip) {
                if let Some(sample_num) = seg.ts_sample(track_num, ts.get() as u64)? {
                    break 'locate SeekLocation { seg_idx, sample_num };
                }

                // Mark the segment as examined.
                seg_skip = seg_idx + 1;
            }

            // Otherwise, try to read more segments from the stream.
            if !self.try_read_more_segments()? {
                return seek_error(SeekErrorKind::OutOfRange);
            }
        };

        let seg = &self.segs[seek_loc.seg_idx];

        // Get the sample timing.
        let mut timing_lookup = ReaderTables {
            tables: &mut self.sample_tables[track_num],
            iter: &mut self.iter,
        };
        let timing = match seg.sample_timing(track_num, seek_loc.sample_num, &mut timing_lookup)? {
            Some(t) => t,
            None => return seek_error(SeekErrorKind::OutOfRange),
        };

        // Try to convert the sample timing to a timestamp.
        let actual_ts = match Timestamp::try_from(timing.ts) {
            Ok(ts) => ts,
            _ => return seek_error(SeekErrorKind::OutOfRange),
        };

        // Get the sample information.
        let mut lookup = ReaderTables { tables: &mut self.sample_tables[track_num], iter: &mut self.iter };
        let data_desc = seg.sample_data(track_num, seek_loc.sample_num, true, &mut lookup)?;

        // Update the track's next sample information to point to the seeked sample.
        let track = &mut self.track_states[track_num];

        track.cur_seg = seek_loc.seg_idx;
        track.next_sample = seek_loc.sample_num;
        track.next_sample_pos = data_desc.base_pos
            + match data_desc.offset {
                Some(o) => o,
                None => return seek_error(SeekErrorKind::OutOfRange),
            };

        debug!(
            "seeked track_num={} (track_id={}) to packet_ts={} (delta={})",
            track_num,
            track.track_id,
            actual_ts,
            actual_ts.saturating_delta(ts),
        );

        Ok(SeekedTo { track_id: track.track_id, required_ts: ts, actual_ts })
    }
}

impl Scoreable for IsoMp4Reader<'_> {
    fn score(_src: ScopedStream<&mut MediaSourceStream<'_>>) -> Result<Score> {
        Ok(Score::Supported(255))
    }
}

impl ProbeableFormat<'_> for IsoMp4Reader<'_> {
    fn try_probe_new(
        mss: MediaSourceStream<'_>,
        opts: FormatOptions,
    ) -> Result<Box<dyn FormatReader + '_>> {
        Ok(Box::new(IsoMp4Reader::try_new(mss, opts)?))
    }

    fn probe_data() -> &'static [ProbeFormatData] {
        &[support_format!(
            ISOMP4_FORMAT_INFO,
            &["mp4", "m4a", "m4p", "m4b", "m4r", "m4v", "mov"],
            &["video/mp4", "audio/m4a"],
            &[b"ftyp"] // Top-level atoms
        )]
    }
}

impl FormatReader for IsoMp4Reader<'_> {
    fn format_info(&self) -> &FormatInfo {
        &ISOMP4_FORMAT_INFO
    }

    fn media_info(&self) -> &MediaInfo {
        &self.media_info
    }

    fn next_packet(&mut self) -> Result<Option<Packet>> {
        if self.packet_terminal {
            return decode_error("isomp4: packet operation is terminal");
        }
        if self.batch_storage.is_some() {
            self.packet_terminal = true;
            let result = self.next_packet_inner();
            if result.is_ok() { self.packet_terminal = false; }
            result
        } else {
            self.next_packet_inner()
        }
    }

    fn next_packet_with(&mut self, visitor: &mut dyn symphonia_core::packet::PacketVisitor) -> Result<bool> {
        if self.packet_terminal {
            return decode_error("isomp4: packet operation is terminal");
        }
        // The ordinary reader and PCM chunks preserve their existing owned path.
        if self.selected_track.is_none() || self.pending_pcm.is_some() || self.batch_pcm.is_some() {
            self.packet_terminal = true;
            let Some(packet) = self.next_packet_inner()? else {
                self.packet_terminal = false;
                return Ok(false);
            };
            visitor.visit_owned(packet)?;
            self.packet_terminal = false;
            return Ok(true);
        }
        self.packet_terminal = true;
        let Some((info, data)) = self.prepare_sample()? else {
            self.packet_terminal = false;
            return Ok(false);
        };
        let info = symphonia_core::packet::PacketInfo::new(info.track_id, info.ts, info.dur);
        self.iter.visit_packet_at(data.pos, u64::from(data.len), info, visitor)?;
        self.packet_terminal = false;
        Ok(true)
    }

    fn metadata(&mut self) -> Metadata<'_> {
        self.metadata.metadata()
    }

    fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    fn seek(&mut self, _mode: SeekMode, to: SeekTo) -> Result<SeekedTo> {
        if self.packet_terminal {
            return decode_error("isomp4: packet operation is terminal");
        }
        if self.deferred_tables || !self.retain_consumed_segments || self.tracks.is_empty() {
            return seek_error(SeekErrorKind::Unseekable);
        }

        match to {
            SeekTo::Timestamp { ts, track_id } => {
                // The seek timestamp is in timebase units specific to the selected track. Get the
                // selected track and use the timebase to convert the timestamp into time units so
                // that the other tracks can be seeked.
                if let Some((track_num, track)) =
                    self.tracks.iter().enumerate().find(|(_, track)| track.id == track_id)
                {
                    // Convert to time units.
                    let tb = match track.time_base {
                        Some(tb) => tb,
                        None => return seek_error(SeekErrorKind::Unseekable),
                    };
                    let time =
                        tb.calc_time(ts).ok_or(Error::SeekError(SeekErrorKind::Unseekable))?;

                    // Seek all tracks excluding the primary track to the desired time.
                    for t in 0..self.track_states.len() {
                        if t != track_num {
                            self.seek_track_by_time(t, time)?;
                        }
                    }

                    // Seek the primary track and return the result.
                    self.seek_track_by_ts(track_num, ts)
                }
                else {
                    seek_error(SeekErrorKind::InvalidTrack)
                }
            }
            SeekTo::Time { time, track_id } => {
                // If provided, find the track number of the track with the desired track_id, or
                // default to the first track.
                let track_num = match track_id {
                    Some(id) => self
                        .tracks
                        .iter()
                        .position(|track| track.id == id)
                        .ok_or(Error::SeekError(SeekErrorKind::InvalidTrack))?,
                    None => 0,
                };

                // Seek all tracks excluding the selected track and discard the result.
                for t in 0..self.track_states.len() {
                    if t != track_num {
                        self.seek_track_by_time(t, time)?;
                    }
                }

                // Seek the primary track and return the result.
                self.seek_track_by_time(track_num, time)
            }
        }
    }

    fn into_inner<'s>(self: Box<Self>) -> MediaSourceStream<'s>
    where
        Self: 's,
    {
        self.iter.into_inner()
    }
}

impl ReadAtom for MediaSourceStream<'_> {}

impl From<AtomError> for Error {
    fn from(value: AtomError) -> Self {
        // Map all atom iteration errors to decode errors.
        let msg = match value {
            AtomError::InvalidAtomSize => "isomp4: invalid atom size",
            AtomError::InvalidUtf8 => "isomp4: invalid utf-8 string",
            AtomError::MaximumDepthReached => "isomp4: maximum recursion depth reached",
            AtomError::NoParentAtom => "isomp4: no parent atom",
            AtomError::NoPendingAtom => "isomp4: no atom pending read",
            AtomError::Overrun => "isomp4: overrun while reading atom",
            AtomError::SeekOutOfRange => "isomp4: out-of-bounds seek for a non-seekable stream",
            AtomError::UnexpectedEndOfAtom => "isomp4: unexpected end of atom",
            AtomError::UnexpectedPosition => "isomp4: unexpected position",
            AtomError::UnexpectedUnknownSizeAtom => "isomp4: unknown size atom has sized parent",
            AtomError::UnexpectedReadOperation => "isomp4: unexpected read operation",
            AtomError::UnknownAtomSize => "isomp4: unknown atom size",
            AtomError::Other(err) => return err,
        };
        Error::DecodeError(msg)
    }
}

// fn convert_timescale(
//     duration: u64,
//     src_timescale: NonZero<u32>,
//     dst_timescale: NonZero<u32>,
// ) -> Duration {
//     if src_timescale == dst_timescale {
//         return Duration::from(duration);
//     }
//     Duration::from(
//         ((duration as u128 * dst_timescale.get() as u128) / src_timescale.get() as u128) as u64,
//     )
// }

#[cfg(test)]
mod packet_callback_tests {
    use super::*;
    use std::io::Cursor;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use symphonia_core::packet::{PacketInfo, PacketVisitor};

    fn atom(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        [(body.len() as u32 + 8).to_be_bytes().as_slice(), kind, body].concat()
    }
    fn words(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|n| n.to_be_bytes()).collect()
    }
    fn fixture() -> Vec<u8> {
        let ftyp = atom(b"ftyp", b"qt  \0\0\0\0qt  ");
        let offset = (ftyp.len() + 8) as u32;
        let mdat = atom(b"mdat", &[0x5a; 128]);
        let entry = [
            words(&[0, 1, 2 << 16, 0, (3 << 16) | 16, 0xfffe0000, 65536, 72]),
            8000.0_f64.to_be_bytes().to_vec(),
            words(&[2, 0x7f000000, 16, 0x4c, 4, 1]),
        ].concat();
        let stbl = atom(b"stbl", &[
            atom(b"stsd", &[words(&[0, 1]), atom(b"lpcm", &entry)].concat()),
            atom(b"stts", &words(&[0, 1, 1, 32])),
            atom(b"stsc", &words(&[0, 1, 1, 1, 1])),
            atom(b"stsz", &words(&[0, 128, 1])),
            atom(b"stco", &words(&[0, 1, offset])),
        ].concat());
        let mdia = atom(b"mdia", &[
            atom(b"mdhd", &words(&[0, 0, 0, 8000, 32, 0])),
            atom(b"hdlr", b"\0\0\0\0\0\0\0\0soun\0\0\0\0\0\0\0\0\0\0\0\0"),
            atom(b"minf", &stbl),
        ].concat());
        let tkhd = atom(b"tkhd", &words(&[0, 0, 0, 1, 0, 32, 0, 0, 0, 0]));
        let moov = atom(b"moov", &[
            atom(b"mvhd", &words(&[0, 0, 0, 8000, 32, 65536, 1 << 24])),
            atom(b"trak", &[tkhd, mdia].concat()),
        ].concat());
        [ftyp, mdat, moov].concat()
    }
    fn reader() -> IsoMp4Reader<'static> {
        let mut mss = MediaSourceStream::new(Box::new(Cursor::new(fixture())), Default::default());
        mss.read_quad_bytes().expect("probe marker");
        let mut reader = IsoMp4Reader::try_new_with_table_storage(mss, FormatOptions::default(), true)
            .expect("fixture reader");
        reader.select_for_batch(1).expect("fixture track");
        reader
    }
    struct Visitor { panic: bool, fail: bool }
    impl PacketVisitor for Visitor {
        fn visit_owned(&mut self, _: Packet) -> Result<()> { panic!("expected range") }
        fn visit_range(&mut self, info: PacketInfo, data: &mut dyn FinitePacketInput) -> Result<()> {
            assert_eq!(info.track_id, 1);
            assert_eq!(data.read_byte()?, 0x5a);
            assert!(!self.panic, "injected visitor panic");
            if self.fail { return decode_error("injected visitor error"); }
            Ok(())
        }
    }
    fn batch_reader(bytes: Vec<u8>, called: std::sync::Arc<std::sync::atomic::AtomicBool>) -> IsoMp4Reader<'static> {
        let mut input = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
        input.read_quad_bytes().expect("probe marker");
        IsoMp4Reader::try_new_batch_with_storage(input, FormatOptions::default(), move || {
            called.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(Box::new(Cursor::new(Vec::new())))
        }).expect("batch reader")
    }

    fn with_duplicate_tracks() -> Vec<u8> {
        let mut bytes = fixture();
        let moov_type = bytes.windows(4).position(|window| window == b"moov").expect("moov");
        let trak_type = bytes.windows(4).position(|window| window == b"trak").expect("trak");
        let trak_start = trak_type - 4;
        let trak_size = u32::from_be_bytes(bytes[trak_start..trak_start + 4].try_into().unwrap()) as usize;
        let trak = bytes[trak_start..trak_start + trak_size].to_vec();
        let mut other = trak.clone();
        other[28..32].copy_from_slice(&2u32.to_be_bytes());
        bytes.extend(other);
        bytes.extend(trak);
        let moov_start = moov_type - 4;
        let moov_size = (bytes.len() - moov_start) as u32;
        bytes[moov_start..moov_start + 4].copy_from_slice(&moov_size.to_be_bytes());
        bytes
    }

    fn fragmented_tracks(mismatch: bool) -> Vec<u8> {
        let mut bytes = with_duplicate_tracks();
        let mut trexs = Vec::new();
        for (id, duration) in [(9, 11), (8, 22), (7, 33)].into_iter().take(if mismatch { 2 } else { 3 }) {
            trexs.extend(atom(b"trex", &words(&[0, id, 1, duration, 4, 0])));
        }
        bytes.extend(atom(b"mvex", &trexs));
        let moov_start = bytes.windows(4).position(|window| window == b"moov").unwrap() - 4;
        let moov_size = (bytes.len() - moov_start) as u32;
        bytes[moov_start..moov_start + 4].copy_from_slice(&moov_size.to_be_bytes());
        bytes
    }

    #[test]
    fn unselected_track_duration_still_controls_segment_continuation() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut bytes = with_duplicate_tracks();
        let mdhds: Vec<_> = bytes.windows(4).enumerate()
            .filter_map(|(i, window)| (window == b"mdhd").then_some(i)).collect();
        assert_eq!(mdhds.len(), 3);
        bytes[mdhds[1] + 20..mdhds[1] + 24].copy_from_slice(&33u32.to_be_bytes());
        bytes.extend(atom(b"moof", &[]));
        let mut reader = batch_reader(bytes, Arc::new(AtomicBool::new(false)));
        assert!(reader.next_packet_with(&mut Visitor { panic: false, fail: false }).unwrap());
        assert!(reader.next_packet_with(&mut Visitor { panic: false, fail: false }).unwrap());
        assert!(reader.next_packet_with(&mut Visitor { panic: false, fail: false }).is_err());
    }

    fn sidx_atom(id: u32, timescale: u32, duration: u32) -> Vec<u8> {
        let mut body = words(&[0, id, timescale, 0, 0]);
        body.extend(0u16.to_be_bytes());
        body.extend(1u16.to_be_bytes());
        body.extend(words(&[4, duration, 0]));
        atom(b"sidx", &body)
    }
    fn insert_sidx(mut bytes: Vec<u8>, entries: &[Vec<u8>]) -> Vec<u8> {
        let moov = bytes.windows(4).position(|window| window == b"moov").unwrap() - 4;
        bytes.splice(moov..moov, entries.iter().flatten().copied());
        bytes
    }
    #[test]
    fn batch_sidx_replay_accumulates_selected_and_validates_unselected_ids() {
        use std::sync::{Arc, atomic::AtomicBool};
        let bytes = insert_sidx(fragmented_tracks(false), &[
            sidx_atom(1, 8000, 10), sidx_atom(99, 1000, 1), sidx_atom(1, 8000, 20),
        ]);
        let reader = batch_reader(bytes, Arc::new(AtomicBool::new(false)));
        assert_eq!(reader.tracks()[0].duration.unwrap().get(), 30);
        let invalid = insert_sidx(fragmented_tracks(false), &[
            sidx_atom(99, 1000, 1), sidx_atom(1, 8000, 5), sidx_atom(99, 2000, 1),
        ]);
        let mut input = MediaSourceStream::new(Box::new(Cursor::new(invalid)), Default::default());
        input.read_quad_bytes().unwrap();
        assert!(matches!(IsoMp4Reader::try_new_batch_with_storage(input, FormatOptions::default(), || {
            Ok(Box::new(Cursor::new(Vec::new())))
        }), Err(Error::Unsupported(_))));
    }

    struct CountedInput {
        input: Cursor<Vec<u8>>,
        bytes: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }
    impl Read for CountedInput {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            let count = self.input.read(buffer)?;
            self.bytes.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
            Ok(count)
        }
    }
    impl Seek for CountedInput {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> { self.input.seek(position) }
    }
    impl MediaSource for CountedInput {
        fn is_seekable(&self) -> bool { true }
        fn byte_len(&self) -> Option<u64> { Some(self.input.get_ref().len() as u64) }
    }
    struct FailingInput { input: Cursor<Vec<u8>>, fail_at: u64 }
    impl Read for FailingInput {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            if self.input.position() >= self.fail_at { return Err(std::io::Error::other("injected source read")); }
            let remaining = (self.fail_at - self.input.position()) as usize;
            let count = buffer.len().min(remaining);
            self.input.read(&mut buffer[..count])
        }
    }
    impl Seek for FailingInput {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> { self.input.seek(position) }
    }
    impl MediaSource for FailingInput {
        fn is_seekable(&self) -> bool { true }
        fn byte_len(&self) -> Option<u64> { Some(self.input.get_ref().len() as u64) }
    }
    #[test]
    fn sidx_preflight_preserves_physical_source_failure() {
        let mut bytes = fixture();
        let mdat_start = bytes.windows(4).position(|word| word == b"mdat").unwrap() - 4;
        let padding = atom(b"free", &vec![0; 131_072]);
        bytes.splice(mdat_start..mdat_start, padding);
        let source = FailingInput { input: Cursor::new(bytes), fail_at: 65_536 };
        let mut input = MediaSourceStream::new(Box::new(source), Default::default());
        input.read_quad_bytes().unwrap();
        let result = IsoMp4Reader::try_new_batch_with_storage(input, FormatOptions::default(), || {
            Ok(Box::new(Cursor::new(Vec::new())))
        });
        assert!(matches!(result, Err(Error::IoError(_))));
    }

    #[test]
    fn variable_fragment_runs_do_not_reparse_per_packet() {
        use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
        let measure = |count: usize| {
            let mut bytes = with_duplicate_tracks();
            let mut trexs = Vec::new();
            for id in [1, 2, 1] { trexs.extend(atom(b"trex", &words(&[0, id, 1, 1, 1, 0]))); }
            bytes.extend(atom(b"mvex", &trexs));
            let moov = bytes.windows(4).position(|word| word == b"moov").unwrap() - 4;
            let moov_size = (bytes.len() - moov) as u32;
            bytes[moov..moov + 4].copy_from_slice(&moov_size.to_be_bytes());
            let gap = atom(b"free", &vec![0; 131_072]);
            let make_moof = |offset| {
                let mut trun = words(&[0x301, count as u32, offset]);
                for _ in 0..count { trun.extend(words(&[1, 1])); }
                let traf = atom(b"traf", &[atom(b"tfhd", &words(&[0, 1])), atom(b"trun", &trun)].concat());
                atom(b"moof", &[atom(b"mfhd", &words(&[0, 1])), traf].concat())
            };
            let offset = (make_moof(0).len() + gap.len() + 8) as u32;
            bytes.extend(make_moof(offset)); bytes.extend(gap); bytes.extend(atom(b"mdat", &vec![0x5a; count]));
            let reads = Arc::new(AtomicUsize::new(0));
            let source = CountedInput { input: Cursor::new(bytes), bytes: Arc::clone(&reads) };
            let mut input = MediaSourceStream::new(Box::new(source), Default::default());
            input.read_quad_bytes().unwrap();
            let mut reader = IsoMp4Reader::try_new_batch_with_storage(input, FormatOptions::default(), || Ok(Box::new(Cursor::new(Vec::new())))).unwrap();
            let mut packets = Vec::new();
            while let Some(packet) = reader.next_packet().unwrap() { packets.push((packet.pts.get(), packet.data.len())); }
            assert_eq!(packets.len(), 2 + count * 2);
            for index in 0..count { assert_eq!(&packets[2 + index * 2..4 + index * 2], &[(32 + index as i64, 1), (32 + index as i64, 1)]); }
            reads.load(Ordering::Relaxed)
        };
        let small = measure(64);
        let large = measure(1024);
        println!("variable run source bytes: 64 samples={small}, 1024 samples={large}");
        assert!(large < small * 40, "64 samples read {small}, 1024 samples read {large}");
    }

    #[test]
    fn sidx_replay_scales_linearly_for_fixed_distinct_ids() {
        use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
        let measure = |count: usize| {
            let indexes = (0..count).map(|n| sidx_atom(if n % 2 == 0 { 1 } else { 99 }, 8000, 1)).collect::<Vec<_>>();
            let bytes = insert_sidx(fragmented_tracks(false), &indexes);
            let reads = Arc::new(AtomicUsize::new(0));
            let source = CountedInput { input: Cursor::new(bytes), bytes: Arc::clone(&reads) };
            let mut input = MediaSourceStream::new(Box::new(source), Default::default());
            input.read_quad_bytes().unwrap();
            IsoMp4Reader::try_new_batch_with_storage(input, FormatOptions::default(), || {
                Ok(Box::new(Cursor::new(Vec::new())))
            }).expect("batch reader");
            reads.load(Ordering::Relaxed)
        };
        let small = measure(32);
        let large = measure(256);
        assert!(large < small * 12, "32 indexes read {small}, 256 indexes read {large}");
    }

    #[test]
    fn replayed_moov_preserves_nested_oversized_mdat_handling() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut bytes = fixture();
        let moov_start = bytes.windows(4).position(|word| word == b"moov").unwrap() - 4;
        bytes.extend(1000u32.to_be_bytes());
        bytes.extend(b"mdat");
        let moov_size = (bytes.len() - moov_start) as u32;
        bytes[moov_start..moov_start + 4].copy_from_slice(&moov_size.to_be_bytes());
        let mut reader = batch_reader(bytes, Arc::new(AtomicBool::new(false)));
        assert!(reader.next_packet().unwrap().is_some());
        assert!(reader.next_packet().unwrap().is_none());
    }

    struct DeclaredLongInput { data: Cursor<Vec<u8>>, declared: u64 }
    impl Read for DeclaredLongInput {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> { self.data.read(buffer) }
    }
    impl Seek for DeclaredLongInput {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
            match position {
                SeekFrom::End(delta) => {
                    let position = self.declared.checked_add_signed(delta).ok_or_else(|| std::io::Error::other("invalid seek"))?;
                    self.data.seek(SeekFrom::Start(position))
                }
                _ => self.data.seek(position),
            }
        }
    }
    impl MediaSource for DeclaredLongInput {
        fn is_seekable(&self) -> bool { true }
        fn byte_len(&self) -> Option<u64> { Some(self.declared) }
    }

    #[test]
    fn preflight_distinguishes_short_header_from_short_physical_source() {
        let open = |source: Box<dyn MediaSource>| {
            let mut input = MediaSourceStream::new(source, Default::default());
            input.read_quad_bytes().unwrap();
            IsoMp4Reader::try_new_batch_with_storage(input, FormatOptions::default(), || Ok(Box::new(Cursor::new(Vec::new()))))
        };
        for tail in 0..8 {
            let mut bytes = fixture();
            bytes[8] = 0xff; // Earlier invalid ftyp.
            bytes.extend(1u32.to_be_bytes()); bytes.extend(b"free");
            bytes.extend(std::iter::repeat_n(0, tail));
            assert!(matches!(open(Box::new(Cursor::new(bytes))),
                Err(Error::DecodeError("isomp4 (ftyp): major brand contains non-ASCII bytes"))));
        }
        let mut bytes = fixture();
        bytes[8] = 0xff;
        bytes.extend(1u32.to_be_bytes()); bytes.extend(b"free");
        let declared = bytes.len() as u64 + 4;
        let source = DeclaredLongInput { data: Cursor::new(bytes), declared };
        assert!(matches!(open(Box::new(source)), Err(Error::IoError(error)) if error.kind() == std::io::ErrorKind::UnexpectedEof));
    }

    #[test]
    fn preflight_defers_invalid_top_level_headers_to_original_order() {
        fn open(bytes: Vec<u8>) -> Result<IsoMp4Reader<'static>> {
            let mut input = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
            input.read_quad_bytes().unwrap();
            IsoMp4Reader::try_new_batch_with_storage(input, FormatOptions::default(), || Ok(Box::new(Cursor::new(Vec::new()))))
        }
        let mut bad_ftyp_first = fixture();
        bad_ftyp_first[8] = 0xff;
        bad_ftyp_first.extend(4u32.to_be_bytes()); bad_ftyp_first.extend(b"free");
        assert!(matches!(open(bad_ftyp_first), Err(Error::DecodeError("isomp4 (ftyp): major brand contains non-ASCII bytes"))));
        let mut bad_header_first = fixture();
        let mvhd = bad_header_first.windows(4).position(|word| word == b"mvhd").unwrap();
        bad_header_first[mvhd..mvhd + 4].copy_from_slice(b"xxxx");
        let moov = bad_header_first.windows(4).position(|word| word == b"moov").unwrap() - 4;
        let bad_header = [4u32.to_be_bytes().as_slice(), b"free"].concat();
        bad_header_first.splice(moov..moov, bad_header);
        assert!(matches!(open(bad_header_first), Err(Error::DecodeError("isomp4: invalid atom size"))));
        let mut mismatch_first = insert_sidx(fixture(), &[sidx_atom(99, 1000, 1), sidx_atom(99, 2000, 1)]);
        mismatch_first.extend(4u32.to_be_bytes()); mismatch_first.extend(b"free");
        assert!(matches!(open(mismatch_first), Err(Error::Unsupported(_))));
        let mut header_first = fixture();
        let moov = header_first.windows(4).position(|word| word == b"moov").unwrap() - 4;
        header_first.splice(moov..moov, [4u32.to_be_bytes().as_slice(), b"free"].concat());
        header_first.extend(sidx_atom(99, 1000, 1)); header_first.extend(sidx_atom(99, 2000, 1));
        assert!(matches!(open(header_first), Err(Error::DecodeError("isomp4: invalid atom size"))));
    }

    #[test]
    fn sidx_preflight_releases_errors_in_original_atom_order() {
        fn open(bytes: Vec<u8>) -> Result<IsoMp4Reader<'static>> {
            let mut input = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
            input.read_quad_bytes().unwrap();
            IsoMp4Reader::try_new_batch_with_storage(input, FormatOptions::default(), || {
                Ok(Box::new(Cursor::new(Vec::new())))
            })
        }
        fn break_mvhd(bytes: &mut [u8]) {
            let pos = bytes.windows(4).position(|window| window == b"mvhd").unwrap();
            bytes[pos..pos + 4].copy_from_slice(b"xxxx");
        }
        let indexes = [sidx_atom(99, 1000, 1), sidx_atom(99, 2000, 1)];
        let mut earlier = insert_sidx(fragmented_tracks(false), &indexes);
        break_mvhd(&mut earlier);
        assert!(matches!(open(earlier), Err(Error::Unsupported(_))));
        let mut later = fragmented_tracks(false);
        break_mvhd(&mut later);
        later.extend(indexes.concat());
        assert!(matches!(open(later), Err(Error::DecodeError("isomp4 (moov): missing mvhd atom"))));
    }

    #[test]
    fn batch_source_walk_preserves_positional_trex_and_original_count_validation() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut reader = batch_reader(fragmented_tracks(false), Arc::new(AtomicBool::new(false)));
        let mut durations = Vec::new();
        for index in 0..reader.track_count() {
            let tables = reader.load_table_state(index).unwrap();
            durations.push(tables.descriptor.unwrap().trex.unwrap().2);
            reader.store_table_state(index, tables).unwrap();
        }
        assert_eq!(durations, [11, 33]);
        let mut input = MediaSourceStream::new(Box::new(Cursor::new(fragmented_tracks(true))), Default::default());
        input.read_quad_bytes().unwrap();
        assert!(IsoMp4Reader::try_new_batch_with_storage(input, FormatOptions::default(), || {
            Ok(Box::new(Cursor::new(Vec::new())))
        }).is_err());
    }

    struct FailingStorage {
        data: Cursor<Vec<u8>>,
        fail_read: std::sync::Arc<std::sync::atomic::AtomicBool>,
        fail_write: bool,
    }
    impl Read for FailingStorage {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            if self.fail_read.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(std::io::Error::other("injected storage read"));
            }
            self.data.read(buffer)
        }
    }
    impl Write for FailingStorage {
        fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
            if self.fail_write { return Err(std::io::Error::other("injected storage write")); }
            self.data.write(buffer)
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    impl Seek for FailingStorage {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> { self.data.seek(pos) }
    }
    #[test]
    fn superseded_duplicate_moov_does_not_open_scratch() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        let mut bytes = with_duplicate_tracks();
        let unique = fixture();
        let moov_start = unique.windows(4).position(|word| word == b"moov").unwrap() - 4;
        bytes.extend_from_slice(&unique[moov_start..]);
        let called = Arc::new(AtomicBool::new(false));
        let mut reader = batch_reader(bytes, Arc::clone(&called));
        assert!(!called.load(Ordering::SeqCst));
        assert_eq!(reader.track_count(), 1);
        assert!(reader.next_packet().unwrap().is_some());
        assert!(reader.next_packet().unwrap().is_none());
    }

    #[test]
    fn many_duplicate_ordinals_keep_only_one_track_and_dense_records() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut bytes = fixture();
        let moov_start = bytes.windows(4).position(|word| word == b"moov").unwrap() - 4;
        let trak_start = bytes.windows(4).position(|word| word == b"trak").unwrap() - 4;
        let trak_len = u32::from_be_bytes(bytes[trak_start..trak_start + 4].try_into().unwrap()) as usize;
        let trak = bytes[trak_start..trak_start + trak_len].to_vec();
        for _ in 1..128 { bytes.extend(&trak); }
        let moov_size = (bytes.len() - moov_start) as u32;
        bytes[moov_start..moov_start + 4].copy_from_slice(&moov_size.to_be_bytes());
        let mut reader = batch_reader(bytes, Arc::new(AtomicBool::new(false)));
        assert_eq!(reader.track_count(), 128);
        assert_eq!(reader.tracks.len(), 1);
        assert!(reader.track_states.is_empty());
        assert!(reader.sample_tables.is_empty());
        assert!(reader.moov.traks.is_empty());
        assert_eq!(reader.batch_storage.as_mut().unwrap().seek(SeekFrom::End(0)).unwrap(), 128 * 672);
        let mut packets = 0;
        while reader.next_packet().unwrap().is_some() { packets += 1; }
        assert_eq!(packets, 128);
    }

    #[test]
    fn duplicate_timestamp_ties_choose_original_ordinal() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut bytes = with_duplicate_tracks();
        let media = bytes.windows(4).position(|word| word == b"mdat").unwrap() + 4;
        bytes[media] = 0x11;
        bytes[media + 1] = 0x22;
        let offsets: Vec<_> = bytes.windows(4).enumerate()
            .filter_map(|(i, word)| (word == b"stco").then_some(i)).collect();
        let offset = u32::from_be_bytes(bytes[offsets[2] + 12..offsets[2] + 16].try_into().unwrap());
        bytes[offsets[2] + 12..offsets[2] + 16].copy_from_slice(&(offset + 1).to_be_bytes());
        let mut reader = batch_reader(bytes, Arc::new(AtomicBool::new(false)));
        assert_eq!(reader.next_packet().unwrap().unwrap().data[0], 0x11);
        assert_eq!(reader.next_packet().unwrap().unwrap().data[0], 0x22);
        assert!(reader.next_packet().unwrap().is_none());
    }

    #[test]
    fn duplicate_ordinals_interleave_by_normalized_time() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut bytes = with_duplicate_tracks();
        let find = |kind: &[u8; 4]| -> Vec<usize> {
            bytes.windows(4).enumerate().filter_map(|(i, word)| (word == kind).then_some(i)).collect()
        };
        let mdhd = find(b"mdhd"); let stts = find(b"stts"); let stsc = find(b"stsc");
        let stsz = find(b"stsz"); let stco = find(b"stco");
        let media = bytes.windows(4).position(|word| word == b"mdat").unwrap() + 4;
        for n in 0..4 { bytes[media + 32 * n] = 0x11; bytes[media + 32 * n + 1] = 0x22; }
        bytes[mdhd[2] + 16..mdhd[2] + 20].copy_from_slice(&16000u32.to_be_bytes());
        for pos in stts { bytes[pos + 12..pos + 16].copy_from_slice(&4u32.to_be_bytes()); bytes[pos + 16..pos + 20].copy_from_slice(&8u32.to_be_bytes()); }
        for pos in stsc { bytes[pos + 16..pos + 20].copy_from_slice(&4u32.to_be_bytes()); }
        for pos in stsz { bytes[pos + 8..pos + 12].copy_from_slice(&32u32.to_be_bytes()); bytes[pos + 12..pos + 16].copy_from_slice(&4u32.to_be_bytes()); }
        let offset = u32::from_be_bytes(bytes[stco[2] + 12..stco[2] + 16].try_into().unwrap());
        bytes[stco[2] + 12..stco[2] + 16].copy_from_slice(&(offset + 1).to_be_bytes());
        let mut reader = batch_reader(bytes, Arc::new(AtomicBool::new(false)));
        let mut order = Vec::new();
        while let Some(packet) = reader.next_packet().unwrap() { order.push(packet.data[0]); }
        assert_eq!(order, [0x11, 0x22, 0x22, 0x11, 0x22, 0x22, 0x11, 0x11]);
    }

    #[test]
    fn duplicate_fragment_run_cursors_resume_from_storage() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut bytes = with_duplicate_tracks();
        let mut trexs = Vec::new();
        for id in [1, 2, 1] { trexs.extend(atom(b"trex", &words(&[0, id, 1, 8, 32, 0]))); }
        bytes.extend(atom(b"mvex", &trexs));
        let moov_start = bytes.windows(4).position(|window| window == b"moov").unwrap() - 4;
        let moov_size = (bytes.len() - moov_start) as u32;
        bytes[moov_start..moov_start + 4].copy_from_slice(&moov_size.to_be_bytes());
        let make_moof = |sequence, offset| {
            let traf = atom(b"traf", &[
                atom(b"tfhd", &words(&[0, 1])),
                atom(b"trun", &words(&[1, 2, offset])),
            ].concat());
            atom(b"moof", &[atom(b"mfhd", &words(&[0, sequence])), traf].concat())
        };
        let offset = make_moof(1, 0).len() as u32 + 8;
        bytes.extend(make_moof(1, offset));
        bytes.extend(atom(b"mdat", &[0x5a; 64]));
        bytes.extend(make_moof(2, offset));
        bytes.extend(atom(b"mdat", &[0x5a; 64]));
        let mut reader = batch_reader(bytes, Arc::new(AtomicBool::new(false)));
        let mut times = Vec::new();
        while let Some(packet) = reader.next_packet().unwrap() { times.push(packet.pts.get()); }
        assert_eq!(times, [0, 0, 32, 32, 40, 40, 48, 48, 56, 56]);
    }

    #[test]
    fn duplicate_table_cursors_preserve_interleaved_sample_times() {
        use std::sync::{Arc, atomic::AtomicBool};
        let mut bytes = with_duplicate_tracks();
        let positions = |kind: &[u8; 4]| -> Vec<usize> {
            bytes.windows(4).enumerate().filter_map(|(i, word)| (word == kind).then_some(i)).collect()
        };
        let stts = positions(b"stts");
        let stsc = positions(b"stsc");
        let stsz = positions(b"stsz");
        for pos in stts { bytes[pos + 12..pos + 16].copy_from_slice(&4u32.to_be_bytes()); bytes[pos + 16..pos + 20].copy_from_slice(&8u32.to_be_bytes()); }
        for pos in stsc { bytes[pos + 16..pos + 20].copy_from_slice(&4u32.to_be_bytes()); }
        for pos in stsz { bytes[pos + 8..pos + 12].copy_from_slice(&32u32.to_be_bytes()); bytes[pos + 12..pos + 16].copy_from_slice(&4u32.to_be_bytes()); }
        let mut reader = batch_reader(bytes, Arc::new(AtomicBool::new(false)));
        assert!(reader.sample_tables.is_empty());
        let mut times = Vec::new();
        while let Some(packet) = reader.next_packet().unwrap() { times.push(packet.pts.get()); }
        assert_eq!(times, [0, 0, 8, 8, 16, 16, 24, 24]);
    }

    #[test]
    fn duplicate_track_storage_failures_remain_io_errors_and_latch() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        let source = |bytes| {
            let mut input = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
            input.read_quad_bytes().unwrap();
            input
        };
        let fail_read = Arc::new(AtomicBool::new(false));
        let handle = Arc::clone(&fail_read);
        let mut reader = IsoMp4Reader::try_new_batch_with_storage(source(with_duplicate_tracks()), FormatOptions::default(), move || {
            Ok(Box::new(FailingStorage { data: Cursor::new(Vec::new()), fail_read: handle, fail_write: false }))
        }).expect("batch reader");
        fail_read.store(true, Ordering::SeqCst);
        assert!(matches!(reader.next_packet_with(&mut Visitor { panic: false, fail: false }), Err(Error::IoError(_))));
        assert!(reader.next_packet().is_err());
        let result = IsoMp4Reader::try_new_batch_with_storage(source(with_duplicate_tracks()), FormatOptions::default(), || {
            Ok(Box::new(FailingStorage { data: Cursor::new(Vec::new()), fail_read: Arc::new(AtomicBool::new(false)), fail_write: true }))
        });
        assert!(matches!(result, Err(Error::IoError(_))));
    }

    #[test]
    fn batch_source_walk_selects_duplicate_ordinals_and_only_then_opens_storage() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        let called = Arc::new(AtomicBool::new(false));
        let mut unique = batch_reader(fixture(), Arc::clone(&called));
        assert!(!called.load(Ordering::SeqCst));
        assert_eq!(unique.tracks().len(), 1);
        assert!(unique.next_packet_with(&mut Visitor { panic: false, fail: false }).unwrap());
        assert!(!unique.next_packet_with(&mut Visitor { panic: false, fail: false }).unwrap());
        let called = Arc::new(AtomicBool::new(false));
        let mut duplicate = batch_reader(with_duplicate_tracks(), Arc::clone(&called));
        assert!(called.load(Ordering::SeqCst));
        assert_eq!(duplicate.tracks().len(), 1);
        assert_eq!(duplicate.track_count(), 2);
        assert!(duplicate.track_states.is_empty());
        assert_eq!(duplicate.batch_storage.as_mut().unwrap().seek(SeekFrom::End(0)).unwrap(), 1344);
        assert_eq!(duplicate.read_track_state(0).unwrap().next_sample, 0);
        assert_eq!(duplicate.read_track_state(1).unwrap().next_sample, 0);
        assert!(duplicate.tracks().iter().all(|track| track.id == 1));
        assert!(duplicate.next_packet_with(&mut Visitor { panic: false, fail: false }).unwrap());
        assert!(duplicate.next_packet_with(&mut Visitor { panic: false, fail: false }).unwrap());
        assert!(!duplicate.next_packet_with(&mut Visitor { panic: false, fail: false }).unwrap());
        assert_eq!(duplicate.read_track_state(0).unwrap().next_sample, 1);
        assert_eq!(duplicate.read_track_state(1).unwrap().next_sample, 1);
    }

    #[test]
    fn packet_callback_latches_error_and_panic() {
        let mut reader = reader();
        assert!(reader.next_packet_with(&mut Visitor { panic: false, fail: true }).is_err());
        assert!(reader.next_packet().is_err());
        assert!(reader.seek(SeekMode::Accurate, SeekTo::Timestamp { ts: Timestamp::ZERO, track_id: 1 }).is_err());
        let mut reader = self::reader();
        assert!(catch_unwind(AssertUnwindSafe(|| {
            let _ = reader.next_packet_with(&mut Visitor { panic: true, fail: false });
        })).is_err());
        assert!(reader.next_packet().is_err());
        let mut reader = self::reader();
        assert!(reader.next_packet_with(&mut Visitor { panic: false, fail: false }).expect("packet"));
        assert!(!reader.next_packet_with(&mut Visitor { panic: false, fail: false }).expect("end"));
        let mut reader = self::reader();
        reader.enable_batch_pcm(1, std::num::NonZeroUsize::new(4).unwrap(),
            std::num::NonZeroUsize::new(4).unwrap()).expect("PCM mode");
        assert!(catch_unwind(AssertUnwindSafe(|| {
            let _ = reader.next_packet_with(&mut Visitor { panic: false, fail: false });
        })).is_err());
        assert!(reader.next_packet().is_err());
    }
}
