// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use symphonia_core::errors::{Error, Result};
use symphonia_core::io::MediaSourceStream;
use symphonia_core::units::TimeBase;

use crate::demuxer::TrackState;
use crate::ebml::{EbmlIterator, EbmlIteratorState, ReplayBoundary, terminal_seek_error};
use crate::schema::{MkvElement, MkvSchema};
use crate::segment::TrackElement;

/// Replay an effective Tracks element to recover the final definition of an ID.
/// The checkpoint is taken with Tracks as the iterator's current element.
pub(crate) fn effective_track_state(
    it: &mut EbmlIterator<MediaSourceStream<'_>, MkvSchema>,
    tracks: &EbmlIteratorState<MkvSchema>,
    track_id: u32,
    time_base: TimeBase,
) -> Result<Option<TrackState>> {
    let saved = it.save_state();
    let result = (|| {
        it.restore_state(tracks.clone()).map_err(terminal_seek_error)?;
        it.push_element()?;
        let mut effective = None;
        while let Some(header) = it.next_header()? {
            if header.element_type() == MkvElement::TrackEntry {
                let entry = it.read_master_element::<TrackElement>()?;
                let number = u32::try_from(entry.number.get())
                    .map_err(|_| Error::Unsupported("mkv: track number too large (report this)"))?;
                let track_time_base = time_base.scale(entry.track_timestamp_scale)
                    .ok_or(Error::DecodeError("mkv: track timebase is invalid"))?;
                if number == track_id {
                    effective = Some(TrackState {
                        track_num: number,
                        default_frame_duration: entry.default_duration,
                        codec_delay: entry.codec_delay,
                        track_time_base,
                        track_timestamp_scale: entry.track_timestamp_scale,
                    });
                }
            }
        }
        it.pop_element()?;
        Ok(effective)
    })();
    let restored = it.restore_state(saved).map_err(terminal_seek_error);
    match result {
        Ok(value) => { restored?; Ok(value) }
        Err(error) => {
            symphonia_core::packet::complete_packet_range(Err(error), restored)?;
            unreachable!("an operation error cannot become success")
        }
    }
}

/// Ordered parsing phases within one physical element.
#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum ContentPhase {
    Header,
    Timestamp,
    BlockGroup,
    BlockId,
    BlockFrames,
}

/// The first content termination encountered while walking block headers.
pub(crate) struct ContentTermination {
    pub(crate) position: u64,
    pub(crate) phase: ContentPhase,
    pub(crate) operation: u32,
    pub(crate) error: Option<Error>,
}
impl ContentTermination {
    pub(crate) fn key(&self) -> (u64, ContentPhase, u32) {
        (self.position, self.phase, self.operation)
    }
}

/// Minimum block ID above `after`, including IDs absent from Tracks.
pub(crate) struct IdWalk {
    pub(crate) next: Option<u32>,
    pub(crate) terminal: Option<ContentTermination>,
}

pub(crate) fn next_block_id(
    it: &mut EbmlIterator<MediaSourceStream<'_>, MkvSchema>,
    start: &EbmlIteratorState<MkvSchema>,
    after: Option<u32>,
) -> Result<IdWalk> {
    if after == Some(u32::MAX) {
        return Ok(IdWalk { next: None, terminal: None });
    }
    walk_blocks(it, start, after, None)
}

pub(crate) fn validate_block_id(
    it: &mut EbmlIterator<MediaSourceStream<'_>, MkvSchema>,
    start: &EbmlIteratorState<MkvSchema>,
    id: u32,
    state: Option<TrackState>,
) -> Result<Option<ContentTermination>> {
    Ok(walk_blocks(it, start, None, Some((id, state)))?.terminal)
}

fn walk_blocks(
    it: &mut EbmlIterator<MediaSourceStream<'_>, MkvSchema>,
    start: &EbmlIteratorState<MkvSchema>,
    after: Option<u32>,
    target: Option<(u32, Option<TrackState>)>,
) -> Result<IdWalk> {
    use std::collections::{HashMap, VecDeque};
    use crate::ebml::{EbmlError, read_unsigned_vint};
    use crate::lacing::extract_frame_ranges;
    use crate::segment::{BlockGroupRange, SegmentTicks};
    let mut states = HashMap::new();
    let target_id = if let Some((id, state)) = target {
        if let Some(state) = state { states.insert(id, state); }
        Some(id)
    } else {
        None
    };
    let saved = it.save_state();
    it.set_replay_headers(true);
    let operation = (|| -> Result<IdWalk> {
        it.restore_state(start.clone()).map_err(terminal_seek_error)?;
        let mut timestamp: Option<SegmentTicks> = None;
        let mut next = None;
        let mut eof = false;
        loop {
            let mut position = it.pos();
            let mut phase = ContentPhase::Header;
            let step = (|| -> Result<bool> {
                match it.next_header()? {
                    None => match it.parent() {
                        None => return Ok(false),
                        Some(parent) => {
                            if parent.element_type() == MkvElement::Cluster { timestamp = None; }
                            it.pop_element()?;
                        }
                    },
                    Some(header) => {
                        let header = *header;
                        position = header.pos();
                        match header.element_type() {
                            MkvElement::Cluster => {
                                timestamp = None;
                                it.push_element()?;
                            }
                            MkvElement::Timestamp => {
                                if it.parent().is_some_and(|p| p.element_type() == MkvElement::Cluster) {
                                    phase = ContentPhase::Timestamp;
                                    timestamp = it.read_u64()?.map(SegmentTicks::from);
                                }
                            }
                            kind @ (MkvElement::SimpleBlock | MkvElement::BlockGroup) if timestamp.is_some() => {
                                let (block, len, duration) = if kind == MkvElement::SimpleBlock {
                                    (header.data_pos(), header.data_size().ok_or(EbmlError::UnknownElementDataSize)?, None)
                                } else {
                                    phase = ContentPhase::BlockGroup;
                                    let group = it.read_master_element::<BlockGroupRange>()?;
                                    (group.start, group.len, group.duration)
                                };
                                phase = ContentPhase::BlockId;
                                let id = it.with_replay_range(block, len, |mut reader| {
                                    u32::try_from(read_unsigned_vint(&mut reader)?)
                                        .map_err(|_| Error::DecodeError("mkv: track number exceeds u32"))
                                })?;
                                if target_id == Some(id) {
                                    let end = block.checked_add(len).ok_or(Error::DecodeError("mkv: block end overflow"))?;
                                    let mut frames = VecDeque::new();
                                    let cluster_ts = timestamp.ok_or(Error::DecodeError("mkv: missing cluster timestamp"))?;
                                    phase = ContentPhase::BlockFrames;
                                    let valid = it.with_replay_range(block, len, |reader| {
                                        extract_frame_ranges(reader, end, duration, cluster_ts, &states, &mut frames)
                                    })?;
                                    if !valid { eof = true; return Ok(false); }
                                } else if target_id.is_none() && after.is_none_or(|previous| id > previous) {
                                    next = Some(next.map_or(id, |current: u32| current.min(id)));
                                }
                            }
                            _ => (),
                        }
                    }
                }
                Ok(true)
            })();
            match step {
                Ok(true) => (),
                Ok(false) => return Ok(IdWalk { next, terminal: eof.then_some(ContentTermination { position, phase, operation: 0, error: None }) }),
                Err(Error::IoError(error)) if error.get_ref().is_some_and(|source| source.is::<ReplayBoundary>()) => {
                    return Ok(IdWalk { next, terminal: Some(ContentTermination { position, phase, operation: 0, error: Some(Error::IoError(error)) }) });
                }
                Err(Error::IoError(error)) => return Err(Error::IoError(error)),
                Err(error) => return Ok(IdWalk { next, terminal: Some(ContentTermination { position, phase, operation: 0, error: Some(error) }) }),
            }
        }
    })();
    it.set_replay_headers(false);
    let restored = it.restore_state(saved).map_err(terminal_seek_error);
    match operation {
        Ok(value) => { restored?; Ok(value) }
        Err(error) => {
            symphonia_core::packet::complete_packet_range(Err(error), restored)?;
            unreachable!("an operation error cannot become success")
        }
    }
}
