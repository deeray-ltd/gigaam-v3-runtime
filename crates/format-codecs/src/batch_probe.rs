// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.

use gigaam_audio::{AudioContext, AudioError, AudioScratch};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::LazyLock;
use symphonia::core::{
    errors::Result,
    formats::{
        Attachment, FormatInfo, FormatOptions, FormatReader, MediaInfo, SeekMode, SeekTo, SeekedTo,
        Track, TrackType,
        probe::{FormatFactoryFn, Probe, ProbeFormatData, ProbeableFormat, Score, Scoreable},
        well_known::{FORMAT_ID_ISOMP4, FORMAT_ID_MKV, FORMAT_ID_OGG},
    },
    io::{MediaSource, MediaSourceStream, ScopedStream},
    meta::{ChapterGroup, Metadata},
    packet::Packet,
};
use symphonia::default::formats::{
    AdtsReader, FlacReader, IsoMp4Reader, MkvReader, MpaReader, OggReader, WavReader,
};

pub(crate) const BATCH_PCM_MAX_FRAMES: usize = 8192;

pub(crate) fn open_batch_format<'source>(
    info: FormatInfo,
    factory: FormatFactoryFn,
    source: MediaSourceStream<'source>,
    options: FormatOptions,
    context: &AudioContext,
) -> Result<Box<dyn FormatReader + 'source>> {
    match info.format {
        FORMAT_ID_OGG => Ok(Box::new(OggReader::try_new_batch_with_setup(
            source,
            options,
            symphonia::default::codecs::VorbisDecoder::setup_prefix_len,
        )?)),
        FORMAT_ID_ISOMP4 => {
            let mut reader = IsoMp4Reader::try_new_batch_with_storage(source, options, || {
                let storage = context.create_scratch().map_err(AudioError::into_io)?;
                Ok(Box::new(BatchScratch {
                    storage,
                    context: context.clone(),
                }))
            })?;
            configure_iso_pcm(&mut reader)?;
            Ok(Box::new(reader))
        }
        FORMAT_ID_MKV => {
            let mut reader = MkvReader::try_new_batch_selected_audio(source, options)?;
            configure_mkv_pcm(&mut reader)?;
            Ok(Box::new(reader))
        }
        _ => factory(source, options),
    }
}

/// Container state is charged against the existing batch scratch quota.
struct BatchScratch {
    storage: Box<dyn AudioScratch>,
    context: AudioContext,
}

impl Read for BatchScratch {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        self.context.checkpoint().map_err(AudioError::into_io)?;
        let count = self.storage.read(output).map_err(storage_io)?;
        if count == 0 && !output.is_empty() {
            return Err(
                AudioError::Storage("container state ended within a record".into()).into_io(),
            );
        }
        Ok(count)
    }
}

impl Write for BatchScratch {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.context.checkpoint().map_err(AudioError::into_io)?;
        let count = self.storage.write(data).map_err(storage_io)?;
        if count == 0 && !data.is_empty() {
            return Err(
                AudioError::Storage("container state write made no progress".into()).into_io(),
            );
        }
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.context.checkpoint().map_err(AudioError::into_io)?;
        self.storage.flush().map_err(storage_io)
    }
}

impl Seek for BatchScratch {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.context.checkpoint().map_err(AudioError::into_io)?;
        self.storage.seek(position).map_err(storage_io)
    }
}

fn storage_io(error: io::Error) -> io::Error {
    if error.kind() == io::ErrorKind::Interrupted {
        error
    } else {
        AudioError::Storage(error.to_string()).into_io()
    }
}

struct Sequential<R>(R);

impl<R: FormatReader> FormatReader for Sequential<R> {
    fn format_info(&self) -> &FormatInfo {
        self.0.format_info()
    }
    fn media_info(&self) -> &MediaInfo {
        self.0.media_info()
    }
    fn attachments(&self) -> &[Attachment] {
        self.0.attachments()
    }
    fn chapters(&self) -> Option<&ChapterGroup> {
        self.0.chapters()
    }
    fn metadata(&mut self) -> Metadata<'_> {
        self.0.metadata()
    }
    fn seek(&mut self, mode: SeekMode, to: SeekTo) -> Result<SeekedTo> {
        self.0.seek(mode, to)
    }
    fn tracks(&self) -> &[Track] {
        self.0.tracks()
    }
    fn next_packet(&mut self) -> Result<Option<Packet>> {
        self.0.next_packet()
    }
    fn into_inner<'s>(self: Box<Self>) -> MediaSourceStream<'s>
    where
        Self: 's,
    {
        Box::new(self.0).into_inner()
    }
}

impl<R: Scoreable> Scoreable for Sequential<R> {
    fn score(src: ScopedStream<&mut MediaSourceStream<'_>>) -> Result<Score> {
        R::score(src)
    }
}

impl<'input> ProbeableFormat<'input> for Sequential<IsoMp4Reader<'_>> {
    fn try_probe_new(
        mss: MediaSourceStream<'input>,
        opts: FormatOptions,
    ) -> Result<Box<dyn FormatReader + 'input>> {
        let mut reader = IsoMp4Reader::try_new_with_table_storage(mss, opts, true)?;
        configure_iso_pcm(&mut reader)?;
        Ok(Box::new(reader))
    }
    fn probe_data() -> &'static [ProbeFormatData] {
        IsoMp4Reader::probe_data()
    }
}

fn configure_iso_pcm(reader: &mut IsoMp4Reader<'_>) -> Result<()> {
    let track = reader.first_track_known_codec(TrackType::Audio).ok_or(
        symphonia::core::errors::Error::Unsupported("no audio track"),
    )?;
    let id = track.id;
    let geometry = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .map(crate::pcm_geometry::PcmFrameGeometry::from_params)
        .transpose()
        .map_err(|_| symphonia::core::errors::Error::DecodeError("invalid PCM geometry"))?
        .flatten();
    reader.select_for_batch(id)?;
    if let Some(geometry) = geometry {
        reader.enable_batch_pcm(
            id,
            geometry.frame_bytes,
            std::num::NonZeroUsize::new(BATCH_PCM_MAX_FRAMES).expect("PCM chunk bound is nonzero"),
        )?;
    }
    Ok(())
}

impl<'input> ProbeableFormat<'input> for Sequential<MkvReader<'_>> {
    fn try_probe_new(
        mss: MediaSourceStream<'input>,
        opts: FormatOptions,
    ) -> Result<Box<dyn FormatReader + 'input>> {
        let mut reader = MkvReader::try_new_batch_audio(mss, opts)?;
        configure_mkv_pcm(&mut reader)?;
        Ok(Box::new(reader))
    }
    fn probe_data() -> &'static [ProbeFormatData] {
        MkvReader::probe_data()
    }
}

fn configure_mkv_pcm(reader: &mut MkvReader<'_>) -> Result<()> {
    if let Some(track) = reader.first_track_known_codec(TrackType::Audio) {
        let id = track.id;
        let geometry = track
            .codec_params
            .as_ref()
            .and_then(|params| params.audio())
            .map(crate::pcm_geometry::PcmFrameGeometry::from_params)
            .transpose()
            .map_err(|_| symphonia::core::errors::Error::DecodeError("invalid PCM geometry"))?
            .flatten();
        reader.select_for_batch(id)?;
        if let Some(geometry) = geometry {
            reader.enable_batch_pcm(
                id,
                geometry.frame_bytes,
                std::num::NonZeroUsize::new(BATCH_PCM_MAX_FRAMES)
                    .expect("PCM chunk bound is nonzero"),
            )?;
        }
    }
    Ok(())
}

impl<'input> ProbeableFormat<'input> for Sequential<FlacReader<'_>> {
    fn try_probe_new(
        mut mss: MediaSourceStream<'input>,
        opts: FormatOptions,
    ) -> Result<Box<dyn FormatReader + 'input>> {
        if let Some(length) = mss.byte_len().filter(|_| mss.is_seekable()) {
            let start = mss.stream_position()?;
            if let Some(layout) = crate::flac_audio::audio_layout(&mut mss, start, length)? {
                let source = crate::flac_audio::FlacAudioSource::new(mss, layout);
                mss = MediaSourceStream::new(Box::new(source), Default::default());
            } else {
                mss.seek(SeekFrom::Start(start))?;
            }
        }
        Ok(Box::new(FlacReader::try_new(mss, opts)?))
    }

    fn probe_data() -> &'static [ProbeFormatData] {
        FlacReader::probe_data()
    }
}

impl<'input> ProbeableFormat<'input> for Sequential<OggReader<'_>> {
    fn try_probe_new(
        mss: MediaSourceStream<'input>,
        opts: FormatOptions,
    ) -> Result<Box<dyn FormatReader + 'input>> {
        Ok(Box::new(OggReader::try_new_batch(mss, opts)?))
    }

    fn probe_data() -> &'static [ProbeFormatData] {
        OggReader::probe_data()
    }
}

impl<'input> ProbeableFormat<'input> for Sequential<WavReader<'_>> {
    fn try_probe_new(
        mss: MediaSourceStream<'input>,
        opts: FormatOptions,
    ) -> Result<Box<dyn FormatReader + 'input>> {
        Ok(Box::new(WavReader::try_new_without_info(mss, opts)?))
    }

    fn probe_data() -> &'static [ProbeFormatData] {
        WavReader::probe_data()
    }
}

pub(crate) static BATCH_PROBE: LazyLock<Probe> = LazyLock::new(|| {
    let mut probe = Probe::default();
    probe.register_metadata::<symphonia::default::meta::Id3v2Reader<'_>>();
    probe.register_format::<AdtsReader<'_>>();
    probe.register_format::<Sequential<FlacReader<'_>>>();
    probe.register_format::<MpaReader<'_>>();
    probe.register_format::<Sequential<WavReader<'_>>>();
    probe.register_format::<Sequential<OggReader<'_>>>();
    probe.register_format::<Sequential<IsoMp4Reader<'_>>>();
    probe.register_format::<Sequential<MkvReader<'_>>>();
    probe
});

#[cfg(test)]
mod tests {
    use super::*;

    struct EmptyStorage;

    impl Read for EmptyStorage {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Ok(0)
        }
    }

    impl Write for EmptyStorage {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Ok(0)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Seek for EmptyStorage {
        fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
            Ok(0)
        }
    }

    #[test]
    fn scratch_operations_preserve_quota_io_and_cancellation_categories() {
        let mut scratch = BatchScratch {
            storage: Box::new(EmptyStorage),
            context: AudioContext::default(),
        };
        let mut output = [0];
        for result in [scratch.read_exact(&mut output), scratch.write_all(&output)] {
            let error = result.expect_err("a missing record or write failure must stop decoding");
            assert!(matches!(
                AudioError::from_input_io(error),
                AudioError::Storage(_)
            ));
        }
        scratch.context = AudioContext::new(
            || Err(AudioError::Cancelled("request cancelled".into())),
            || Ok(Box::new(EmptyStorage)),
        );
        let error = scratch
            .seek(SeekFrom::Start(0))
            .expect_err("a cancelled request must stop seeking");
        assert!(matches!(
            AudioError::from_input_io(error),
            AudioError::Cancelled(_)
        ));
    }
}
