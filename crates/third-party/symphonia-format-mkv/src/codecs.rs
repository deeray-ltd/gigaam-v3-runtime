// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::io::{self, Read};
use std::ops::Range;

use extra_data::{
    VIDEO_EXTRA_DATA_ID_AV1_DECODER_CONFIG, VIDEO_EXTRA_DATA_ID_AVC_DECODER_CONFIG,
    VIDEO_EXTRA_DATA_ID_HEVC_DECODER_CONFIG, VIDEO_EXTRA_DATA_ID_VP9_DECODER_CONFIG,
};
use log::warn;

use symphonia_common::mpeg::audio::read_audio_specific_config_prefix;
use symphonia_common::mpeg::video::{
    AVCDecoderConfigurationRecord, HEVCDecoderConfigurationRecord,
};
use symphonia_common::xiph::audio::flac::{MetadataBlockHeader, MetadataBlockType, StreamInfo};
use symphonia_core::audio::Channels;
use symphonia_core::audio::sample::SampleFormat;
use symphonia_core::codecs::audio::AudioCodecParameters;
use symphonia_core::codecs::audio::well_known::{CODEC_ID_FLAC, CODEC_ID_VORBIS};
use symphonia_core::codecs::audio::{AudioCodecId, CODEC_ID_NULL_AUDIO, well_known::*};
use symphonia_core::codecs::subtitle::{SubtitleCodecId, SubtitleCodecParameters, well_known::*};
use symphonia_core::codecs::video::{
    VIDEO_EXTRA_DATA_ID_NULL, VideoCodecId, VideoCodecParameters, VideoExtraData, well_known::*,
};
use symphonia_core::codecs::{CodecId, CodecParameters, CodecProfile};
use symphonia_core::errors::{Error, Result, decode_error};
use symphonia_core::io::{BufReader, MediaSourceStream, MediaSourceStreamOptions, ReadBytes, ReadOnlySource};

use crate::ebml::{BinaryData, EbmlIterator, ReadEbml};
use crate::lacing::read_xiph_sizes;
use crate::schema::MkvSchema;
use crate::segment::TrackElement;
use crate::vorbis::IDENTIFICATION_BYTES;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum CodecPrivateMode {
    Full,
    CompactVorbisSetup,
    BatchSelected,
    Omit,
}

pub(crate) fn is_known_audio_track(track: &TrackElement) -> bool {
    track.audio.is_some()
        && matches!(get_codec_id(track), Some(CodecId::Audio(id)) if id != CODEC_ID_NULL_AUDIO)
}

pub(crate) fn make_track_codec_params<R: ReadEbml + Send + Sync>(
    mut track: TrackElement,
    it: &mut EbmlIterator<R, MkvSchema>,
    private_mode: CodecPrivateMode,
) -> Result<Option<CodecParameters>> {
    // Get the codec ID for the track.
    let codec_id = get_codec_id(&track);
    let extra_data = match (codec_id, track.codec_private.take()) {
        (_, None) => None,
        (Some(CodecId::Audio(_)), Some(_)) if track.audio.is_none() => None,
        (Some(CodecId::Audio(CODEC_ID_VORBIS)), Some(BinaryData::Source(range))) => {
            let headers = vorbis_header_ranges(it, range)?;
            if private_mode == CodecPrivateMode::Omit {
                None
            }
            else {
                Some(vorbis_extra_data_from_source(
                    it,
                    headers,
                    private_mode,
                )?)
            }
        }
        (Some(CodecId::Audio(CODEC_ID_FLAC)), Some(BinaryData::Source(range))) => {
            let stream_info = it.with_binary_range(range.start, range.end - range.start, |mut reader| {
                flac_extra_data(&mut reader)
            })?;
            (private_mode != CodecPrivateMode::Omit).then_some(stream_info)
        }
        (Some(CodecId::Audio(CODEC_ID_AAC)), Some(BinaryData::Source(range)))
            if private_mode == CodecPrivateMode::BatchSelected =>
        {
            let len = range.end - range.start;
            Some(it.with_binary_range(range.start, len, |mut reader| {
                read_audio_specific_config_prefix(&mut reader, len)
            })?)
        }
        (Some(CodecId::Audio(id)), Some(BinaryData::Source(_)))
            if private_mode == CodecPrivateMode::BatchSelected && matches!(id,
                CODEC_ID_MP1 | CODEC_ID_MP2 | CODEC_ID_MP3 |
                CODEC_ID_PCM_S16BE | CODEC_ID_PCM_S24BE | CODEC_ID_PCM_S32BE |
                CODEC_ID_PCM_S16LE | CODEC_ID_PCM_S24LE | CODEC_ID_PCM_S32LE |
                CODEC_ID_PCM_F32LE | CODEC_ID_PCM_F64LE) => None,
        (_, Some(_)) if private_mode == CodecPrivateMode::Omit => None,
        (id, Some(private)) => {
            let bytes = match private {
                BinaryData::Inline(bytes) => bytes,
                BinaryData::Source(range) => {
                    let len = range.end - range.start;
                    let size = usize::try_from(len).map_err(|_| {
                        Error::LimitError("mkv: codec private data does not fit in memory")
                    })?;
                    it.with_binary_range(range.start, len, |mut reader| {
                        Ok(reader.read_boxed_slice_exact(size)?)
                    })?
                }
            };
            Some(match id {
                Some(CodecId::Audio(CODEC_ID_VORBIS)) => {
                    vorbis_extra_data_from_codec_private(&bytes)?
                }
                Some(CodecId::Audio(CODEC_ID_FLAC)) => flac_extra_data(&mut BufReader::new(&bytes))?,
                _ => bytes,
            })
        }
    };
    let (profile, level) = get_codec_profile_and_level(&track, extra_data.as_deref());

    match codec_id {
        Some(CodecId::Audio(id)) => make_audio_codec_params(id, profile, track, extra_data),
        Some(CodecId::Video(id)) => make_video_codec_params(id, profile, level, track, extra_data),
        Some(CodecId::Subtitle(id)) => make_subtitle_codec_params(id, extra_data),
        _ => Ok(None),
    }
}

fn make_audio_codec_params(
    id: AudioCodecId,
    profile: Option<CodecProfile>,
    track: TrackElement,
    extra_data: Option<Box<[u8]>>,
) -> Result<Option<CodecParameters>> {
    // A nested audio track element in expected in the track element.
    let audio = match track.audio {
        Some(audio) => audio,
        None => {
            warn!("expected audio element in track element");
            return Ok(None);
        }
    };

    let mut codec_params = AudioCodecParameters::new();

    codec_params.for_codec(id);

    if let Some(profile) = profile {
        codec_params.with_profile(profile);
    }

    codec_params.with_sample_rate(audio.sampling_frequency.round() as u32);
    codec_params.with_channels(Channels::Discrete(audio.channels.get() as u16));

    let format = audio.bit_depth.and_then(|bits| match bits.get() {
        8 => Some(SampleFormat::S8),
        16 => Some(SampleFormat::S16),
        24 => Some(SampleFormat::S24),
        32 => Some(SampleFormat::S32),
        _ => None,
    });

    if let Some(format) = format {
        codec_params.with_sample_format(format);
    }

    if let Some(bits) = audio.bit_depth {
        codec_params.with_bits_per_sample(bits.get() as u32);
    }

    if let Some(extra_data) = extra_data {
        codec_params.with_extra_data(extra_data);
    }

    Ok(Some(CodecParameters::Audio(codec_params)))
}

fn make_video_codec_params(
    id: VideoCodecId,
    profile: Option<CodecProfile>,
    level: Option<u32>,
    track: TrackElement,
    extra_data: Option<Box<[u8]>>,
) -> Result<Option<CodecParameters>> {
    // A nested video track element in expected in the track element.
    let video = match track.video {
        Some(video) => video,
        None => {
            warn!("expected video element in track element");
            return Ok(None);
        }
    };

    let mut codec_params = VideoCodecParameters {
        codec: id,
        width: Some(
            u16::try_from(video.pixel_width.get())
                .map_err(|_| Error::Unsupported("mkv: video width too large"))?,
        ),
        height: Some(
            u16::try_from(video.pixel_height.get())
                .map_err(|_| Error::Unsupported("mkv: video height too large"))?,
        ),
        ..Default::default()
    };

    if let Some(profile) = profile {
        codec_params.with_profile(profile);
    }

    if let Some(level) = level {
        codec_params.with_level(level);
    }

    if let Some(data) = extra_data {
        let extra_data_id = match id {
            CODEC_ID_H264 => VIDEO_EXTRA_DATA_ID_AVC_DECODER_CONFIG,
            CODEC_ID_HEVC => VIDEO_EXTRA_DATA_ID_HEVC_DECODER_CONFIG,
            CODEC_ID_VP9 => VIDEO_EXTRA_DATA_ID_VP9_DECODER_CONFIG,
            CODEC_ID_AV1 => VIDEO_EXTRA_DATA_ID_AV1_DECODER_CONFIG,
            _ => VIDEO_EXTRA_DATA_ID_NULL,
        };
        codec_params.add_extra_data(VideoExtraData { id: extra_data_id, data });
    }

    for block in track.block_addition_mappings {
        if let Some(extra_data) = block.extra_data {
            codec_params.add_extra_data(extra_data);
        }
    }

    Ok(Some(CodecParameters::Video(codec_params)))
}

fn make_subtitle_codec_params(
    id: SubtitleCodecId,
    extra_data: Option<Box<[u8]>>,
) -> Result<Option<CodecParameters>> {
    let mut codec_params = SubtitleCodecParameters::new();

    codec_params.for_codec(id);

    if let Some(extra_data) = extra_data {
        codec_params.with_extra_data(extra_data);
    }

    Ok(Some(CodecParameters::Subtitle(codec_params)))
}

const VORBIS_PACKET_TYPE_IDENTIFICATION: u8 = 1;
const VORBIS_PACKET_TYPE_SETUP: u8 = 5;

// Extra data parsing
fn vorbis_extra_data_from_codec_private(extra: &[u8]) -> Result<Box<[u8]>> {
    // Private Data for this codec has the following layout:
    // - 1 byte that represents number of packets minus one;
    // - Xiph coded lengths of packets, length of the last packet must be deduced (as in Xiph lacing)
    // - packets in order:
    //    - The Vorbis identification header
    //    - Vorbis comment header
    //    - codec setup header

    let mut reader = BufReader::new(extra);
    let packet_count = reader.read_byte()? as usize;
    let packet_lengths = read_xiph_sizes(&mut reader, packet_count)?;

    let mut packets = Vec::new();
    for length in packet_lengths {
        packets.push(reader.read_boxed_slice_exact(length as usize)?);
    }

    let last_packet_length = extra.len() - reader.pos() as usize;
    packets.push(reader.read_boxed_slice_exact(last_packet_length)?);

    let mut ident_header = None;
    let mut setup_header = None;

    for packet in packets {
        match packet.first().copied() {
            Some(VORBIS_PACKET_TYPE_IDENTIFICATION) => {
                ident_header = Some(packet);
            }
            Some(VORBIS_PACKET_TYPE_SETUP) => {
                setup_header = Some(packet);
            }
            _ => {
                log::debug!("unsupported vorbis packet type");
            }
        }
    }

    // This is layout expected currently by Vorbis codec.
    Ok([
        ident_header.ok_or(Error::DecodeError("mkv: missing vorbis identification packet"))?,
        setup_header.ok_or(Error::DecodeError("mkv: missing vorbis setup packet"))?,
    ]
    .concat()
    .into_boxed_slice())
}

fn vorbis_header_ranges<R: ReadEbml>(
    it: &mut EbmlIterator<R, MkvSchema>,
    range: Range<u64>,
) -> Result<[(u64, u64); 2]> {
    let (mut start, mut packet_lengths) =
        it.with_binary_range(range.start, range.end - range.start, |mut reader| {
            let count = usize::from(reader.read_byte()?);
            let lengths = read_xiph_sizes(&mut reader, count)?;
            Ok((reader.pos(), lengths))
        })?;
    let remaining = range.end.checked_sub(start)
        .ok_or(Error::DecodeError("mkv: vorbis packet lengths exceed codec private data"))?;
    let last_length = packet_lengths.iter()
        .try_fold(remaining, |left, &len| left.checked_sub(len))
        .ok_or(Error::DecodeError("mkv: vorbis packet sizes exceed codec private data"))?;
    packet_lengths.push(last_length);

    // Identify the last packet of each required type by reading its first byte.
    // The comment and any other unneeded packets can remain in the source.
    let mut ident = None;
    let mut setup = None;
    for len in packet_lengths {
        if len != 0 {
            let kind = it.with_binary_range(start, 1, |mut reader| Ok(reader.read_byte()?))?;
            match kind {
                VORBIS_PACKET_TYPE_IDENTIFICATION => ident = Some((start, len)),
                VORBIS_PACKET_TYPE_SETUP => setup = Some((start, len)),
                _ => (),
            }
        }
        start += len;
    }

    Ok([
        ident.ok_or(Error::DecodeError("mkv: missing vorbis identification packet"))?,
        setup.ok_or(Error::DecodeError("mkv: missing vorbis setup packet"))?,
    ])
}

struct ConcatenatedRanges<'a, R: ReadEbml> {
    it: &'a mut EbmlIterator<R, MkvSchema>,
    ranges: [(u64, u64); 2],
    pos: u64,
}

impl<R: ReadEbml> Read for ConcatenatedRanges<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let (start, len, offset) = if self.pos < self.ranges[0].1 {
            (self.ranges[0].0, self.ranges[0].1, self.pos)
        } else {
            (self.ranges[1].0, self.ranges[1].1, self.pos - self.ranges[0].1)
        };
        if offset >= len || buf.is_empty() {
            return Ok(0);
        }
        let available = len - offset;
        let count = usize::try_from(available.min(u64::try_from(buf.len()).map_err(io::Error::other)?))
            .map_err(io::Error::other)?;
        self.it.with_binary_range(start + offset, u64::try_from(count).map_err(io::Error::other)?, |mut reader| {
            reader.read_buf_exact(&mut buf[..count])?;
            Ok(())
        }).map_err(io::Error::other)?;
        self.pos += u64::try_from(count).map_err(io::Error::other)?;
        Ok(count)
    }
}

fn vorbis_extra_data_from_source<R: ReadEbml + Send + Sync>(
    it: &mut EbmlIterator<R, MkvSchema>,
    ranges: [(u64, u64); 2],
    private_mode: CodecPrivateMode,
) -> Result<Box<[u8]>> {
    let total = ranges[0].1.checked_add(ranges[1].1)
        .ok_or(Error::LimitError("mkv: vorbis headers exceed addressable range"))?;
    let compact_setup = private_mode == CodecPrivateMode::BatchSelected
        || (private_mode == CodecPrivateMode::CompactVorbisSetup
            && usize::try_from(ranges[0].1).ok() == Some(IDENTIFICATION_BYTES));
    let retained = if compact_setup {
        let source = ConcatenatedRanges { it, ranges, pos: 0 };
        let mut reader = MediaSourceStream::new(
            Box::new(ReadOnlySource::new(source)), MediaSourceStreamOptions::default(),
        );
        let mut ident = [0; IDENTIFICATION_BYTES];
        ReadBytes::read_buf_exact(&mut reader, &mut ident)?;
        let setup_len = symphonia_codec_vorbis::vorbis_setup_prefix_len(&ident, &mut reader)?;
        u64::try_from(IDENTIFICATION_BYTES).map_err(|_| Error::LimitError("mkv: identification length"))?
            .checked_add(setup_len)
            .ok_or(Error::LimitError("mkv: vorbis headers exceed addressable range"))?
    } else {
        total
    };
    let size = usize::try_from(retained)
        .map_err(|_| Error::LimitError("mkv: vorbis headers do not fit in memory"))?;
    let mut extra = Vec::new();
    extra.try_reserve_exact(size)
        .map_err(|_| Error::LimitError("mkv: could not allocate vorbis headers"))?;
    extra.resize(size, 0);
    let mut source = ConcatenatedRanges { it, ranges, pos: 0 };
    source.read_exact(&mut extra)?;
    Ok(extra.into_boxed_slice())
}

fn flac_extra_data(reader: &mut impl ReadBytes) -> Result<Box<[u8]>> {
    let marker = reader.read_quad_bytes()?;
    if marker != *b"fLaC" {
        return decode_error("mkv (flac): missing flac stream marker");
    }

    // Only STREAMINFO is needed by the decoder. The batch reader restricts
    // reads and skips to the declared codec private range.
    loop {
        let header = MetadataBlockHeader::read(reader)?;

        match header.block_type {
            MetadataBlockType::StreamInfo => {
                // Ensure the stream information block is the expected size.
                if !StreamInfo::is_valid_size(u64::from(header.block_len)) {
                    return decode_error("mkv (flac): invalid stream info block length");
                }

                let length = usize::try_from(header.block_len)
                    .map_err(|_| Error::DecodeError("mkv (flac): stream info length exceeds usize"))?;
                break Ok(reader.read_boxed_slice_exact(length)?);
            }
            _ => reader.ignore_bytes(u64::from(header.block_len))?,
        }
    }
}

fn get_codec_id(track: &TrackElement) -> Option<CodecId> {
    let bit_depth = track.audio.as_ref().and_then(|a| a.bit_depth);

    let codec_id = match track.codec_id.as_str() {
        // Audio Codecs
        "A_MPEG/L1" => CodecId::Audio(CODEC_ID_MP1),
        "A_MPEG/L2" => CodecId::Audio(CODEC_ID_MP2),
        "A_MPEG/L3" => CodecId::Audio(CODEC_ID_MP3),
        "A_FLAC" => CodecId::Audio(CODEC_ID_FLAC),
        "A_OPUS" => CodecId::Audio(CODEC_ID_OPUS),
        "A_VORBIS" => CodecId::Audio(CODEC_ID_VORBIS),
        "A_AAC/MPEG2/MAIN" | "A_AAC/MPEG2/LC" | "A_AAC/MPEG2/LC/SBR" | "A_AAC/MPEG2/SSR"
        | "A_AAC/MPEG4/MAIN" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG4/LC/SBR" | "A_AAC/MPEG4/SSR"
        | "A_AAC/MPEG4/LTP" | "A_AAC" => CodecId::Audio(CODEC_ID_AAC),
        "A_MPC" => CodecId::Audio(CODEC_ID_MUSEPACK),
        "A_AC3" | "A_AC3/BSID9" | "A_AC3/BSID10" => CodecId::Audio(CODEC_ID_AC3),
        "A_EAC3" => CodecId::Audio(CODEC_ID_EAC3),
        "A_TRUEHD" => CodecId::Audio(CODEC_ID_TRUEHD),
        "A_ALAC" => CodecId::Audio(CODEC_ID_ALAC),
        "A_DTS" => CodecId::Audio(CODEC_ID_DCA),
        // A_DTS/EXPRESS
        // A_DTS/LOSSLESS
        "A_TTA1" => CodecId::Audio(CODEC_ID_TTA),
        "A_WAVPACK4" => CodecId::Audio(CODEC_ID_WAVPACK),
        "A_ATRAC/AT1" => CodecId::Audio(CODEC_ID_ATRAC1),
        "A_REAL/ATRC" => CodecId::Audio(CODEC_ID_ATRAC3),
        "A_REAL/14_4" => CodecId::Audio(CODEC_ID_RA10),
        "A_REAL/28_8" => CodecId::Audio(CODEC_ID_RA20),
        "A_REAL/COOK" => CodecId::Audio(CODEC_ID_COOK),
        "A_REAL/SIPR" => CodecId::Audio(CODEC_ID_SIPR),
        "A_REAL/RALF" => CodecId::Audio(CODEC_ID_RALF),
        "A_PCM/INT/BIG" => match bit_depth?.get() {
            16 => CodecId::Audio(CODEC_ID_PCM_S16BE),
            24 => CodecId::Audio(CODEC_ID_PCM_S24BE),
            32 => CodecId::Audio(CODEC_ID_PCM_S32BE),
            _ => return None,
        },
        "A_PCM/INT/LIT" => match bit_depth?.get() {
            16 => CodecId::Audio(CODEC_ID_PCM_S16LE),
            24 => CodecId::Audio(CODEC_ID_PCM_S24LE),
            32 => CodecId::Audio(CODEC_ID_PCM_S32LE),
            _ => return None,
        },
        "A_PCM/FLOAT/IEEE" => match bit_depth?.get() {
            32 => CodecId::Audio(CODEC_ID_PCM_F32LE),
            64 => CodecId::Audio(CODEC_ID_PCM_F64LE),
            _ => return None,
        },
        // A_MS/ACM
        // A_QUICKTIME
        // A_QUICKTIME/QDMC
        // A_QUICKTIME/QDM2

        // Video Codecs
        "V_MJPEG" => CodecId::Video(CODEC_ID_MJPEG),
        "V_MPEG4/MS/V3" => CodecId::Video(CODEC_ID_MSMPEG4V3),
        "V_MPEG1" => CodecId::Video(CODEC_ID_MPEG1),
        "V_MPEG2" => CodecId::Video(CODEC_ID_MPEG2),
        "V_MPEG4/ISO/SP" | "V_MPEG4/ISO/ASP" => CodecId::Video(CODEC_ID_MPEG4),
        "V_MPEG4/ISO/AVC" | "V_MPEG4/ISO/AP" => CodecId::Video(CODEC_ID_H264),
        "V_MPEGH/ISO/HEVC" => CodecId::Video(CODEC_ID_HEVC),
        "V_REAL/RV10" => CodecId::Video(CODEC_ID_RV10),
        "V_REAL/RV20" => CodecId::Video(CODEC_ID_RV20),
        "V_REAL/RV30" => CodecId::Video(CODEC_ID_RV30),
        "V_REAL/RV40" => CodecId::Video(CODEC_ID_RV40),
        "V_THEORA" => CodecId::Video(CODEC_ID_THEORA),
        "V_VP8" => CodecId::Video(CODEC_ID_VP8),
        "V_VP9" => CodecId::Video(CODEC_ID_VP9),
        "V_AV1" => CodecId::Video(CODEC_ID_AV1),
        "V_AVS2" => CodecId::Video(CODEC_ID_AVS2),
        "V_AVS3" => CodecId::Video(CODEC_ID_AVS3),
        // V_MS/VFW/FOURCC WVC1 (VC-1)
        // V_UNCOMPRESSED
        // V_QUICKTIME
        // V_PRORES
        // V_FFV1

        // Subtitle Codecs
        "S_TEXT/UTF8" => CodecId::Subtitle(CODEC_ID_TEXT_UTF8),
        "S_TEXT/SSA" => CodecId::Subtitle(CODEC_ID_SSA),
        "S_TEXT/ASS" => CodecId::Subtitle(CODEC_ID_ASS),
        "S_TEXT/WEBVTT" => CodecId::Subtitle(CODEC_ID_WEBVTT),
        "S_IMAGE/BMP" => CodecId::Subtitle(CODEC_ID_BMP),
        "S_VOBSUB" => CodecId::Subtitle(CODEC_ID_VOBSUB),
        "S_DVBSUB" => CodecId::Subtitle(CODEC_ID_DVBSUB),
        "S_HDMV/PGS" => CodecId::Subtitle(CODEC_ID_HDMV_PGS),
        "S_HDMV/TEXTST" => CodecId::Subtitle(CODEC_ID_HDMV_TEXTST),
        "S_KATE" => CodecId::Subtitle(CODEC_ID_KATE),
        // S_ARIBSUB

        // Other Codecs
        _ => {
            log::info!("unknown codec: {}", track.codec_id);
            return None;
        }
    };

    Some(codec_id)
}

fn get_codec_profile_and_level(
    track: &TrackElement,
    extra_data: Option<&[u8]>,
) -> (Option<CodecProfile>, Option<u32>) {
    use symphonia_core::codecs::audio::well_known::profiles::{
        CODEC_PROFILE_AAC_HE, CODEC_PROFILE_AAC_LC, CODEC_PROFILE_AAC_LTP, CODEC_PROFILE_AAC_MAIN,
        CODEC_PROFILE_AAC_SSR,
    };
    use symphonia_core::codecs::video::well_known::profiles::{
        CODEC_PROFILE_MPEG4_ADVANCED_SIMPLE, CODEC_PROFILE_MPEG4_SIMPLE,
    };

    match track.codec_id.as_str() {
        // Audio Codecs
        "A_AAC" | "A_AAC/MPEG2/LC" | "A_AAC/MPEG4/LC" => (Some(CODEC_PROFILE_AAC_LC), None),
        "A_AAC/MPEG2/MAIN" | "A_AAC/MPEG4/MAIN" => (Some(CODEC_PROFILE_AAC_MAIN), None),
        "A_AAC/MPEG2/LC/SBR" | "A_AAC/MPEG4/LC/SBR" => (Some(CODEC_PROFILE_AAC_HE), None),
        "A_AAC/MPEG2/SSR" | "A_AAC/MPEG4/SSR" => (Some(CODEC_PROFILE_AAC_SSR), None),
        "A_AAC/MPEG4/LTP" => (Some(CODEC_PROFILE_AAC_LTP), None),

        // Video Codecs
        "V_MPEG4/ISO/SP" => (Some(CODEC_PROFILE_MPEG4_SIMPLE), None),
        "V_MPEG4/ISO/ASP" => (Some(CODEC_PROFILE_MPEG4_ADVANCED_SIMPLE), None),
        "V_MPEG4/ISO/AVC" | "V_MPEG4/ISO/AP" => {
            // Parse AVCDecoderConfigurationRecord extra data to acquire the profile and level.
            extra_data
                .and_then(|buf| AVCDecoderConfigurationRecord::read(buf).ok())
                .map(|cfg| (Some(cfg.profile), Some(cfg.level)))
                .unwrap_or_else(|| (None, None))
        }
        "V_MPEGH/ISO/HEVC" => {
            // Parse HevcDecoderConfigurationRecord extra data to acquire the profile and level.
            extra_data
                .and_then(|buf| HEVCDecoderConfigurationRecord::read(buf).ok())
                .map(|cfg| (Some(cfg.profile), Some(cfg.level)))
                .unwrap_or_else(|| (None, None))
        }

        // Other Codecs
        _ => (None, None),
    }
}

#[cfg(test)]
mod batch_private_tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn vorbis_prefix_follows_concatenation_across_header_ranges() -> Result<()> {
        let fixture = include_bytes!("../../../format-codecs/tests/fixtures/vorbis-sine.mkv");
        let ident_at = fixture.windows(7).position(|w| w == b"\x01vorbis")
            .expect("fixture has an identification header");
        let setup_at = fixture.windows(7).position(|w| w == b"\x05vorbis")
            .expect("fixture has a setup header");
        let ident = &fixture[ident_at..ident_at + IDENTIFICATION_BYTES];
        let setup = &fixture[setup_at..];
        let mut baseline = BufReader::new(setup);
        let setup_len = usize::try_from(symphonia_codec_vorbis::vorbis_setup_prefix_len(ident, &mut baseline)?)
            .map_err(|_| Error::LimitError("test setup prefix exceeds usize"))?;

        // The selected setup may begin inside the identification range.
        let mut long_ident = ident.to_vec();
        long_ident.extend_from_slice(&setup[..setup_len]);
        let mut second = b"\x05vorbis".to_vec();
        second.resize(1024 * 1024, 0);
        let mut bytes = long_ident.clone();
        bytes.extend_from_slice(&second);
        let total = u64::try_from(bytes.len()).map_err(|_| Error::LimitError("test input"))?;
        let first_len = u64::try_from(long_ident.len()).map_err(|_| Error::LimitError("test input"))?;
        let second_len = u64::try_from(second.len()).map_err(|_| Error::LimitError("test input"))?;
        let source = MediaSourceStream::new(Box::new(Cursor::new(bytes)), MediaSourceStreamOptions::default());
        let mut it = EbmlIterator::new(source, MkvSchema, Some(total), true);
        let actual = vorbis_extra_data_from_source(&mut it, [(0, first_len), (first_len, second_len)], CodecPrivateMode::BatchSelected)?;
        assert_eq!(&*actual, &long_ident);

        // The public non-batch no-cues path retains the full concatenation for
        // unusual identification lengths, including the trailing setup range.
        let mut bytes = long_ident.clone();
        bytes.extend_from_slice(&second);
        let source = MediaSourceStream::new(Box::new(Cursor::new(bytes.clone())), MediaSourceStreamOptions::default());
        let mut it = EbmlIterator::new(source, MkvSchema, Some(total), true);
        let actual = vorbis_extra_data_from_source(&mut it, [(0, first_len), (first_len, second_len)], CodecPrivateMode::CompactVorbisSetup)?;
        assert_eq!(&*actual, bytes);

        // A short identification range takes its framing byte from the setup range.
        let mut short_ident = ident[..IDENTIFICATION_BYTES - 1].to_vec();
        let mut second = vec![5]; // A setup packet type is not a valid framing byte.
        second.extend_from_slice(setup);
        let first_len = u64::try_from(short_ident.len()).map_err(|_| Error::LimitError("test input"))?;
        let second_len = u64::try_from(second.len()).map_err(|_| Error::LimitError("test input"))?;
        short_ident.extend_from_slice(&second);
        let total = u64::try_from(short_ident.len()).map_err(|_| Error::LimitError("test input"))?;
        let source = MediaSourceStream::new(Box::new(Cursor::new(short_ident)), MediaSourceStreamOptions::default());
        let mut it = EbmlIterator::new(source, MkvSchema, Some(total), true);
        assert!(vorbis_extra_data_from_source(&mut it, [(0, first_len), (first_len, second_len)], CodecPrivateMode::BatchSelected).is_err());
        Ok(())
    }
    fn elements(mut input: &[u8]) -> Result<Vec<(&[u8], &[u8])>> {
        let mut result = Vec::new();
        while let Some(&first) = input.first() {
            let id_width = usize::try_from(first.leading_zeros() + 1).map_err(|_| Error::DecodeError("test id"))?;
            let (id, rest) = input.split_at_checked(id_width).ok_or(Error::DecodeError("test id"))?;
            let width = usize::try_from(rest.first().ok_or(Error::DecodeError("test size"))?.leading_zeros() + 1)
                .map_err(|_| Error::DecodeError("test size"))?;
            let (size, rest) = rest.split_at_checked(width).ok_or(Error::DecodeError("test size"))?;
            let value = size.iter().fold(0_u64, |n, b| (n << 8) | u64::from(*b));
            let marker = 1_u64 << (7 * width);
            let len = usize::try_from(value - marker).map_err(|_| Error::DecodeError("test length"))?;
            let (body, tail) = rest.split_at_checked(len).ok_or(Error::DecodeError("test body"))?;
            result.push((id, body));
            input = tail;
        }
        Ok(result)
    }

    fn element(id: &[u8], body: &[u8]) -> Result<Vec<u8>> {
        let len = u64::try_from(body.len()).map_err(|_| Error::DecodeError("test length"))?;
        let width = (1_usize..=8).find(|width| len < (1_u64 << (7 * width)) - 1)
            .ok_or(Error::DecodeError("test length"))?;
        let size = (len | (1_u64 << (7 * width))).to_be_bytes();
        let mut out = id.to_vec();
        out.extend_from_slice(&size[8 - width..]);
        out.extend_from_slice(body);
        Ok(out)
    }

    fn change_tracks(input: &[u8], expected: &mut Vec<u8>) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for (id, body) in elements(input)? {
            let updated = if id == b"\x18\x53\x80\x67" || id == b"\x16\x54\xae\x6b" || id == b"\xae" {
                change_tracks(body, expected)?
            } else if id == b"\x63\xa2" {
                let mut reader = BufReader::new(body);
                let count = usize::from(reader.read_byte()?);
                let lengths = read_xiph_sizes(&mut reader, count)?;
                let start = usize::try_from(reader.pos()).map_err(|_| Error::DecodeError("test position"))?;
                let first = usize::try_from(lengths[0]).map_err(|_| Error::DecodeError("test length"))?;
                let second = usize::try_from(lengths[1]).map_err(|_| Error::DecodeError("test length"))?;
                let ident = &body[start..start + first];
                let comment = &body[start + first..start + first + second];
                let setup = &body[start + first + second..];
                let mut new_ident = ident.to_vec();
                new_ident.extend_from_slice(setup);
                expected.extend_from_slice(&new_ident);
                expected.extend_from_slice(setup);
                let mut private = vec![2];
                for len in [new_ident.len(), comment.len()] {
                    private.resize(private.len() + len / 255, 255);
                    private.push(u8::try_from(len % 255).map_err(|_| Error::DecodeError("test lace"))?);
                }
                private.extend_from_slice(&new_ident);
                private.extend_from_slice(comment);
                private.extend_from_slice(setup);
                private
            } else { body.to_vec() };
            out.extend_from_slice(&element(id, &updated)?);
        }
        Ok(out)
    }

    #[test]
    fn no_cues_public_reader_preserves_unusual_identification_extra_data() -> Result<()> {
        use symphonia_core::formats::{FormatOptions, FormatReader};
        let fixture = include_bytes!("../../../format-codecs/tests/fixtures/vorbis-sine.mkv");
        let mut expected = Vec::new();
        let input = change_tracks(fixture, &mut expected)?;
        let source = MediaSourceStream::new(Box::new(Cursor::new(input)), MediaSourceStreamOptions::default());
        let reader = crate::MkvReader::try_new_with_cues(source, FormatOptions::default(), false)?;
        let extra = reader.tracks().first().and_then(|track| track.codec_params.as_ref())
            .and_then(|params| params.audio()).and_then(|audio| audio.extra_data.as_deref())
            .ok_or(Error::DecodeError("test missing extra data"))?;
        assert_eq!(extra, expected);
        Ok(())
    }

}
