// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use symphonia_core::audio::{AsGenericAudioBufferRef, Audio, AudioBuffer, GenericAudioBufferRef};
use symphonia_core::codecs::CodecInfo;
use symphonia_core::codecs::audio::{
    AudioCodecId, AudioCodecParameters, AudioDecoder, AudioDecoderOptions, FinalizeResult,
};
use symphonia_core::codecs::registry::{RegisterableAudioDecoder, SupportedAudioCodec};
use symphonia_core::errors::{Result, decode_error, unsupported_error};
use symphonia_core::io::{BufReader, FinitePacketInput, FiniteStream};
use symphonia_core::packet::{PacketInfo, PacketRef};
use symphonia_core::support_audio_codec;

#[cfg(feature = "mp1")]
use symphonia_core::codecs::audio::well_known::CODEC_ID_MP1;
#[cfg(feature = "mp2")]
use symphonia_core::codecs::audio::well_known::CODEC_ID_MP2;
#[cfg(feature = "mp3")]
use symphonia_core::codecs::audio::well_known::CODEC_ID_MP3;

use super::{common::*, header};

#[cfg(feature = "mp1")]
use crate::layer1;
#[cfg(feature = "mp2")]
use crate::layer2;
#[cfg(feature = "mp3")]
use crate::layer3;

enum State {
    #[cfg(feature = "mp1")]
    Layer1(layer1::Layer1),
    #[cfg(feature = "mp2")]
    Layer2(layer2::Layer2),
    #[cfg(feature = "mp3")]
    Layer3(Box<layer3::Layer3>),
}

impl State {
    fn new(codec: AudioCodecId) -> Self {
        match codec {
            #[cfg(feature = "mp1")]
            CODEC_ID_MP1 => State::Layer1(layer1::Layer1::new()),
            #[cfg(feature = "mp2")]
            CODEC_ID_MP2 => State::Layer2(layer2::Layer2::new()),
            #[cfg(feature = "mp3")]
            CODEC_ID_MP3 => State::Layer3(Box::new(layer3::Layer3::new())),
            _ => unreachable!(),
        }
    }
}

/// MPEG1 and MPEG2 audio layer 1, 2, and 3 decoder.
pub struct MpaDecoder {
    opts: AudioDecoderOptions,
    params: AudioCodecParameters,
    state: State,
    buf: AudioBuffer<f32>,
}

impl MpaDecoder {
    pub fn try_new(params: &AudioCodecParameters, opts: &AudioDecoderOptions) -> Result<Self> {
        // This decoder only supports MP1, MP2, and MP3.
        match params.codec {
            #[cfg(feature = "mp1")]
            CODEC_ID_MP1 => (),
            #[cfg(feature = "mp2")]
            CODEC_ID_MP2 => (),
            #[cfg(feature = "mp3")]
            CODEC_ID_MP3 => (),
            _ => return unsupported_error("mpa: invalid codec"),
        }

        // Create decoder state.
        let state = State::new(params.codec);

        Ok(MpaDecoder {
            opts: *opts,
            params: params.clone(),
            state,
            buf: Default::default(),
        })
    }

    fn decode_inner(&mut self, packet: &PacketRef<'_>) -> Result<()> {
        let mut reader = packet.as_buf_reader();

        let header = header::read_frame_header(&mut reader)?;

        // The packet should be the size stated in the header.
        if header.frame_size != reader.bytes_available() as usize {
            return decode_error("mpa: invalid packet length");
        }

        self.decode_body(PacketInfo::from(packet), &header, &mut reader)
    }

    fn decode_body(
        &mut self,
        info: PacketInfo,
        header: &FrameHeader,
        reader: &mut BufReader<'_>,
    ) -> Result<()> {
        // The audio buffer can only be created after the first frame is decoded.
        if self.buf.is_unused() {
            self.buf = AudioBuffer::new(header.spec(), 1152);
        } else {
            // Ensure the packet contains an audio frame with the same signal specification as the
            // buffer.
            //
            // TODO: Is it worth it to support changing signal specifications?
            if self.buf.spec() != &header.spec() {
                return decode_error("mpa: invalid audio buffer signal spec for packet");
            }
        }

        // Clear the audio buffer.
        self.buf.clear();

        // Choose the decode step based on the MPEG layer and the current codec ID.
        match &mut self.state {
            #[cfg(feature = "mp1")]
            State::Layer1(layer) if header.layer == MpegLayer::Layer1 => {
                layer.decode(reader, header, &mut self.buf)?;
            }
            #[cfg(feature = "mp2")]
            State::Layer2(layer) if header.layer == MpegLayer::Layer2 => {
                layer.decode(reader, header, &mut self.buf)?;
            }
            #[cfg(feature = "mp3")]
            State::Layer3(layer) if header.layer == MpegLayer::Layer3 => {
                layer.decode(reader, header, &mut self.buf)?;
            }
            _ => return decode_error("mpa: invalid mpeg audio layer"),
        }

        // Trim gaps.
        if self.opts.gapless {
            self.buf
                .trim(info.trim_start.get() as usize, info.trim_end.get() as usize);
        }

        Ok(())
    }
}

impl AudioDecoder for MpaDecoder {
    fn codec_info(&self) -> &CodecInfo {
        // Return the codec that's in-use.
        &Self::supported_codecs()
            .iter()
            .find(|desc| desc.id == self.params.codec)
            .expect("codec registered in supported_codecs")
            .info
    }

    fn codec_params(&self) -> &AudioCodecParameters {
        &self.params
    }

    fn reset(&mut self) {
        // Fully reset the decoder state.
        self.state = State::new(self.params.codec);
    }

    fn decode_ref(&mut self, packet: &PacketRef<'_>) -> Result<GenericAudioBufferRef<'_>> {
        if let Err(e) = self.decode_inner(packet) {
            self.buf.clear();
            Err(e)
        } else {
            Ok(self.buf.as_generic_audio_buffer_ref())
        }
    }

    fn decode_input(
        &mut self,
        info: PacketInfo,
        mut data: &mut dyn FinitePacketInput,
    ) -> Result<GenericAudioBufferRef<'_>> {
        let result = (|| {
            let header = header::read_frame_header(&mut data)?;
            if u64::try_from(header.frame_size).ok() != Some(data.bytes_available()) {
                return decode_error("mpa: invalid packet length");
            }
            let mut body = vec![0; header.frame_size];
            data.read_buf_exact(&mut body)?;
            self.decode_body(info, &header, &mut BufReader::new(&body))
        })();
        if let Err(e) = result {
            self.buf.clear();
            Err(e)
        } else {
            Ok(self.buf.as_generic_audio_buffer_ref())
        }
    }

    fn finalize(&mut self) -> FinalizeResult {
        Default::default()
    }

    fn last_decoded(&self) -> GenericAudioBufferRef<'_> {
        self.buf.as_generic_audio_buffer_ref()
    }
}

impl RegisterableAudioDecoder for MpaDecoder {
    fn try_registry_new(
        params: &AudioCodecParameters,
        opts: &AudioDecoderOptions,
    ) -> Result<Box<dyn AudioDecoder>>
    where
        Self: Sized,
    {
        Ok(Box::new(MpaDecoder::try_new(params, opts)?))
    }

    fn supported_codecs() -> &'static [SupportedAudioCodec] {
        &[
            #[cfg(feature = "mp1")]
            support_audio_codec!(CODEC_ID_MP1, "mp1", "MPEG Audio Layer 1"),
            #[cfg(feature = "mp2")]
            support_audio_codec!(CODEC_ID_MP2, "mp2", "MPEG Audio Layer 2"),
            #[cfg(feature = "mp3")]
            support_audio_codec!(CODEC_ID_MP3, "mp3", "MPEG Audio Layer 3"),
        ]
    }
}

#[cfg(all(test, feature = "mp3"))]
mod tests {
    use super::*;
    use symphonia_core::audio::Audio;
    use symphonia_core::units::{Duration, Timestamp};

    fn samples(buf: GenericAudioBufferRef<'_>) -> Vec<Vec<f32>> {
        match buf {
            GenericAudioBufferRef::F32(buf) => buf.iter_planes().map(<[f32]>::to_vec).collect(),
            _ => panic!("MPEG decoder produces f32 samples"),
        }
    }

    #[test]
    fn ranged_input_matches_packet_with_prefix_trim_and_following_frame() {
        let mut params = AudioCodecParameters::new();
        params.for_codec(CODEC_ID_MP3);
        let mut stock = MpaDecoder::try_new(&params, &AudioDecoderOptions::default())
            .expect("valid MP3 parameters");
        let mut ranged = MpaDecoder::try_new(&params, &AudioDecoderOptions::default())
            .expect("valid MP3 parameters");
        // A complete MPEG-1 Layer III frame with empty side information and main data.
        let mut frame = vec![0; 417];
        frame[..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x00]);
        let mut prefixed = vec![0; 65_536];
        prefixed.extend_from_slice(&frame);
        for data in [&prefixed[..], &frame[..]] {
            let mut packet = PacketRef::new(0, Timestamp::ZERO, Duration::new(1152), data);
            packet.trim_start = Duration::new(11);
            packet.trim_end = Duration::new(7);
            let expected = samples(stock.decode_ref(&packet).expect("valid frame"));
            let actual = samples(
                ranged
                    .decode_input(PacketInfo::from(&packet), &mut BufReader::new(data))
                    .expect("valid ranged frame"),
            );
            assert_eq!(actual, expected);
            assert_eq!(actual[0].len(), 1134);
        }
        let mut trailing = frame.clone();
        trailing.push(0);
        let packet = PacketRef::new(0, Timestamp::ZERO, Duration::new(1152), &trailing);
        assert!(stock.decode_ref(&packet).is_err());
        assert!(
            ranged
                .decode_input(PacketInfo::from(&packet), &mut BufReader::new(&trailing))
                .is_err()
        );
        assert_eq!(ranged.last_decoded().frames(), 0);
    }
}
