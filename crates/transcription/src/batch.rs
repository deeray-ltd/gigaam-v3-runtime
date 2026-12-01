// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.
//
// This file is part of GigaAM v3 Runtime, free software distributed under
// the terms of the GNU Lesser General Public License, either version 3 of the
// License, or (at your option) any later version. See COPYING.LESSER and COPYING
// for the full terms. There is NO WARRANTY, to the extent permitted by law.

//! Single-channel batch transcription state and window orchestration.

use crate::channel_selection::OriginalChannel;
use crate::contracts::{
    BatchConfig, PadPolicy, StageTimings, Transcript, TranscriptWord, WindowProvenance,
    WordProvenance, checkpoint,
};
use crate::observations::{
    ObservationMode, WindowEvidence, WindowEvidenceInput, WindowKind, WindowTiming,
};
use crate::padding::pad_noise;
use crate::sample_windows::{SampleStride, SampleWindows};
use crate::stitch::{Window, WindowWords, seam};
use crate::vad_policy::{SpeechSegment, VadPolicyConfig, segments_from_probabilities};
use gigaam_audio::{ChannelAudio, FeatureMatrix, FrontendProcessor};
use gigaam_primitives::{trunc_f32_to_usize, usize_to_f32, usize_to_u64_checked};
use gigaam_recognition::{
    ExecutionControl, FrameRate, ScoreDetail, SpeechProbabilityDetector, WindowDecoder, vad::VAD_SR,
};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

/// Per-window geometry computed once by the window loop and threaded into per-window decoding,
/// so the same values back both the transcript word cut and, when enabled, the window-evidence
/// record. `subsampling_factor` is `None` unless a window-evidence observer is installed, so its
/// derivation (and any refusal it could produce) never runs on the plain transcription path.
struct WindowGeometry {
    channel: Option<OriginalChannel>,
    index: usize,
    kind: WindowKind,
    start_sec: f32,
    end_sec: f32,
    first_sample: usize,
    first_frame: usize,
    offset: f32,
    keep_until_sec: f32,
    subsampling_factor: Option<usize>,
    frontend_origin_sample: usize,
}

/// The waveform crop's location in the source channel and its first planned window index.
/// Feature and decoder coordinates remain local to this crop, even off the source hop grid.
#[derive(Clone, Copy, Default)]
pub(crate) struct SpanOrigin {
    pub(crate) channel: Option<OriginalChannel>,
    pub(crate) sample: usize,
    pub(crate) window_index: usize,
}

pub(crate) type WindowObservations<'a> = dyn FnMut(Range<usize>) -> Result<f32, String> + 'a;

struct WindowScore {
    first: usize,
    end: usize,
    maximum: f32,
}

/// A contiguous source envelope used for recognition, distinct from detector spans.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RecognitionGroup {
    start: usize,
    end: usize,
}

fn batch_window_frames(samples: usize, fft: usize, hop: usize) -> usize {
    if samples > fft {
        1 + (samples - fft) / hop
    } else {
        0
    }
}

fn recognition_groups(
    segments: &[SpeechSegment],
    window_samples: usize,
    control: &ExecutionControl,
) -> Result<Vec<RecognitionGroup>, String> {
    let mut groups: Vec<RecognitionGroup> = Vec::new();
    for segment in segments {
        checkpoint(control)?;
        if let Some(group) = groups.last_mut() {
            let length = segment
                .end_sample()
                .checked_sub(group.start)
                .ok_or_else(|| "VAD recognition group bounds are inverted".to_owned())?;
            if length <= window_samples {
                group.end = segment.end_sample();
                continue;
            }
        }
        groups.push(RecognitionGroup {
            start: segment.start_sample(),
            end: segment.end_sample(),
        });
    }
    Ok(groups)
}

/// Derives the encoder's frame-subsampling factor from a frontend's sample rate and hop length
/// and a decoder's output frame rate, instead of assuming a fixed value. `sample_rate /
/// hop_length` is the frontend's own feature-frame rate; dividing it by the encoder's output
/// frame rate must yield a whole number of frontend frames per encoder output frame. The batch
/// window loop and the CLI evidence-header writer both call this so the two stay consistent.
pub fn subsampling_factor(
    sample_rate: usize,
    hop_length: usize,
    frame_rate: FrameRate,
) -> Result<usize, String> {
    if hop_length == 0 {
        return Err("batch frontend hop length must be positive".into());
    }
    let feature_rate = usize_to_f32(sample_rate) / usize_to_f32(hop_length);
    let ratio = feature_rate / frame_rate.get();
    if !ratio.is_finite() || ratio < 1.0 {
        return Err(format!(
            "batch subsampling factor {ratio} must be finite and at least one"
        ));
    }
    let rounded = ratio.round();
    if (ratio - rounded).abs() > 1e-3 {
        return Err(format!(
            "batch subsampling factor {ratio} is not a whole number of encoder output frames"
        ));
    }
    trunc_f32_to_usize(rounded).map_err(|error| format!("batch subsampling factor: {error}"))
}

/// A mutable single-channel batch transcriber with one supplied recognition decoder.
pub struct BatchTranscriber<D: WindowDecoder> {
    config: BatchConfig,
    frontend: Arc<FrontendProcessor>,
    decoder: D,
    control: ExecutionControl,
    observations: ObservationMode,
    frame_rate: FrameRate,
    sample_rate: usize,
    timings: StageTimings,
    score_observations: Option<Vec<f32>>,
}

/// Typed capabilities required to create one batch transcriber.
///
/// Every field is either an immutable capability or a constructor-validated value, so the grouped
/// input prevents positional ambiguity without exposing unchecked scalar configuration.
pub struct BatchSetup<D: WindowDecoder> {
    pub frontend: Arc<FrontendProcessor>,
    pub decoder: D,
    pub config: BatchConfig,
    pub control: ExecutionControl,
    pub observations: ObservationMode,
}

impl<D: WindowDecoder> BatchTranscriber<D> {
    pub fn new(setup: BatchSetup<D>) -> Result<Self, String> {
        if setup.config.sample_rate() != setup.frontend.sample_rate() {
            return Err(format!(
                "batch configuration sample rate {} Hz does not match frontend sample rate {} Hz",
                setup.config.sample_rate().hertz(),
                setup.frontend.sample_rate().hertz()
            ));
        }
        Ok(Self {
            config: setup.config,
            sample_rate: setup.frontend.sample_rate().as_usize()?,
            frame_rate: setup.decoder.frame_rate(),
            frontend: setup.frontend,
            decoder: setup.decoder,
            control: setup.control,
            observations: setup.observations,
            timings: StageTimings::default(),
            score_observations: None,
        })
    }

    pub const fn frame_rate(&self) -> FrameRate {
        self.frame_rate
    }

    pub const fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    pub const fn timings(&self) -> StageTimings {
        self.timings
    }

    pub(crate) const fn full_window_samples(&self) -> usize {
        self.config.full_window_samples()
    }

    pub(crate) fn record_vad_time(&mut self, seconds: f64) {
        self.timings.add_vad(seconds);
    }

    pub fn into_decoder(self) -> D {
        self.decoder
    }

    /// Warm up the full-window shape, the only shape used for files longer than a window.
    pub fn warmup(&mut self) -> Result<(), String> {
        self.warmup_lengths(&[self.config.full_window_samples()])
    }

    pub fn warmup_shapes(&mut self, shapes_sec: &[f32]) -> Result<(), String> {
        let mut lengths = Vec::with_capacity(shapes_sec.len());
        for &seconds in shapes_sec {
            if !seconds.is_finite() || seconds <= 0.0 {
                return Err("batch warmup shape must be finite and positive".into());
            }
            let length = trunc_f32_to_usize(seconds * usize_to_f32(self.sample_rate))
                .map_err(|error| format!("warmup shape {seconds}: {error}"))?;
            lengths.push(length);
        }
        self.warmup_lengths(&lengths)
    }

    fn warmup_lengths(&mut self, lengths: &[usize]) -> Result<(), String> {
        for &length in lengths {
            checkpoint(&self.control)?;
            let mel = self.frontend.log_mel(&vec![0.0_f32; length])?;
            checkpoint(&self.control)?;
            self.decoder
                .decode_in_context(mel.view(), ScoreDetail::None, &self.control)?;
            checkpoint(&self.control)?;
        }
        // Warmup costs are deliberately excluded from application timings.
        self.timings = StageTimings::default();
        Ok(())
    }

    fn decode_frames(
        &mut self,
        features: &FeatureMatrix,
        geometry: WindowGeometry,
        score: Option<WindowScore>,
    ) -> Result<Vec<TranscriptWord>, String> {
        let feature_frames = features.frames();
        checkpoint(&self.control)?;
        let started = std::time::Instant::now();
        let detail = if score.is_some() {
            gigaam_recognition::ScoreDetail::TokenLogProbabilities
        } else {
            gigaam_recognition::ScoreDetail::None
        };
        let output = if self.observations.evidence_enabled() {
            gigaam_recognition::strategy::OutputRequest {
                detail,
                labels: gigaam_recognition::strategy::LabelRequest::Any,
                silence: Some(self.decoder.silence_capability()),
            }
        } else {
            gigaam_recognition::strategy::OutputRequest {
                detail,
                ..gigaam_recognition::strategy::OutputRequest::plain()
            }
        };
        let decoded = self
            .decoder
            .decode_with_output(features.view(), output, &self.control)?;
        checkpoint(&self.control)?;
        let total_seconds = started.elapsed().as_secs_f64();
        let encoder_seconds = decoded.encoder_seconds();
        let decode_seconds = total_seconds - encoder_seconds;
        if !total_seconds.is_finite()
            || !encoder_seconds.is_finite()
            || !decode_seconds.is_finite()
            || decode_seconds < 0.0
        {
            return Err("recognition decoder reported an invalid stage duration".into());
        }
        if let (Some(labels), Some(tokens), Some(word_spans), Some(subsampling_factor)) = (
            decoded.frame_labels(),
            decoded.tokens(),
            decoded.word_spans(),
            geometry.subsampling_factor,
        ) {
            let source_offset =
                usize_to_f32(geometry.frontend_origin_sample) / usize_to_f32(self.sample_rate);
            let evidence = WindowEvidence::new(WindowEvidenceInput {
                channel: geometry.channel,
                index: geometry.index,
                kind: geometry.kind,
                start_sec: source_offset + geometry.start_sec,
                end_sec: source_offset + geometry.end_sec,
                first_sample: geometry
                    .frontend_origin_sample
                    .checked_add(geometry.first_sample)
                    .ok_or_else(|| "batch evidence source sample overflows".to_owned())?,
                frontend_origin_sample: geometry.frontend_origin_sample,
                first_feature_frame: geometry.first_frame,
                feature_frames,
                residue: geometry.first_frame % subsampling_factor,
                origin: geometry.first_frame / subsampling_factor,
                output_frames: decoded.output_frames(),
                keep_until_sec: source_offset + geometry.keep_until_sec,
                labels: labels.clone(),
                mask: decoded.silence().to_vec(),
                tokens: tokens.to_vec(),
                word_spans: word_spans.to_vec(),
            })?;
            self.observations.emit_evidence(evidence);
        }
        let provenance = if let Some(score) = score {
            let tokens = decoded
                .tokens()
                .ok_or_else(|| "decoder omitted token occurrences".to_owned())?
                .to_vec();
            if tokens.iter().any(|token| token.log_probability().is_none()) {
                return Err("decoder omitted token scores".into());
            }
            let spans = decoded
                .word_spans()
                .ok_or_else(|| "decoder omitted word spans".to_owned())?
                .to_vec();
            if spans.len() != decoded.words().len() {
                return Err("word provenance count mismatch".into());
            }
            Some((
                Arc::new(WindowProvenance {
                    origin: score.first,
                    end: score.end,
                    sample_rate: self.sample_rate,
                    no_speech_probability: 1.0 - f64::from(score.maximum),
                    tokens,
                }),
                spans,
            ))
        } else {
            None
        };
        let words = decoded
            .into_words()
            .into_iter()
            .enumerate()
            .map(|(index, word)| {
                let mut word = TranscriptWord::from_recognition(word)?;
                if let Some((window, spans)) = &provenance {
                    let (first, last) = spans[index];
                    word.provenance = Some(WordProvenance {
                        window: Arc::clone(window),
                        first,
                        last,
                    });
                }
                Ok(word)
            })
            .collect::<Result<Vec<_>, String>>()?
            .into_iter()
            .map(|word| word.shifted(geometry.offset))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .filter(|word| word.start() < geometry.keep_until_sec)
            .collect();
        self.timings.add_encoder(encoder_seconds);
        self.timings.add_decode(decode_seconds);
        self.observations.emit(WindowTiming::new(
            usize_to_f32(geometry.frontend_origin_sample) / usize_to_f32(self.sample_rate)
                + geometry.offset,
            feature_frames,
            encoder_seconds,
        )?);
        Ok(words)
    }

    /// Transcribes one complete, validated Audio-owned channel.
    pub fn transcribe_channel(&mut self, input: &ChannelAudio) -> Result<Transcript, String> {
        self.transcribe_channel_in_context(input, None)
    }

    pub(crate) fn transcribe_channel_in_context(
        &mut self,
        input: &ChannelAudio,
        channel: Option<OriginalChannel>,
    ) -> Result<Transcript, String> {
        self.transcribe_span(
            input.samples(),
            SpanOrigin {
                channel,
                ..SpanOrigin::default()
            },
        )
    }

    /// Segments one complete channel at 16 kHz before recognition, borrowing an independently
    /// reset detector for this call. The caller retains detector ownership; no worker or native
    /// session is created here. Audio must already be at the configured model/frontend rate.
    ///
    /// Nearby accepted spans share contiguous original recognition context within the configured
    /// window bound. Groups keep source-channel time and use the caller's padding policy.
    /// All-silence input performs no frontend or decoder work. With `PadPolicy::Exact`, groups
    /// no longer than the frontend FFT length retain the existing no-decode behavior.
    pub fn transcribe_channel_with_vad<V: SpeechProbabilityDetector>(
        &mut self,
        input: &ChannelAudio,
        detector: &mut V,
        policy: VadPolicyConfig,
    ) -> Result<Transcript, String> {
        self.transcribe_channel_with_vad_in_context(input, detector, policy, None)
    }

    pub(crate) fn transcribe_channel_with_vad_in_context<V: SpeechProbabilityDetector>(
        &mut self,
        input: &ChannelAudio,
        detector: &mut V,
        policy: VadPolicyConfig,
        channel: Option<OriginalChannel>,
    ) -> Result<Transcript, String> {
        checkpoint(&self.control)?;
        self.validate_vad_sample_rate()?;
        let started = std::time::Instant::now();
        let cached = self.score_observations.is_some();
        let probabilities = match &self.score_observations {
            Some(probabilities) => probabilities.clone(),
            None => detector.probabilities(input.view())?,
        };
        checkpoint(&self.control)?;
        let segments = segments_from_probabilities(&probabilities, input.len(), policy)?;
        drop(probabilities);
        checkpoint(&self.control)?;
        if !cached {
            self.timings.add_vad(started.elapsed().as_secs_f64());
        }

        let groups =
            recognition_groups(&segments, self.config.full_window_samples(), &self.control)?;
        let mut words = Vec::new();
        let mut planned_windows = 0_usize;
        for group in groups {
            checkpoint(&self.control)?;
            let samples = &input.samples()[group.start..group.end];
            let transcript = self.transcribe_span(
                samples,
                SpanOrigin {
                    channel,
                    sample: group.start,
                    window_index: planned_windows,
                },
            )?;
            checkpoint(&self.control)?;
            planned_windows = planned_windows
                .checked_add(transcript.windows())
                .ok_or_else(|| "VAD batch planned window count overflows".to_owned())?;
            // Separate groups have no recognition overlap to stitch. Repeated words across
            // groups must not be mistaken for duplicate context.
            words.extend(transcript.into_words());
        }
        checkpoint(&self.control)?;
        Ok(Transcript::new(words, planned_windows))
    }

    pub(crate) fn transcribe_scored_in_context<V: SpeechProbabilityDetector>(
        &mut self,
        input: &ChannelAudio,
        detector: &mut V,
        policy: Option<VadPolicyConfig>,
        channel: Option<OriginalChannel>,
    ) -> Result<Transcript, String> {
        checkpoint(&self.control)?;
        self.validate_vad_sample_rate()?;
        let started = std::time::Instant::now();
        let probabilities = detector.probabilities(input.view())?;
        checkpoint(&self.control)?;
        // Validate cardinality and probability domain through the same VAD contract.
        if probabilities.len() != input.len().div_ceil(512)
            || probabilities
                .iter()
                .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        {
            return Err("invalid diagnostic VAD observations".into());
        }
        self.timings.add_vad(started.elapsed().as_secs_f64());
        self.score_observations = Some(probabilities);
        let result = match policy {
            Some(policy) => {
                self.transcribe_channel_with_vad_in_context(input, detector, policy, channel)
            }
            None => self.transcribe_channel_in_context(input, channel),
        };
        self.score_observations = None;
        result
    }

    pub(crate) fn validate_vad_sample_rate(&self) -> Result<(), String> {
        if self.sample_rate != VAD_SR {
            return Err(format!(
                "batch VAD requires {VAD_SR} Hz model/frontend audio, got {} Hz",
                self.sample_rate
            ));
        }
        Ok(())
    }

    fn transcribe_span(
        &mut self,
        input_samples: &[f32],
        origin: SpanOrigin,
    ) -> Result<Transcript, String> {
        let mut words = Vec::new();
        let windows = self.transcribe_span_to(
            input_samples.len(),
            origin,
            None,
            |range| Ok(Cow::Borrowed(&input_samples[range])),
            |word| {
                words.push(word);
                Ok(())
            },
        )?;
        Ok(Transcript::new(words, windows))
    }

    pub(crate) fn transcribe_span_to<'a>(
        &mut self,
        input_length: usize,
        origin: SpanOrigin,
        mut read_observations: Option<&mut WindowObservations<'_>>,
        mut read_samples: impl FnMut(Range<usize>) -> Result<Cow<'a, [f32]>, String>,
        mut emit_word: impl FnMut(TranscriptWord) -> Result<(), String>,
    ) -> Result<usize, String> {
        checkpoint(&self.control)?;
        let sample_rate_f32 = usize_to_f32(self.sample_rate);
        let full_length = self.config.full_window_samples();
        let real_seconds = usize_to_f32(input_length) / sample_rate_f32;
        let padded =
            if self.config.padding() == PadPolicy::PadToWindow && input_length < full_length {
                let mut value = read_samples(0..input_length)?.into_owned();
                if value.len() != input_length {
                    return Err("batch source returned an incomplete sample range".into());
                }
                let seed = usize_to_u64_checked(input_length)
                    .map_err(|error| format!("batch padding seed: {error}"))?;
                value.extend(pad_noise(full_length - input_length, seed));
                Some(value)
            } else {
                None
            };
        // Keep a small punctuation tail but never include a word beginning in synthetic padding.
        let keep_until = real_seconds + 0.5;
        let sample_count = padded.as_ref().map_or(input_length, Vec::len);
        let feature_count = self.frontend.frame_count(sample_count)?;
        let hop = self.frontend.hop_length();
        let fft_length = self.frontend.fft_length();
        // A short span may need explicit padding to produce any features. Otherwise the
        // padded shape has the same leading features as a window over just the real span.
        let real_feature_count = (padded.is_some() && input_length > fft_length)
            .then(|| batch_window_frames(input_length, fft_length, hop));
        let length = usize_to_u64_checked(sample_count)
            .map_err(|error| format!("batch span length: {error}"))?;
        let width = usize_to_u64_checked(full_length)
            .map_err(|error| format!("batch window length: {error}"))?;
        let stride = SampleStride::new(
            self.config.window_sec() - self.config.overlap_sec(),
            self.config.sample_rate().hertz(),
            width,
        );
        let windows = SampleWindows::new(length, width, stride)?;
        let window_count = usize::try_from(windows.planned_count())
            .map_err(|_| "batch window count exceeds usize".to_owned())?;
        let subsampling_factor = if self.observations.evidence_enabled() {
            Some(subsampling_factor(
                self.sample_rate,
                self.frontend.hop_length(),
                self.frame_rate,
            )?)
        } else {
            None
        };
        let mut previous: Option<WindowWords> = None;
        let source_start = usize_to_f32(origin.sample) / sample_rate_f32;
        let mut emit_final = |word: TranscriptWord| {
            if word.start() < real_seconds {
                emit_word(word.capped_end(real_seconds)?.shifted(source_start)?)?;
            }
            Ok::<_, String>(())
        };
        for (window_index, window) in windows.enumerate() {
            checkpoint(&self.control)?;
            let first_sample = usize::try_from(window.start)
                .map_err(|_| "batch window start exceeds usize".to_owned())?;
            let last_sample = usize::try_from(window.end)
                .map_err(|_| "batch window end exceeds usize".to_owned())?;
            let start = usize_to_f32(first_sample) / sample_rate_f32;
            let end = usize_to_f32(last_sample) / sample_rate_f32;
            let first_frame = first_sample.div_ceil(hop);
            let span = last_sample
                .checked_sub(first_sample)
                .ok_or_else(|| "batch window sample range is inverted".to_owned())?;
            let frame_count = batch_window_frames(span, fft_length, hop);
            let last_frame = first_frame
                .checked_add(frame_count)
                .ok_or_else(|| "batch feature frame range overflows".to_owned())?
                .min(feature_count);
            if last_frame <= first_frame {
                continue;
            }
            let offset = usize_to_f32(first_frame) * usize_to_f32(hop) / sample_rate_f32;
            let kind = if window.tail {
                WindowKind::Tail
            } else {
                WindowKind::Body
            };
            let frontend_started = std::time::Instant::now();
            let features =
                self.frontend
                    .log_mel_range(
                        sample_count,
                        first_frame..last_frame,
                        |range| match &padded {
                            Some(samples) => Ok(Cow::Borrowed(&samples[range])),
                            None => read_samples(range),
                        },
                    )?;
            let features = match real_feature_count {
                Some(count) => features
                    .with_valid_frame_prefix(count.min(last_frame).saturating_sub(first_frame))?,
                None => features,
            };
            self.timings
                .add_frontend(frontend_started.elapsed().as_secs_f64());
            let real_end_sample = origin
                .sample
                .checked_add(last_sample.min(input_length))
                .ok_or_else(|| "window real end overflows".to_owned())?;
            let score = if read_observations.is_some() || self.score_observations.is_some() {
                let first = origin
                    .sample
                    .checked_add(first_sample)
                    .ok_or_else(|| "window origin overflows".to_owned())?;
                if first >= real_end_sample {
                    return Err("scored window has no real source coverage".into());
                }
                let observations = first / 512..real_end_sample.div_ceil(512);
                let maximum = match &mut read_observations {
                    Some(read) => read(observations)?,
                    None => self
                        .score_observations
                        .as_ref()
                        .and_then(|probabilities| probabilities.get(observations))
                        .ok_or_else(|| "missing window VAD observations".to_owned())?
                        .iter()
                        .copied()
                        .fold(0.0_f32, f32::max),
                };
                Some(WindowScore {
                    first,
                    end: real_end_sample,
                    maximum,
                })
            } else {
                None
            };
            let words = self.decode_frames(
                &features,
                WindowGeometry {
                    channel: origin.channel,
                    index: origin
                        .window_index
                        .checked_add(window_index)
                        .ok_or_else(|| "batch window index overflows".to_owned())?,
                    kind,
                    start_sec: start,
                    end_sec: end,
                    first_sample,
                    first_frame,
                    offset,
                    keep_until_sec: end.min(keep_until),
                    subsampling_factor,
                    frontend_origin_sample: origin.sample,
                },
                score,
            )?;
            let current = WindowWords::new(Window::new(start, end)?, words);
            previous = if let Some(previous) = previous {
                let cut = seam(previous.words(), previous.end(), &current, 0.25)?;
                for word in previous.into_words().into_iter().take(cut.previous_count()) {
                    emit_final(word)?;
                }
                let window = current.window();
                let mut words = current.into_words();
                words.drain(..cut.current_skip());
                Some(WindowWords::new(window, words))
            } else {
                Some(current)
            };
        }
        checkpoint(&self.control)?;
        if let Some(previous) = previous {
            for word in previous.into_words() {
                emit_final(word)?;
            }
        }
        checkpoint(&self.control)?;
        Ok(window_count)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BatchSetup, BatchTranscriber, RecognitionGroup, recognition_groups, subsampling_factor,
    };
    use crate::contracts::VadProbability;
    use crate::contracts::{BatchConfig, PadPolicy};
    use crate::observations::{
        ObservationMode, WindowEvidence, WindowEvidenceObserver, WindowKind, WindowTiming,
        WindowTimingObserver,
    };
    use crate::test_support;
    use crate::vad_policy::{
        VadDurations, VadPadding, VadPolicyConfig, VadThresholds, segments_from_probabilities,
    };
    use gigaam_audio::{ChannelAudio, ChannelAudioView, FeatureMatrix, SampleRate};
    use gigaam_recognition::{
        Decoded, ExecutionControl, ExecutionState, FrameRate, SpeechProbabilityDetector, Token,
        WindowDecoder, Word,
    };
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RecordingObserver {
        observations: Mutex<Vec<WindowTiming>>,
    }

    impl RecordingObserver {
        fn observations(&self) -> Vec<WindowTiming> {
            self.observations
                .lock()
                .expect("test observer lock must not be poisoned")
                .clone()
        }
    }

    impl WindowTimingObserver for RecordingObserver {
        fn observe(&self, observation: WindowTiming) {
            self.observations
                .lock()
                .expect("test observer lock must not be poisoned")
                .push(observation);
        }
    }

    struct DeterministicDecoder {
        calls: Arc<AtomicUsize>,
        cancel_after_decode: Option<ExecutionControl>,
    }

    struct FrameRateProbe {
        frame_rate_calls: Arc<AtomicUsize>,
    }

    impl WindowDecoder for FrameRateProbe {
        fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
            gigaam_recognition::SilenceCapability::LegacyBlank
        }
        fn frame_rate(&self) -> FrameRate {
            self.frame_rate_calls.fetch_add(1, Ordering::SeqCst);
            FrameRate::new(8.0).expect("test decoder frame rate is positive")
        }

        fn decode(
            &mut self,
            _features: gigaam_audio::FeatureMatrixView<'_>,
        ) -> Result<Decoded, String> {
            Err("the mismatch test must refuse before decoder execution".into())
        }
    }

    impl DeterministicDecoder {
        fn ordinary(calls: Arc<AtomicUsize>) -> Self {
            Self {
                calls,
                cancel_after_decode: None,
            }
        }

        fn cancelling(calls: Arc<AtomicUsize>, control: ExecutionControl) -> Self {
            Self {
                calls,
                cancel_after_decode: Some(control),
            }
        }
    }

    impl WindowDecoder for DeterministicDecoder {
        fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
            gigaam_recognition::SilenceCapability::LegacyBlank
        }
        fn frame_rate(&self) -> FrameRate {
            FrameRate::new(8.0).expect("test decoder frame rate is positive")
        }

        fn decode(
            &mut self,
            features: gigaam_audio::FeatureMatrixView<'_>,
        ) -> Result<Decoded, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(control) = &self.cancel_after_decode {
                control.request_cancellation();
            }
            let word = Word::new("word".into(), 0.0, 0.1)
                .expect("test decoder word timestamps are coherent");
            Decoded::new(
                vec![word],
                vec![false; features.frames()],
                features.frames(),
                0.0,
            )
        }
    }

    /// A decoder that always exposes CTC-style labels and tokens, so evidence-observer tests do
    /// not depend on a real encoder.
    struct EvidenceDecoder {
        calls: Arc<AtomicUsize>,
    }

    impl WindowDecoder for EvidenceDecoder {
        fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
            gigaam_recognition::SilenceCapability::LegacyBlank
        }
        fn frame_rate(&self) -> FrameRate {
            FrameRate::new(8.0).expect("test decoder frame rate is positive")
        }

        fn decode(
            &mut self,
            features: gigaam_audio::FeatureMatrixView<'_>,
        ) -> Result<Decoded, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let frames = features.frames();
            let word = Word::new("word".into(), 0.0, 0.1)
                .expect("test decoder word timestamps are coherent");
            Decoded::new_with_labels(
                vec![word],
                vec![false; frames],
                frames,
                0.0,
                vec![1; frames],
                vec![Token::new(1, 0)],
                vec![(0, 0)],
            )
        }
    }

    struct BeamEvidenceDecoder;
    impl WindowDecoder for BeamEvidenceDecoder {
        fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
            gigaam_recognition::SilenceCapability::RepresentativeAlignment
        }
        fn frame_rate(&self) -> FrameRate {
            FrameRate::new(8.0).expect("positive rate")
        }
        fn decode(
            &mut self,
            features: gigaam_audio::FeatureMatrixView<'_>,
        ) -> Result<Decoded, String> {
            let frames = features.frames();
            Decoded::new_with_frame_labels(gigaam_recognition::DecodedFrameLabelsInput {
                words: vec![Word::new("word".into(), 0.0, 0.1)?],
                silence: vec![false; frames],
                output_frames: frames,
                encoder_seconds: 0.0,
                frame_labels: gigaam_recognition::FrameLabels::new(
                    gigaam_recognition::FrameLabelKind::CtcRepresentativePath,
                    vec![1; frames],
                ),
                tokens: vec![Token::new(1, 0)],
                word_spans: vec![(0, 0)],
            })
        }
    }

    struct EvidenceRecordingObserver {
        observations: Mutex<Vec<WindowEvidence>>,
    }

    impl EvidenceRecordingObserver {
        fn observations(&self) -> Vec<WindowEvidence> {
            self.observations
                .lock()
                .expect("test observer lock must not be poisoned")
                .clone()
        }
    }

    impl WindowEvidenceObserver for EvidenceRecordingObserver {
        fn observe(&self, observation: WindowEvidence) {
            self.observations
                .lock()
                .expect("test observer lock must not be poisoned")
                .push(observation);
        }
    }

    fn config() -> BatchConfig {
        BatchConfig::new(
            SampleRate::new(16).expect("test sample rate is positive"),
            1.0,
            0.25,
            PadPolicy::Exact,
        )
        .expect("test batch configuration must be valid")
    }

    fn input() -> ChannelAudio {
        ChannelAudio::new(vec![0.25; 48]).expect("test samples must be finite")
    }

    struct FixedVad {
        probabilities: Vec<f32>,
        calls: Arc<AtomicUsize>,
        cancel: Option<ExecutionControl>,
    }

    impl SpeechProbabilityDetector for FixedVad {
        fn probabilities(&mut self, _audio: ChannelAudioView<'_>) -> Result<Vec<f32>, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(control) = &self.cancel {
                control.request_cancellation();
            }
            Ok(self.probabilities.clone())
        }
    }

    fn vad(probabilities: Vec<f32>) -> FixedVad {
        FixedVad {
            probabilities,
            calls: Arc::new(AtomicUsize::new(0)),
            cancel: None,
        }
    }

    fn vad_policy(padding_milliseconds: f32) -> VadPolicyConfig {
        VadPolicyConfig::new(
            VadThresholds::new(
                VadProbability::DEFAULT,
                VadProbability::new(0.35)
                    .expect("the test silence threshold is in the unit interval"),
            )
            .expect("test thresholds are ordered"),
            VadDurations::new(0.0, 0.0).expect("zero minimum durations are valid"),
            VadPadding::new(padding_milliseconds).expect("test VAD padding is representable"),
        )
    }

    fn vad_config(padding: PadPolicy, window: f32) -> BatchConfig {
        BatchConfig::new(
            SampleRate::new(16_000).expect("test VAD rate is valid"),
            window,
            window / 4.0,
            padding,
        )
        .expect("test VAD batch geometry is valid")
    }

    fn vad_batch<D: WindowDecoder>(
        decoder: D,
        config: BatchConfig,
        observations: ObservationMode,
        control: ExecutionControl,
    ) -> BatchTranscriber<D> {
        BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend_at_sample_rate(16_000),
            decoder,
            config,
            control,
            observations,
        })
        .expect("test batch uses one consistent 16 kHz rate")
    }

    fn pcm(length: usize) -> ChannelAudio {
        ChannelAudio::new(vec![0.25; length]).expect("test PCM is finite")
    }

    #[test]
    fn eof_tail_selects_crop_local_frame_from_exact_sample() {
        let evidence = Arc::new(EvidenceRecordingObserver {
            observations: Mutex::new(Vec::new()),
        });
        let mut batch = vad_batch(
            EvidenceDecoder {
                calls: Arc::new(AtomicUsize::new(0)),
            },
            BatchConfig::new(
                SampleRate::new(16_000).expect("positive rate"),
                30.0,
                6.0,
                PadPolicy::Exact,
            )
            .expect("valid batch geometry"),
            ObservationMode::disabled().with_evidence(evidence.clone()),
            ExecutionControl::without_deadline(),
        );
        let result = batch
            .transcribe_channel(&pcm(480_481))
            .expect("batch succeeds");
        assert_eq!(result.windows(), 2);
        let records = evidence.observations();
        assert_eq!(records[1].first_sample(), 481);
        assert_eq!(records[1].first_feature_frame(), 241);
        assert_eq!(records[1].kind(), WindowKind::Tail);
    }

    #[test]
    fn exact_empty_input_plans_one_window_without_decoding() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut batch = vad_batch(
            EvidenceDecoder {
                calls: calls.clone(),
            },
            vad_config(PadPolicy::Exact, 0.128),
            ObservationMode::disabled(),
            ExecutionControl::without_deadline(),
        );
        let result = batch
            .transcribe_channel(&pcm(0))
            .expect("uncentered empty input is accepted");
        assert_eq!(result.windows(), 1);
        assert!(result.words().is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn fractional_width_uses_fixed_sample_shape_in_decoder_evidence() {
        let evidence = Arc::new(EvidenceRecordingObserver {
            observations: Mutex::new(Vec::new()),
        });
        let mut batch = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend_at_sample_rate(64),
            decoder: EvidenceDecoder {
                calls: Arc::new(AtomicUsize::new(0)),
            },
            config: BatchConfig::new(
                SampleRate::new(64).expect("positive rate"),
                64.75 / 64.0,
                18.25 / 64.0,
                PadPolicy::Exact,
            )
            .expect("valid fractional configuration"),
            control: ExecutionControl::without_deadline(),
            observations: ObservationMode::disabled().with_evidence(evidence.clone()),
        })
        .expect("matching frontend and configuration");
        let result = batch.transcribe_channel(&pcm(140)).expect("batch succeeds");
        assert_eq!(result.windows(), 3);
        let records = evidence.observations();
        assert_eq!(
            records
                .iter()
                .map(|record| record.first_sample())
                .collect::<Vec<_>>(),
            vec![0, 46, 76]
        );
        assert_eq!(records[1].first_feature_frame(), 23);
        assert_eq!(records[1].end_sec(), 110.0 / 64.0);
        assert_eq!(records[1].kind(), WindowKind::Body);
        assert_eq!(records[2].kind(), WindowKind::Tail);
    }

    #[test]
    fn recognition_groups_respect_exact_bound_and_oversized_individual_spans() {
        let control = ExecutionControl::without_deadline();
        let equal = segments_from_probabilities(&[1.0, 0.0, 1.0], 1_536, vad_policy(0.0))
            .expect("detector spans cover the test input");
        assert_eq!(
            recognition_groups(&equal, 1_536, &control).expect("groups are ordered"),
            vec![RecognitionGroup {
                start: 0,
                end: 1_536
            }]
        );
        let over = segments_from_probabilities(&[1.0, 0.0, 1.0, 1.0], 1_537, vad_policy(0.0))
            .expect("terminal detector span includes one extra sample");
        assert_eq!(
            recognition_groups(&over, 1_536, &control).expect("groups are ordered"),
            vec![
                RecognitionGroup { start: 0, end: 512 },
                RecognitionGroup {
                    start: 1_024,
                    end: 1_537
                }
            ]
        );
        let oversized =
            segments_from_probabilities(&[1.0, 1.0, 1.0, 1.0, 0.0, 1.0], 3_072, vad_policy(0.0))
                .expect("oversized and short spans are valid");
        assert_eq!(
            recognition_groups(&oversized, 1_536, &control).expect("groups are ordered"),
            vec![
                RecognitionGroup {
                    start: 0,
                    end: 2_048
                },
                RecognitionGroup {
                    start: 2_560,
                    end: 3_072
                }
            ]
        );
        control.request_cancellation();
        assert!(recognition_groups(&equal, 1_536, &control).is_err());
    }

    struct FeatureRecorder(Arc<Mutex<Vec<FeatureMatrix>>>);

    impl WindowDecoder for FeatureRecorder {
        fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
            gigaam_recognition::SilenceCapability::LegacyBlank
        }
        fn frame_rate(&self) -> FrameRate {
            FrameRate::new(8.0).expect("test decoder frame rate is positive")
        }
        fn decode(
            &mut self,
            features: gigaam_audio::FeatureMatrixView<'_>,
        ) -> Result<Decoded, String> {
            self.0
                .lock()
                .expect("feature recording lock is not poisoned")
                .push(features.to_owned());
            Decoded::new(
                vec![Word::new("word".into(), 0.0, 0.01)?],
                vec![false; features.frames()],
                features.frames(),
                0.0,
            )
        }
    }

    #[test]
    fn padded_batch_keeps_shape_and_the_exact_features_for_ordinary_spans() -> Result<(), String> {
        let samples = [0.0, -0.25, 0.5, 0.75, -0.5, -0.125, 0.625];
        for centered in [false, true] {
            let frontend = test_support::frontend_with_centering(16, centered);
            let record = |samples: &[f32], padding| -> Result<Option<FeatureMatrix>, String> {
                let captured = Arc::new(Mutex::new(Vec::new()));
                let mut batch = BatchTranscriber::new(BatchSetup {
                    decoder: FeatureRecorder(captured.clone()),
                    frontend: frontend.clone(),
                    config: BatchConfig::new(frontend.sample_rate(), 1.0, 0.0, padding)?,
                    control: ExecutionControl::without_deadline(),
                    observations: ObservationMode::disabled(),
                })?;
                batch.transcribe_channel(&ChannelAudio::new(samples.to_vec())?)?;
                let mut records = captured.lock().map_err(|e| e.to_string())?;
                assert!(records.len() <= 1);
                Ok(records.pop())
            };
            for length in 3..=samples.len() {
                let padded = record(&samples[..length], PadPolicy::PadToWindow)?
                    .ok_or("explicit padding must supply one configured window")?;
                assert_eq!(padded.frames(), 7);
                let exact = record(&samples[..length], PadPolicy::Exact)?;
                if length <= 4 {
                    assert!(exact.is_none());
                    assert_eq!(padded.view().valid_frames(), padded.frames());
                } else {
                    let exact = exact.ok_or("ordinary span must retain its own frontend")?;
                    assert_eq!(padded.view().valid_frames(), exact.frames());
                    assert_eq!(padded.frame_range(0, exact.frames())?, exact);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn padded_vad_span_uses_its_own_features_at_a_nonzero_source_offset() -> Result<(), String> {
        let mut samples = vec![0.0; 2_048];
        samples[512..1_536].fill(0.25);
        let input = ChannelAudio::new(samples)?;
        let captured = Arc::new(Mutex::new(Vec::new()));
        let mut batch = vad_batch(
            FeatureRecorder(captured.clone()),
            vad_config(PadPolicy::PadToWindow, 0.128),
            ObservationMode::disabled(),
            ExecutionControl::without_deadline(),
        );
        let output = batch.transcribe_channel_with_vad(
            &input,
            &mut vad(vec![0.0, 1.0, 1.0, 0.0]),
            vad_policy(0.0),
        )?;
        assert_eq!(output.windows(), 1);
        assert_eq!(
            output
                .words()
                .first()
                .ok_or("missing control word")?
                .start(),
            0.032
        );
        let records = captured.lock().map_err(|e| e.to_string())?;
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].frames(), 1_023);
        assert_eq!(records[0].view().valid_frames(), 511);
        Ok(())
    }

    #[test]
    fn grouped_spans_feed_original_gap_and_caller_padding_to_the_frontend() {
        for padding in [PadPolicy::Exact, PadPolicy::PadToWindow] {
            let mut samples = vec![0.25; 1_536];
            samples[512..1_024].fill(-0.75);
            let input = ChannelAudio::new(samples).expect("test samples are finite");
            let reference_features = Arc::new(Mutex::new(Vec::new()));
            let grouped_features = Arc::new(Mutex::new(Vec::new()));
            let make = |features| {
                vad_batch(
                    FeatureRecorder(features),
                    vad_config(padding, 0.128),
                    ObservationMode::disabled(),
                    ExecutionControl::without_deadline(),
                )
            };
            let reference = make(reference_features.clone())
                .transcribe_channel(&input)
                .expect("whole envelope transcribes");
            let grouped = make(grouped_features.clone())
                .transcribe_channel_with_vad(&input, &mut vad(vec![1.0, 0.0, 1.0]), vad_policy(0.0))
                .expect("spans group inside the window");
            assert_eq!(grouped, reference);
            assert_eq!(
                *grouped_features.lock().expect("group features lock"),
                *reference_features.lock().expect("reference features lock")
            );
        }
    }

    #[test]
    fn all_speech_vad_preserves_complete_channel_words_and_observations() {
        let make = || {
            let evidence = Arc::new(EvidenceRecordingObserver {
                observations: Mutex::new(Vec::new()),
            });
            let timing = Arc::new(RecordingObserver {
                observations: Mutex::new(Vec::new()),
            });
            let transcriber = vad_batch(
                EvidenceDecoder {
                    calls: Arc::new(AtomicUsize::new(0)),
                },
                vad_config(PadPolicy::Exact, 0.128),
                ObservationMode::enabled(timing.clone()).with_evidence(evidence.clone()),
                ExecutionControl::without_deadline(),
            );
            (transcriber, evidence, timing)
        };
        let (mut plain, plain_evidence, plain_timing) = make();
        let (mut segmented, segmented_evidence, segmented_timing) = make();
        let input = pcm(6_144);
        let reference = plain
            .transcribe_channel(&input)
            .expect("plain batch succeeds");
        let result = segmented
            .transcribe_channel_with_vad(&input, &mut vad(vec![1.0; 12]), vad_policy(0.0))
            .expect("a full speech span uses the same batch geometry");
        assert_eq!(result, reference);
        assert_eq!(
            segmented_evidence.observations(),
            plain_evidence.observations()
        );
        assert_eq!(segmented_timing.observations(), plain_timing.observations());
        assert!(
            plain_evidence
                .observations()
                .iter()
                .all(|record| record.frontend_origin_sample() == 0)
        );
        assert_eq!(plain.timings().vad_seconds(), 0.0);
        assert!(segmented.timings().vad_seconds().is_finite());
    }

    #[test]
    fn all_silence_vad_skips_frontend_decoder_and_observations() {
        let calls = Arc::new(AtomicUsize::new(0));
        let evidence = Arc::new(EvidenceRecordingObserver {
            observations: Mutex::new(Vec::new()),
        });
        let mut batch = vad_batch(
            EvidenceDecoder {
                calls: calls.clone(),
            },
            vad_config(PadPolicy::PadToWindow, 0.128),
            ObservationMode::disabled().with_evidence(evidence.clone()),
            ExecutionControl::without_deadline(),
        );
        let result = batch
            .transcribe_channel_with_vad(&pcm(1_537), &mut vad(vec![0.0; 4]), vad_policy(0.0))
            .expect("complete silent coverage is a successful empty result");
        assert!(result.words().is_empty());
        assert_eq!(result.windows(), 0);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(evidence.observations().is_empty());
        assert_eq!(batch.timings().frontend_seconds(), 0.0);
        assert_eq!(batch.timings().encoder_seconds(), 0.0);
        assert_eq!(batch.timings().decode_seconds(), 0.0);
    }

    #[test]
    fn disjoint_vad_spans_preserve_repeated_words_and_off_grid_source_coordinates() {
        let evidence = Arc::new(EvidenceRecordingObserver {
            observations: Mutex::new(Vec::new()),
        });
        let timing = Arc::new(RecordingObserver {
            observations: Mutex::new(Vec::new()),
        });
        let mut enabled = vad_batch(
            EvidenceDecoder {
                calls: Arc::new(AtomicUsize::new(0)),
            },
            vad_config(PadPolicy::Exact, 0.128),
            ObservationMode::enabled(timing.clone()).with_evidence(evidence.clone()),
            ExecutionControl::without_deadline(),
        );
        let mut disabled = vad_batch(
            EvidenceDecoder {
                calls: Arc::new(AtomicUsize::new(0)),
            },
            vad_config(PadPolicy::Exact, 0.128),
            ObservationMode::disabled(),
            ExecutionControl::without_deadline(),
        );
        let probabilities = vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        // One sample of padding places both crops off this fixture's two-sample hop grid.
        let policy = vad_policy(0.0625);
        let input = pcm(4_096);
        let result = enabled
            .transcribe_channel_with_vad(&input, &mut vad(probabilities.clone()), policy)
            .expect("two separated padded speech spans transcribe");
        let without_observers = disabled
            .transcribe_channel_with_vad(&input, &mut vad(probabilities), policy)
            .expect("observation-free segmentation transcribes");
        assert_eq!(result, without_observers);
        assert_eq!(result.text(), "word word");
        assert_eq!(result.windows(), 2);
        let records = evidence.observations();
        let timings = timing.observations();
        for (index, (origin, end)) in [(511_usize, 1_025_usize), (2_559, 3_073)]
            .into_iter()
            .enumerate()
        {
            let start_sec = gigaam_primitives::usize_to_f32(origin) / 16_000.0;
            let end_sec = gigaam_primitives::usize_to_f32(end) / 16_000.0;
            let word = &result.words()[index];
            let record = &records[index];
            assert_eq!(word.start(), start_sec);
            assert!((word.end() - end_sec).abs() < 1e-6);
            assert_eq!(record.index(), index);
            assert_eq!(record.kind(), WindowKind::Tail);
            assert_eq!(record.frontend_origin_sample(), origin);
            assert_eq!(record.first_sample(), origin);
            assert_eq!(record.first_feature_frame(), 0);
            assert_eq!(record.origin(), 0);
            assert_eq!(record.residue(), 0);
            assert_eq!(record.start_sec(), start_sec);
            assert!((record.end_sec() - end_sec).abs() < 1e-6);
            assert!((record.keep_until_sec() - end_sec).abs() < 1e-6);
            assert_eq!(timings[index].offset_sec(), start_sec);
            assert_eq!(record.tokens(), &[Token::new(1, 0)]);
        }
    }

    #[test]
    fn vad_long_spans_keep_window_tail_geometry_and_channel_unique_indices() {
        let evidence = Arc::new(EvidenceRecordingObserver {
            observations: Mutex::new(Vec::new()),
        });
        let mut batch = vad_batch(
            EvidenceDecoder {
                calls: Arc::new(AtomicUsize::new(0)),
            },
            vad_config(PadPolicy::Exact, 0.128),
            ObservationMode::disabled().with_evidence(evidence.clone()),
            ExecutionControl::without_deadline(),
        );
        let probabilities = [vec![1.0; 8], vec![0.0; 4], vec![1.0; 8], vec![0.0; 4]].concat();
        let result = batch
            .transcribe_channel_with_vad(&pcm(12_288), &mut vad(probabilities), vad_policy(0.0))
            .expect("long speech spans use existing overlapping windows");
        let records = evidence.observations();
        assert_eq!(result.windows(), 6);
        assert_eq!(records.len(), 6);
        for (index, record) in records.iter().enumerate() {
            assert_eq!(
                record.channel(),
                None,
                "direct single-channel calls have no enclosing physical selection"
            );
            assert_eq!(record.index(), index);
            assert_eq!(
                record.frontend_origin_sample(),
                if index < 3 { 0 } else { 6_144 }
            );
            assert_eq!(
                record.kind(),
                if index % 3 == 2 {
                    WindowKind::Tail
                } else {
                    WindowKind::Body
                }
            );
        }
        assert!(result.words().iter().any(|word| word.start() >= 0.384));
    }

    #[test]
    fn vad_short_spans_retain_exact_boundary_and_explicit_padding_semantics() {
        for length in [1_usize, 4, 5] {
            for padding in [PadPolicy::Exact, PadPolicy::PadToWindow] {
                let calls = Arc::new(AtomicUsize::new(0));
                let mut batch = vad_batch(
                    DeterministicDecoder::ordinary(calls.clone()),
                    vad_config(padding, 0.004),
                    ObservationMode::disabled(),
                    ExecutionControl::without_deadline(),
                );
                let result = batch
                    .transcribe_channel_with_vad(&pcm(length), &mut vad(vec![1.0]), vad_policy(0.0))
                    .expect("a short terminal span preserves the selected padding policy");
                assert_eq!(
                    result.windows(),
                    1,
                    "planned windows include no-feature exact windows"
                );
                let decoded = padding == PadPolicy::PadToWindow || length > 4;
                assert_eq!(calls.load(Ordering::SeqCst), usize::from(decoded));
                assert_eq!(result.words().len(), usize::from(decoded));
                for word in result.words() {
                    assert!(word.end() <= gigaam_primitives::usize_to_f32(length) / 16_000.0);
                }
            }
        }
    }

    #[test]
    fn vad_refuses_bad_coverage_or_domain_before_frontend_and_decoder() {
        for probabilities in [
            vec![],
            vec![0.0; 3],
            vec![0.0, f32::NAN],
            vec![f32::INFINITY, 0.0],
            vec![-0.1, 0.0],
            vec![0.0, 1.1],
        ] {
            let calls = Arc::new(AtomicUsize::new(0));
            let mut batch = vad_batch(
                DeterministicDecoder::ordinary(calls.clone()),
                vad_config(PadPolicy::Exact, 0.128),
                ObservationMode::disabled(),
                ExecutionControl::without_deadline(),
            );
            assert!(
                batch
                    .transcribe_channel_with_vad(
                        &pcm(513),
                        &mut vad(probabilities),
                        vad_policy(0.0)
                    )
                    .is_err()
            );
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert_eq!(batch.timings().frontend_seconds(), 0.0);
        }
    }

    #[test]
    fn enabled_vad_rate_refuses_before_detector_but_plain_batch_rate_remains_supported() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut batch = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend(),
            decoder: DeterministicDecoder::ordinary(calls.clone()),
            config: config(),
            control: ExecutionControl::without_deadline(),
            observations: ObservationMode::disabled(),
        })
        .expect("legacy fixture rate remains valid for batch");
        let mut detector = vad(vec![1.0]);
        let error = batch
            .transcribe_channel_with_vad(&input(), &mut detector, vad_policy(0.0))
            .expect_err("VAD must refuse a non-16 kHz model rate");
        assert!(error.contains("requires 16000 Hz"));
        assert_eq!(detector.calls.load(Ordering::SeqCst), 0);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(batch.transcribe_channel(&input()).is_ok());
        assert!(calls.load(Ordering::SeqCst) > 0);
    }

    #[test]
    fn vad_cancellation_prevents_detector_or_following_segments_at_each_execution_boundary() {
        for cancel_before in [true, false] {
            let control = ExecutionControl::without_deadline();
            if cancel_before {
                control.request_cancellation();
            }
            let calls = Arc::new(AtomicUsize::new(0));
            let mut batch = vad_batch(
                DeterministicDecoder::ordinary(calls.clone()),
                vad_config(PadPolicy::Exact, 0.128),
                ObservationMode::disabled(),
                control.clone(),
            );
            let mut detector = vad(vec![1.0; 4]);
            detector.cancel = Some(control);
            assert!(
                batch
                    .transcribe_channel_with_vad(&pcm(2_048), &mut detector, vad_policy(0.0))
                    .is_err()
            );
            assert_eq!(
                detector.calls.load(Ordering::SeqCst),
                usize::from(!cancel_before)
            );
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert_eq!(batch.timings().frontend_seconds(), 0.0);
        }
        for probabilities in [vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], vec![1.0; 8]] {
            let control = ExecutionControl::without_deadline();
            let calls = Arc::new(AtomicUsize::new(0));
            let mut batch = vad_batch(
                DeterministicDecoder::cancelling(calls.clone(), control.clone()),
                vad_config(PadPolicy::Exact, 0.128),
                ObservationMode::disabled(),
                control,
            );
            assert!(
                batch
                    .transcribe_channel_with_vad(
                        &pcm(4_096),
                        &mut vad(probabilities),
                        vad_policy(0.0)
                    )
                    .is_err()
            );
            assert_eq!(
                calls.load(Ordering::SeqCst),
                1,
                "cancellation suppresses the next group or window"
            );
        }
    }

    #[test]
    fn subsampling_factor_derives_whole_ratios_and_refuses_fractional_or_zero_input() {
        assert_eq!(
            subsampling_factor(
                16_000,
                160,
                FrameRate::new(25.0).expect("test frame rate is positive")
            ),
            Ok(4)
        );
        assert_eq!(
            subsampling_factor(
                16,
                2,
                FrameRate::new(8.0).expect("test frame rate is positive")
            ),
            Ok(1)
        );
        assert!(
            subsampling_factor(
                16_000,
                160,
                FrameRate::new(7.0).expect("test frame rate is positive")
            )
            .is_err(),
            "a non-whole-number ratio must refuse"
        );
        assert!(
            subsampling_factor(
                16_000,
                0,
                FrameRate::new(25.0).expect("test frame rate is positive")
            )
            .is_err(),
            "a zero hop length must refuse"
        );
    }

    #[test]
    fn bound_batch_rate_mismatch_refuses_before_decoder_capability_work() {
        let frame_rate_calls = Arc::new(AtomicUsize::new(0));
        let result = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend(),
            decoder: FrameRateProbe {
                frame_rate_calls: Arc::clone(&frame_rate_calls),
            },
            config: BatchConfig::new(
                SampleRate::new(8).expect("test sample rate is positive"),
                1.0,
                0.0,
                PadPolicy::Exact,
            )
            .expect("the bound mismatched test configuration is otherwise valid"),
            control: ExecutionControl::without_deadline(),
            observations: ObservationMode::disabled(),
        });
        let error = match result {
            Ok(_) => panic!("a mismatched bound batch rate must refuse"),
            Err(error) => error,
        };
        assert!(error.contains("batch configuration sample rate 8 Hz"));
        assert_eq!(frame_rate_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn observation_mode_preserves_batch_outputs_and_enabled_mode_emits_exact_window_records() {
        let enabled_calls = Arc::new(AtomicUsize::new(0));
        let observer = Arc::new(RecordingObserver {
            observations: Mutex::new(Vec::new()),
        });
        let mut enabled = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend(),
            decoder: DeterministicDecoder::ordinary(enabled_calls.clone()),
            config: config(),
            control: ExecutionControl::without_deadline(),
            observations: ObservationMode::enabled(observer.clone()),
        })
        .expect("test batch setup must be valid");
        let enabled_transcript = enabled
            .transcribe_channel(&input())
            .expect("ordinary decoder must transcribe every window");
        let observations = observer.observations();
        assert_eq!(observations.len(), enabled_calls.load(Ordering::SeqCst));
        assert_eq!(observations.len(), enabled_transcript.windows());
        let records: Vec<(f32, usize, f64)> = observations
            .iter()
            .map(|observation| {
                (
                    observation.offset_sec(),
                    observation.frames(),
                    observation.encoder_seconds(),
                )
            })
            .collect();
        assert_eq!(
            records,
            vec![(0.0, 7, 0.0), (0.75, 7, 0.0), (1.5, 7, 0.0), (2.0, 7, 0.0)],
            "enabled observation records must preserve successful window content and order"
        );

        let disabled_calls = Arc::new(AtomicUsize::new(0));
        let mut disabled = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend(),
            decoder: DeterministicDecoder::ordinary(disabled_calls.clone()),
            config: config(),
            control: ExecutionControl::without_deadline(),
            observations: ObservationMode::disabled(),
        })
        .expect("test batch setup must be valid");
        let disabled_transcript = disabled
            .transcribe_channel(&input())
            .expect("ordinary decoder must transcribe in disabled observation mode");
        assert_eq!(
            disabled_calls.load(Ordering::SeqCst),
            enabled_calls.load(Ordering::SeqCst)
        );
        assert_eq!(disabled_transcript, enabled_transcript);
    }

    #[test]
    fn batch_forwards_representative_alignment_without_argmax_reinterpretation() {
        let observer = Arc::new(EvidenceRecordingObserver {
            observations: Mutex::new(Vec::new()),
        });
        let mut batch = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend(),
            decoder: BeamEvidenceDecoder,
            config: config(),
            control: ExecutionControl::without_deadline(),
            observations: ObservationMode::disabled().with_evidence(observer.clone()),
        })
        .expect("valid setup");
        batch
            .transcribe_channel(&input())
            .expect("beam evidence batch");
        let records = observer.observations();
        assert!(!records.is_empty());
        for record in records {
            assert_eq!(record.labels(), None);
            assert_eq!(
                record.frame_labels().kind(),
                gigaam_recognition::FrameLabelKind::CtcRepresentativePath
            );
            assert_eq!(record.tokens(), &[Token::new(1, 0)]);
        }
    }

    #[test]
    fn evidence_observer_emits_one_record_per_window_and_leaves_the_transcript_unchanged() {
        let enabled_calls = Arc::new(AtomicUsize::new(0));
        let observer = Arc::new(EvidenceRecordingObserver {
            observations: Mutex::new(Vec::new()),
        });
        let mut enabled = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend(),
            decoder: EvidenceDecoder {
                calls: enabled_calls.clone(),
            },
            config: config(),
            control: ExecutionControl::without_deadline(),
            observations: ObservationMode::disabled().with_evidence(observer.clone()),
        })
        .expect("test batch setup must be valid");
        let enabled_transcript = enabled
            .transcribe_channel(&input())
            .expect("evidence decoder must transcribe every window");
        let records = observer.observations();
        assert_eq!(records.len(), enabled_calls.load(Ordering::SeqCst));
        assert_eq!(records.len(), enabled_transcript.windows());
        for (index, record) in records.iter().enumerate() {
            assert_eq!(record.index(), index);
            let expected_kind = if index + 1 == records.len() {
                WindowKind::Tail
            } else {
                WindowKind::Body
            };
            assert_eq!(record.kind(), expected_kind);
            assert_eq!(record.output_frames(), record.frame_labels().values().len());
            assert_eq!(record.output_frames(), record.mask().len());
            assert_eq!(record.tokens(), &[Token::new(1, 0)]);
            assert_eq!(record.word_spans(), &[(0, 0)]);
            for &(first, last) in record.word_spans() {
                assert!(first <= last);
                assert!(
                    last < record.tokens().len(),
                    "a word span must index within this record's own tokens list"
                );
            }
        }

        let disabled_calls = Arc::new(AtomicUsize::new(0));
        let mut disabled = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend(),
            decoder: EvidenceDecoder {
                calls: disabled_calls.clone(),
            },
            config: config(),
            control: ExecutionControl::without_deadline(),
            observations: ObservationMode::disabled(),
        })
        .expect("test batch setup must be valid");
        let disabled_transcript = disabled
            .transcribe_channel(&input())
            .expect("evidence decoder must transcribe with the evidence channel disabled");
        assert_eq!(
            disabled_calls.load(Ordering::SeqCst),
            enabled_calls.load(Ordering::SeqCst)
        );
        assert_eq!(disabled_transcript, enabled_transcript);
    }

    #[test]
    fn evidence_geometry_matches_window_arithmetic_including_an_off_grid_tail_window() {
        // Frontend feature rate is sample_rate / hop_length = 64 / 2 = 32 Hz; the decoder's frame
        // rate is 8 Hz, so this fixture's subsampling factor is 32 / 8 = 4. A 100-sample (1.5625 s)
        // input with a 1.0 s window and 0.25 s overlap produces a body window starting on the
        // subsampling grid and a tail window widened backward to an off-grid start.
        let sample_rate = SampleRate::new(64).expect("test sample rate is positive");
        let observer = Arc::new(EvidenceRecordingObserver {
            observations: Mutex::new(Vec::new()),
        });
        let mut transcriber = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend_at_sample_rate(64),
            decoder: EvidenceDecoder {
                calls: Arc::new(AtomicUsize::new(0)),
            },
            config: BatchConfig::new(sample_rate, 1.0, 0.25, PadPolicy::Exact)
                .expect("test batch configuration must be valid"),
            control: ExecutionControl::without_deadline(),
            observations: ObservationMode::disabled().with_evidence(observer.clone()),
        })
        .expect("test batch setup must be valid");
        let audio = ChannelAudio::new(vec![0.25; 100]).expect("test samples must be finite");
        transcriber
            .transcribe_channel(&audio)
            .expect("evidence decoder must transcribe every window");
        let records = observer.observations();
        assert_eq!(
            records.len(),
            2,
            "this fixture must produce exactly a body and a tail window"
        );
        for record in &records {
            assert_eq!(
                record.origin() * 4 + record.residue(),
                record.first_feature_frame(),
                "origin * subsampling_factor + residue must reconstruct the first feature frame"
            );
            assert!(
                record.residue() < 4,
                "residue must stay within one subsampling period"
            );
        }
        assert_eq!(
            (records[0].kind(), records[0].residue()),
            (WindowKind::Body, 0)
        );
        assert_eq!(
            (records[1].kind(), records[1].residue()),
            (WindowKind::Tail, 2)
        );
        assert_eq!(records[1].first_feature_frame(), 18);
        assert_eq!(records[1].origin(), 4);
    }

    #[test]
    fn batch_warmup_and_work_deliver_the_request_control() {
        struct ContextDecoder {
            control: ExecutionControl,
            calls: Arc<AtomicUsize>,
        }
        impl WindowDecoder for ContextDecoder {
            fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
                gigaam_recognition::SilenceCapability::LegacyBlank
            }
            fn frame_rate(&self) -> FrameRate {
                FrameRate::new(8.0).expect("valid rate")
            }
            fn decode(
                &mut self,
                _: gigaam_audio::FeatureMatrixView<'_>,
            ) -> Result<Decoded, String> {
                Err("legacy path used".into())
            }
            fn decode_in_context(
                &mut self,
                features: gigaam_audio::FeatureMatrixView<'_>,
                _: gigaam_recognition::ScoreDetail,
                control: &ExecutionControl,
            ) -> Result<Decoded, String> {
                assert!(self.control.shares_identity(control));
                self.calls.fetch_add(1, Ordering::SeqCst);
                control.request_cancellation();
                control.checkpoint()?;
                Decoded::new(
                    vec![],
                    vec![false; features.frames()],
                    features.frames(),
                    0.0,
                )
            }
        }
        for warmup in [true, false] {
            let control = ExecutionControl::for_request();
            let calls = Arc::new(AtomicUsize::new(0));
            let mut batch = BatchTranscriber::new(BatchSetup {
                frontend: test_support::frontend(),
                decoder: ContextDecoder {
                    control: control.clone(),
                    calls: Arc::clone(&calls),
                },
                config: config(),
                control,
                observations: ObservationMode::disabled(),
            })
            .expect("valid setup");
            let result = if warmup {
                batch.warmup()
            } else {
                batch.transcribe_channel(&input()).map(|_| ())
            };
            assert!(result.is_err());
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn cancellation_before_or_during_recognition_commits_no_transcript_and_starts_no_successor() {
        let before_calls = Arc::new(AtomicUsize::new(0));
        let before_control = ExecutionControl::without_deadline();
        before_control.request_cancellation();
        let mut before = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend(),
            decoder: DeterministicDecoder::ordinary(before_calls.clone()),
            config: config(),
            control: before_control.clone(),
            observations: ObservationMode::disabled(),
        })
        .expect("test batch setup must be valid");
        assert!(before.transcribe_channel(&input()).is_err());
        assert_eq!(before_calls.load(Ordering::SeqCst), 0);
        assert_eq!(before_control.state(), ExecutionState::CancelRequested);

        let race_calls = Arc::new(AtomicUsize::new(0));
        let race_control = ExecutionControl::without_deadline();
        let mut race = BatchTranscriber::new(BatchSetup {
            frontend: test_support::frontend(),
            decoder: DeterministicDecoder::cancelling(race_calls.clone(), race_control.clone()),
            config: config(),
            control: race_control.clone(),
            observations: ObservationMode::disabled(),
        })
        .expect("test batch setup must be valid");
        assert!(race.transcribe_channel(&input()).is_err());
        assert_eq!(
            race_calls.load(Ordering::SeqCst),
            1,
            "a cancellation racing the first return prevents every successor window"
        );
        assert_eq!(race_control.state(), ExecutionState::CancelRequested);
    }
    #[test]
    fn scored_batch_preserves_words_and_uses_real_padded_window_observations() -> Result<(), String>
    {
        use gigaam_recognition::ScoreDetail;
        struct ScoredDecoder(f32);
        impl WindowDecoder for ScoredDecoder {
            fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
                gigaam_recognition::SilenceCapability::LegacyBlank
            }
            fn frame_rate(&self) -> FrameRate {
                match FrameRate::new(50.0) {
                    Ok(rate) => rate,
                    Err(error) => panic!("invalid test frame rate: {error}"),
                }
            }
            fn decode(
                &mut self,
                features: gigaam_audio::FeatureMatrixView<'_>,
            ) -> Result<Decoded, String> {
                self.decode_with_detail(features, ScoreDetail::None)
            }
            fn decode_with_detail(
                &mut self,
                _: gigaam_audio::FeatureMatrixView<'_>,
                detail: ScoreDetail,
            ) -> Result<Decoded, String> {
                let token = match detail {
                    ScoreDetail::None => Token::new(1, 0),
                    ScoreDetail::TokenLogProbabilities => Token::scored(1, 0, -0.25)?,
                };
                Decoded::new_with_tokens(gigaam_recognition::DecodedTokensInput {
                    words: vec![Word::new("hello".into(), self.0, self.0 + 0.02)?],
                    silence: vec![false],
                    output_frames: 1,
                    encoder_seconds: 0.0,
                    tokens: vec![token],
                    word_spans: vec![(0, 0)],
                })
            }
        }
        let config = vad_config(PadPolicy::PadToWindow, 0.2);
        let mut plain = vad_batch(
            ScoredDecoder(0.0),
            config,
            ObservationMode::disabled(),
            ExecutionControl::without_deadline(),
        );
        let mut scored = vad_batch(
            ScoredDecoder(0.0),
            config,
            ObservationMode::disabled(),
            ExecutionControl::without_deadline(),
        );
        let input = pcm(1025);
        let expected = plain.transcribe_channel(&input)?;
        let mut detector = vad(vec![0.1, 0.7, 0.3]);
        let result = scored.transcribe_scored_in_context(&input, &mut detector, None, None)?;
        assert_eq!(expected.text(), result.text());
        assert_eq!(expected.words()[0].start(), result.words()[0].start());
        assert_eq!(expected.words()[0].end(), result.words()[0].end());
        let channel = crate::turns::ChannelTranscript::new(0, result.into_words())?;
        let segments = channel.scored_segments(crate::turns::TurnGap::new(1.0)?)?;
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].tokens()[0].id(), 1);
        assert_eq!(segments[0].seek(), 0);
        assert!((segments[0].no_speech_probability() - (1.0 - f64::from(0.7_f32))).abs() < 1e-12);
        assert_eq!(segments[0].average_log_probability(), -0.25);
        assert_eq!(detector.calls.load(Ordering::SeqCst), 1);
        assert!(scored.timings().vad_seconds() > 0.0);

        let mut long_batch = vad_batch(
            ScoredDecoder(0.3),
            vad_config(PadPolicy::PadToWindow, 0.8),
            ObservationMode::disabled(),
            ExecutionControl::without_deadline(),
        );
        let long_input = pcm(32_000);
        let mut long_detector = vad(vec![0.6; 63]);
        let long_result =
            long_batch.transcribe_scored_in_context(&long_input, &mut long_detector, None, None)?;
        let segments = crate::turns::ChannelTranscript::new(0, long_result.into_words())?
            .scored_segments(crate::turns::TurnGap::new(1.0)?)?;
        assert!(segments.len() > 1);
        assert_eq!(segments[0].seek(), 0);
        assert_eq!(segments[1].seek(), 60);
        assert!(segments.iter().all(|segment| segment.end() <= 2.0));
        assert_eq!(long_detector.calls.load(Ordering::SeqCst), 1);

        let mut grouped = vad_batch(
            ScoredDecoder(0.0),
            vad_config(PadPolicy::PadToWindow, 0.2),
            ObservationMode::disabled(),
            ExecutionControl::without_deadline(),
        );
        let mut grouped_detector = vad(vec![0.0, 0.0, 0.8, 0.8, 0.8, 0.0]);
        let grouped_result = grouped.transcribe_scored_in_context(
            &pcm(3_072),
            &mut grouped_detector,
            Some(vad_policy(0.0)),
            None,
        )?;
        let grouped_segments =
            crate::turns::ChannelTranscript::new(0, grouped_result.into_words())?
                .scored_segments(crate::turns::TurnGap::new(1.0)?)?;
        assert_eq!(grouped_segments.len(), 1);
        assert_eq!(grouped_segments[0].seek(), 6);
        assert_eq!(grouped_detector.calls.load(Ordering::SeqCst), 1);
        Ok(())
    }
}
