// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.
//
// This file is part of GigaAM v3 Runtime, free software distributed under
// the terms of the GNU Lesser General Public License, either version 3 of the
// License, or (at your option) any later version. See COPYING.LESSER and COPYING
// for the full terms. There is NO WARRANTY, to the extent permitted by law.

//! Single-channel incremental transcription state and revision events.

use crate::contracts::{
    ChannelSnapshot, EndpointSource, FinalEvent, FinalReason, FrontierEvent, SilenceSkipPolicy,
    SnapshotWord, StreamConfig, StreamEvent, StreamLockPolicy, StreamWord, TranscriptWord,
    WordFinality, WordStability, WordsEvent, checkpoint,
};
use crate::endpoint::{AcousticEndpointState, Endpoint, SpeechState, detect};
use crate::padding::pad_noise;
use crate::stitch::{Window, WindowWords, seam, stitch_aligned};
use crate::text::normalize_word;
use gigaam_audio::{
    ChannelAudio, ChannelAudioView, FeatureMatrix, FeatureMatrixView, FrontendProcessor,
    FrontendScratch,
};
use gigaam_primitives::{trunc_f32_to_usize, usize_to_f32};
use gigaam_recognition::vad::{VAD_FPS, VAD_SR, mask};
use gigaam_recognition::{
    ExecutionControl, FrameRate, SilenceCapability, SpeechProbabilityDetector, WindowDecoder,
};
use std::sync::Arc;
use std::time::Instant;

/// The explicitly selected endpoint capability for a streaming session.
pub enum EndpointDetector<D> {
    Manual,
    Blank,
    Vad(D),
    /// Manual endpointing with one detector used solely for silence skipping.
    ManualWithVad(D),
    /// Blank endpointing with one detector used solely for silence skipping.
    BlankWithVad(D),
}

/// Typed capabilities required to create one streaming session.
pub struct StreamSetup<D: WindowDecoder, V: SpeechProbabilityDetector> {
    pub frontend: Arc<FrontendProcessor>,
    pub decoder: D,
    pub config: StreamConfig,
    pub detector: EndpointDetector<V>,
    pub control: ExecutionControl,
}

/// Mutable single-channel streaming transcription state.
pub struct StreamSession<D: WindowDecoder, V: SpeechProbabilityDetector> {
    config: StreamConfig,
    frontend: Arc<FrontendProcessor>,
    decoder: D,
    detector: EndpointDetector<V>,
    acoustic: AcousticEndpointState,
    acoustic_mode: bool,
    buffer_start_sample: usize,
    control: ExecutionControl,
    sample_rate: usize,
    frame_rate: FrameRate,
    full_samples: usize,
    full_frames: usize,
    noise: Vec<f32>,
    noise_mel: Vec<f32>,
    mel: Vec<f32>,
    /// Mel frames fully inside real audio that are already computed.
    real_full_frames: usize,
    scratch: FrontendScratch,
    column: Vec<f32>,
    frame: Vec<f32>,
    /// Absolute time of `buffer[0]`.
    start_time: f32,
    buffer: Vec<f32>,
    decoded_samples: usize,
    processed_samples: usize,
    committed: Vec<StreamWord>,
    /// Exactly the word line a client reaches after applying every emitted patch.
    emitted: Vec<StreamWord>,
    final_sent: usize,
    stable_sent: usize,
    /// Current-window words at absolute times, before committed-frontier filtering.
    current: Vec<TranscriptWord>,
    /// Pre-cut words waiting for a seam.
    previous: Option<WindowWords>,
    /// Current-window words before this time are committed.
    cut_time: f32,
    decodes: usize,
    decode_seconds: f64,
    encoder_seconds: f64,
}

/// One decoded window before the session accepts it into its mutable application state.
struct DecodedCandidate {
    words: Vec<gigaam_recognition::Word>,
    silence: Vec<bool>,
    output_frames: usize,
    accounting: DecodedAccounting,
}

#[derive(Clone, Copy)]
struct DecodedAccounting {
    real_full_frames: usize,
    decoded_samples: usize,
    elapsed: f64,
    encoder_seconds: f64,
}

/// Selects whether a decode advances a live stream or finalizes its remaining input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StreamProgress {
    Advance,
    Flush,
}

impl<D: WindowDecoder, V: SpeechProbabilityDetector> StreamSession<D, V> {
    pub fn new(setup: StreamSetup<D, V>) -> Result<Self, String> {
        Self::new_with_analysis(setup, |frontend, samples| frontend.log_mel(samples))
    }

    fn new_with_analysis(
        setup: StreamSetup<D, V>,
        mut analyze: impl FnMut(&FrontendProcessor, &[f32]) -> Result<FeatureMatrix, String>,
    ) -> Result<Self, String> {
        let StreamSetup {
            frontend,
            decoder,
            config,
            detector,
            control,
        } = setup;
        if config.sample_rate() != frontend.sample_rate() {
            return Err(format!(
                "stream configuration sample rate {} Hz does not match frontend sample rate {} Hz",
                config.sample_rate().hertz(),
                frontend.sample_rate().hertz()
            ));
        }
        if frontend.is_centered() {
            return Err("stream requires center=false in the frontend".into());
        }
        let sample_rate = config.sample_rate().as_usize()?;
        match (config.endpoint_source(), &detector) {
            (EndpointSource::Manual, EndpointDetector::Manual)
                if config.silence_skip() == SilenceSkipPolicy::Off => {}
            (EndpointSource::Manual, EndpointDetector::ManualWithVad(_))
                if config.silence_skip() != SilenceSkipPolicy::Off => {}
            (EndpointSource::Blank, EndpointDetector::Blank)
                if config.silence_skip() == SilenceSkipPolicy::Off =>
            {
                if decoder.silence_capability() != SilenceCapability::LegacyBlank {
                    return Err("decoder does not support blank stream endpointing".into());
                }
            }
            (EndpointSource::Blank, EndpointDetector::BlankWithVad(_))
                if config.silence_skip() != SilenceSkipPolicy::Off =>
            {
                if decoder.silence_capability() != SilenceCapability::LegacyBlank {
                    return Err("decoder does not support blank stream endpointing".into());
                }
            }
            (EndpointSource::Vad, EndpointDetector::Vad(_)) => {
                if sample_rate != VAD_SR {
                    return Err(format!(
                        "vad endpoint requires 16 kHz, model has {sample_rate}"
                    ));
                }
            }
            _ => {
                return Err(
                    "stream endpoint configuration does not match its injected detector".into(),
                );
            }
        }
        let full_samples = config.full_window_samples().get();
        let noise = pad_noise(full_samples, 0x5eed);
        let noise_features = analyze(&frontend, &noise)?;
        let full_frames = noise_features.frames();
        let noise_mel = noise_features.into_values();
        let scratch = frontend.scratch()?;
        let mel_bins = frontend.mel_bins();
        let fft_length = frontend.fft_length();
        let frame_rate = decoder.frame_rate();
        let acoustic_mode = decoder.silence_capability() != SilenceCapability::LegacyBlank;
        Ok(Self {
            config,
            frontend,
            decoder,
            detector,
            acoustic: AcousticEndpointState::default(),
            acoustic_mode,
            buffer_start_sample: 0,
            control,
            sample_rate,
            frame_rate,
            full_samples,
            full_frames,
            noise,
            mel: noise_mel.clone(),
            noise_mel,
            real_full_frames: 0,
            scratch,
            column: vec![0.0; mel_bins],
            frame: vec![0.0; fft_length],
            start_time: 0.0,
            buffer: Vec::with_capacity(full_samples),
            decoded_samples: 0,
            processed_samples: 0,
            committed: Vec::new(),
            emitted: Vec::new(),
            final_sent: 0,
            stable_sent: 0,
            current: Vec::new(),
            previous: None,
            cut_time: 0.0,
            decodes: 0,
            decode_seconds: 0.0,
            encoder_seconds: 0.0,
        })
    }

    /// Warm up the full window shape with deterministic padding.
    pub fn warmup(&mut self) -> Result<(), String> {
        checkpoint(&self.control)?;
        let features =
            FeatureMatrixView::new(self.frontend.mel_bins(), self.full_frames, &self.noise_mel)?;
        checkpoint(&self.control)?;
        self.decoder.decode_in_context(
            features,
            gigaam_recognition::ScoreDetail::None,
            &self.control,
        )?;
        checkpoint(&self.control)
    }

    pub fn now(&self) -> f32 {
        self.start_time + usize_to_f32(self.buffer.len()) / usize_to_f32(self.sample_rate)
    }

    pub fn transcript(&self) -> &[StreamWord] {
        &self.emitted
    }

    pub const fn cut_time(&self) -> f32 {
        self.cut_time
    }

    pub fn committed(&self) -> &[StreamWord] {
        &self.committed
    }

    pub const fn decodes(&self) -> usize {
        self.decodes
    }

    pub const fn decoder_seconds(&self) -> f64 {
        self.decode_seconds
    }

    pub const fn encoder_seconds(&self) -> f64 {
        self.encoder_seconds
    }

    /// Produces the immutable dialogue input for one original channel.
    pub fn snapshot(&self, channel: usize) -> Result<ChannelSnapshot, String> {
        let words = self
            .emitted
            .iter()
            .enumerate()
            .map(|(index, word)| {
                SnapshotWord::new(
                    word.word().clone(),
                    if index < self.final_sent {
                        WordFinality::Final
                    } else {
                        WordFinality::Open
                    },
                    word.stability(),
                )
            })
            .collect();
        ChannelSnapshot::new(
            channel,
            words,
            self.cut_time,
            self.now() - self.config.horizon_sec(),
        )
    }

    /// Supplies validated model-rate samples and returns all resulting application events.
    pub fn push(&mut self, input: &ChannelAudio) -> Result<Vec<StreamEvent>, String> {
        let step = self.config.step_samples().get();
        let mut events = Vec::new();
        let mut remaining = input.samples();
        while !remaining.is_empty() {
            let room = self
                .full_samples
                .checked_sub(self.buffer.len())
                .ok_or_else(|| "stream buffer exceeds its validated window length".to_owned())?;
            let unprocessed = self
                .buffer
                .len()
                .checked_sub(self.processed_samples)
                .ok_or_else(|| "stream decoded sample count exceeds its buffer".to_owned())?;
            let to_step = step.saturating_sub(unprocessed);
            let take = remaining.len().min(room).min(to_step);
            self.buffer.extend_from_slice(&remaining[..take]);
            remaining = &remaining[take..];
            let grown = self
                .buffer
                .len()
                .checked_sub(self.processed_samples)
                .ok_or_else(|| "stream decoded sample count exceeds its buffer".to_owned())?;
            if self.buffer.len() >= self.full_samples || grown >= step {
                events.extend(self.tick(StreamProgress::Advance)?);
            }
            if take == 0 && self.buffer.len() >= self.full_samples {
                return Err("stream buffer is full and did not shrink after a tick".into());
            }
        }
        Ok(events)
    }

    /// Ends the stream by decoding and committing its remaining tail.
    pub fn flush(&mut self) -> Result<Vec<StreamEvent>, String> {
        self.tick(StreamProgress::Flush)
    }

    fn decode(&mut self) -> Result<DecodedCandidate, String> {
        checkpoint(&self.control)?;
        let hop = self.frontend.hop_length();
        let fft_length = self.frontend.fft_length();
        let mel_bins = self.frontend.mel_bins();
        let length = self.buffer.len();
        let real_frames = if length >= fft_length {
            length
                .checked_sub(fft_length)
                .ok_or_else(|| "stream frame range underflows".to_owned())?
                / hop
                + 1
        } else {
            0
        };
        let padded_frames = length.div_ceil(hop).min(self.full_frames);
        for time in self.real_full_frames..padded_frames {
            let offset = time
                .checked_mul(hop)
                .ok_or_else(|| "stream feature offset overflows".to_owned())?;
            for sample in 0..fft_length {
                let index = offset
                    .checked_add(sample)
                    .ok_or_else(|| "stream feature sample index overflows".to_owned())?;
                self.frame[sample] = if index < length {
                    self.buffer[index]
                } else {
                    self.noise[index]
                };
            }
            self.frontend
                .frame_log_mel(&self.frame, &mut self.column, &mut self.scratch)?;
            for mel_bin in 0..mel_bins {
                let index = mel_bin
                    .checked_mul(self.full_frames)
                    .and_then(|value| value.checked_add(time))
                    .ok_or_else(|| "stream mel index overflows".to_owned())?;
                self.mel[index] = self.column[mel_bin];
            }
        }
        checkpoint(&self.control)?;
        let started = Instant::now();
        let features = FeatureMatrixView::new(mel_bins, self.full_frames, &self.mel)?;
        let decoded = self.decoder.decode_with_output(
            features,
            gigaam_recognition::strategy::OutputRequest {
                silence: (self.config.endpoint_source() == EndpointSource::Blank)
                    .then_some(gigaam_recognition::SilenceCapability::LegacyBlank),
                ..gigaam_recognition::strategy::OutputRequest::plain()
            },
            &self.control,
        )?;
        checkpoint(&self.control)?;
        let elapsed = started.elapsed().as_secs_f64();
        let (words, silence, output_frames, encoder_seconds) = decoded.into_parts();
        let decode_seconds = elapsed - encoder_seconds;
        if !elapsed.is_finite()
            || !encoder_seconds.is_finite()
            || !decode_seconds.is_finite()
            || decode_seconds < 0.0
        {
            return Err("recognition decoder reported an invalid stream duration".into());
        }
        Ok(DecodedCandidate {
            words,
            silence,
            output_frames,
            accounting: DecodedAccounting {
                real_full_frames: real_frames.min(self.full_frames),
                decoded_samples: length,
                elapsed,
                encoder_seconds,
            },
        })
    }

    fn commit_decode(&mut self, accounting: DecodedAccounting) -> Result<(), String> {
        let decode_seconds = self.decode_seconds + accounting.elapsed;
        let encoder_seconds = self.encoder_seconds + accounting.encoder_seconds;
        if !decode_seconds.is_finite() || !encoder_seconds.is_finite() {
            return Err("stream accumulated decoder duration is invalid".into());
        }
        let decodes = self
            .decodes
            .checked_add(1)
            .ok_or_else(|| "stream decode count overflows".to_owned())?;
        self.real_full_frames = accounting.real_full_frames;
        self.decode_seconds = decode_seconds;
        self.encoder_seconds = encoder_seconds;
        self.decodes = decodes;
        self.decoded_samples = accounting.decoded_samples;
        self.processed_samples = accounting.decoded_samples;
        Ok(())
    }

    fn open_words(&self) -> Vec<TranscriptWord> {
        let mut words: Vec<TranscriptWord> = self
            .current
            .iter()
            .filter(|word| word.start() >= self.cut_time - 0.06)
            .cloned()
            .collect();
        while let Some(word) = words.first() {
            let duplicate = self.committed.iter().rev().take(12).any(|committed| {
                (committed.start() - word.start()).abs() <= 0.12
                    && normalize_word(committed.text()) == normalize_word(word.text())
            });
            if duplicate {
                words.remove(0);
            } else {
                break;
            }
        }
        words
    }

    fn open_line(&self) -> Result<Vec<TranscriptWord>, String> {
        let now = self.now();
        match &self.previous {
            Some(previous) if !previous.words().is_empty() => {
                let current =
                    WindowWords::new(Window::new(self.start_time, now)?, self.open_words());
                stitch_aligned(&[previous.clone(), current], 0.25)
            }
            Some(_) | None => Ok(self.open_words()),
        }
    }

    fn commit(&mut self, words: &[TranscriptWord]) {
        self.committed.extend(
            words
                .iter()
                .cloned()
                .map(|word| StreamWord::new(word, WordStability::Stable)),
        );
    }

    fn resolve_seam(&mut self, now: f32) -> Result<(), String> {
        let Some(previous) = self.previous.take() else {
            return Ok(());
        };
        if previous.words().is_empty() {
            return Ok(());
        }
        let current = WindowWords::new(Window::new(self.start_time, now)?, self.open_words());
        let seam = seam(previous.words(), previous.end(), &current, 0.25)?;
        let committed = previous
            .words()
            .get(..seam.previous_count())
            .ok_or_else(|| "stream seam left index exceeds the previous window".to_owned())?
            .to_vec();
        self.commit(&committed);
        self.cut_time = current
            .words()
            .get(seam.current_skip())
            .map_or(now, TranscriptWord::start);
        Ok(())
    }

    fn reset_buffer(&mut self, retained_samples: usize) -> Result<(), String> {
        let retain = retained_samples.min(self.buffer.len());
        let length = self.buffer.len();
        let dropped = length
            .checked_sub(retain)
            .ok_or_else(|| "stream retained sample count exceeds its buffer".to_owned())?;
        self.buffer_start_sample = self
            .buffer_start_sample
            .checked_add(dropped)
            .ok_or("stream source position overflows")?;
        self.start_time += usize_to_f32(dropped) / usize_to_f32(self.sample_rate);
        self.buffer.drain(..dropped);
        self.mel.copy_from_slice(&self.noise_mel);
        self.real_full_frames = 0;
        self.decoded_samples = 0;
        self.processed_samples = self.buffer.len();
        self.current.clear();
        Ok(())
    }

    fn emit(
        &mut self,
        open: &[TranscriptWord],
        now: f32,
        reason: Option<FinalReason>,
        events: &mut Vec<StreamEvent>,
    ) -> Result<(), String> {
        let mut target = self.committed.clone();
        target.extend(open.iter().cloned().map(|word| {
            let stability = if word.start() < now - self.config.horizon_sec() {
                WordStability::Stable
            } else {
                WordStability::Revisable
            };
            StreamWord::new(word, stability)
        }));
        let shared = self.emitted.len().min(target.len());
        let revise_from = (0..shared)
            .find(|&index| !same(&self.emitted[index], &target[index]))
            .unwrap_or(shared);
        if revise_from < target.len() || revise_from < self.emitted.len() {
            events.push(StreamEvent::Words(WordsEvent::new(
                now,
                revise_from,
                target[revise_from..].to_vec(),
            )?));
            self.emitted.truncate(revise_from);
            self.emitted.extend_from_slice(&target[revise_from..]);
        }
        let stable = target
            .iter()
            .take_while(|word| word.stability() == WordStability::Stable)
            .count();
        if stable > self.stable_sent {
            self.stable_sent = stable;
            for word in &mut self.emitted[..stable] {
                word.set_stable();
            }
            events.push(StreamEvent::Stable(FrontierEvent::new(now, stable)?));
        }
        if self.committed.len() > self.final_sent {
            self.final_sent = self.committed.len();
            for word in &mut self.emitted[..self.final_sent] {
                word.set_stable();
            }
            let reason = reason.unwrap_or(FinalReason::ForcedOrLocked);
            events.push(StreamEvent::Final(FinalEvent::new(
                now,
                self.final_sent,
                reason,
            )?));
        }
        Ok(())
    }

    fn acoustic_observation(&mut self) -> Result<Vec<f32>, String> {
        checkpoint(&self.control)?;
        let audio = ChannelAudioView::new(&self.buffer)?;
        let detector = match &mut self.detector {
            EndpointDetector::Vad(detector)
            | EndpointDetector::ManualWithVad(detector)
            | EndpointDetector::BlankWithVad(detector) => detector,
            EndpointDetector::Manual | EndpointDetector::Blank => {
                return Err("silence skip requires a detector".into());
            }
        };
        let probabilities = detector.probabilities(audio)?;
        checkpoint(&self.control)?;
        if probabilities.len() != self.buffer.len().div_ceil(512)
            || probabilities
                .iter()
                .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        {
            return Err("invalid acoustic probability frames".into());
        }
        Ok(probabilities)
    }

    fn skip_advance(&mut self, probabilities: &[f32]) -> Result<(), String> {
        let mut acoustic = self.acoustic;
        let endpoint = if self.config.endpoint_source() == EndpointSource::Vad {
            if self.acoustic_mode {
                let (next, endpoint) = acoustic.observe_window(
                    self.buffer_start_sample,
                    self.buffer.len(),
                    probabilities,
                    self.config.vad_threshold().get(),
                    self.config.rules(),
                    self.sample_rate,
                )?;
                acoustic = next;
                endpoint
            } else {
                let silence = mask(probabilities, self.config.vad_threshold().get())?;
                detect(
                    self.config.rules(),
                    &silence,
                    silence.len(),
                    VAD_FPS,
                    SpeechState::Absent,
                )?
            }
        } else {
            Endpoint::None
        };
        checkpoint(&self.control)?;
        let retain = if endpoint == Endpoint::NoSpeech || endpoint == Endpoint::AfterSpeech {
            Some(self.config.retained_silence_samples().get())
        } else if self.buffer.len() >= self.full_samples {
            Some(self.config.overlap_samples().get())
        } else {
            None
        };
        if let Some(retain) = retain {
            self.reset_buffer(retain)?;
            if endpoint != Endpoint::None {
                acoustic.clear_turn();
            }
            self.cut_time = self.start_time;
        } else {
            self.processed_samples = self.buffer.len();
        }
        self.acoustic = acoustic;
        self.previous = None;
        Ok(())
    }

    fn tick(&mut self, progress: StreamProgress) -> Result<Vec<StreamEvent>, String> {
        checkpoint(&self.control)?;
        let mut events = Vec::new();
        let length = self.buffer.len();
        if length == 0 {
            if progress == StreamProgress::Flush
                && (self.acoustic_mode
                    || matches!(self.config.endpoint_source(), EndpointSource::Manual))
            {
                if let Some(previous) = self.previous.take() {
                    self.commit(previous.words());
                }
                self.emit(
                    &[],
                    self.now(),
                    Some(FinalReason::ForcedOrLocked),
                    &mut events,
                )?;
                self.acoustic.clear_turn();
                self.cut_time = self.start_time;
            }
            return Ok(events);
        }
        let length_seconds = usize_to_f32(length) / usize_to_f32(self.sample_rate);
        let now = self.start_time + length_seconds;
        let observation = if progress == StreamProgress::Advance
            && matches!(
                self.config.silence_skip(),
                SilenceSkipPolicy::AcousticWindow { .. }
            ) {
            Some(self.acoustic_observation()?)
        } else {
            None
        };
        if let (SilenceSkipPolicy::AcousticWindow { threshold }, Some(probabilities)) =
            (self.config.silence_skip(), observation.as_ref())
            && probabilities.iter().all(|p| *p < threshold.get())
            && self.current.is_empty()
            && self
                .previous
                .as_ref()
                .is_none_or(|previous| previous.words().is_empty())
            && self.committed.len() == self.final_sent
            && self.emitted.len() == self.final_sent
        {
            self.skip_advance(probabilities)?;
            return Ok(events);
        }
        let candidate = self.decode()?;
        checkpoint(&self.control)?;
        let DecodedCandidate {
            words: recognition_words,
            silence,
            output_frames,
            accounting,
        } = candidate;
        let words = recognition_words
            .into_iter()
            .map(TranscriptWord::from_recognition)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .filter(|word| word.start() < length_seconds)
            .map(|word| word.capped_end(length_seconds))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .map(|word| word.shifted(self.start_time))
            .collect::<Result<Vec<_>, _>>()?;
        let upto = trunc_f32_to_usize(length_seconds * self.frame_rate.get())
            .map_err(|error| format!("stream endpoint frame count: {error}"))?
            .min(output_frames);
        let speech_state = if self.previous.is_some() || !words.is_empty() {
            SpeechState::Present
        } else {
            SpeechState::Absent
        };
        let mut acoustic = self.acoustic;
        let endpoint = match &mut self.detector {
            EndpointDetector::Vad(detector) => {
                let probabilities = match observation {
                    Some(probabilities) => probabilities,
                    None => {
                        let audio = ChannelAudioView::new(&self.buffer)?;
                        checkpoint(&self.control)?;
                        let probabilities = detector.probabilities(audio)?;
                        checkpoint(&self.control)?;
                        probabilities
                    }
                };
                if self.acoustic_mode {
                    let (next, endpoint) = acoustic.observe_window(
                        self.buffer_start_sample,
                        length,
                        &probabilities,
                        self.config.vad_threshold().get(),
                        self.config.rules(),
                        self.sample_rate,
                    )?;
                    acoustic = next;
                    endpoint
                } else {
                    let silence_mask = mask(&probabilities, self.config.vad_threshold().get())?;
                    detect(
                        self.config.rules(),
                        &silence_mask,
                        silence_mask.len(),
                        VAD_FPS,
                        speech_state,
                    )?
                }
            }
            EndpointDetector::Manual | EndpointDetector::ManualWithVad(_) => Endpoint::None,
            EndpointDetector::Blank | EndpointDetector::BlankWithVad(_) => detect(
                self.config.rules(),
                &silence,
                upto,
                self.frame_rate.get(),
                speech_state,
            )?,
        };
        checkpoint(&self.control)?;
        self.commit_decode(accounting)?;
        self.acoustic = acoustic;
        self.current = words;
        let full = length >= self.full_samples;
        let resolves_seam = match progress {
            StreamProgress::Advance => {
                length_seconds >= self.config.overlap_sec() + self.config.seam_after_sec()
                    || endpoint != Endpoint::None
                    || full
            }
            StreamProgress::Flush => true,
        };
        if self.previous.is_some() && resolves_seam {
            self.resolve_seam(now)?;
        }
        if self.config.lock_policy() == StreamLockPolicy::CommitStable && self.previous.is_none() {
            let lock_time = now - self.config.horizon_sec();
            let open = self.open_words();
            let committed = open
                .iter()
                .take_while(|word| word.start() < lock_time)
                .cloned()
                .collect::<Vec<_>>();
            if !committed.is_empty() {
                self.commit(&committed);
                self.cut_time = self.cut_time.max(lock_time);
            }
        }
        let open = self.open_line()?;
        match progress {
            StreamProgress::Flush
                if self.acoustic_mode
                    || matches!(self.config.endpoint_source(), EndpointSource::Manual) =>
            {
                self.commit(&open);
                self.emit(&[], now, Some(FinalReason::ForcedOrLocked), &mut events)?;
                self.reset_buffer(0)?;
                self.acoustic.clear_turn();
                self.cut_time = self.start_time;
            }
            StreamProgress::Flush => match speech_state {
                SpeechState::Present => {
                    self.commit(&open);
                    self.emit(&[], now, Some(FinalReason::Endpoint), &mut events)?;
                    self.reset_buffer(0)?;
                    self.cut_time = self.start_time;
                }
                SpeechState::Absent => {
                    self.emit(&open, now, None, &mut events)?;
                    self.reset_buffer(0)?;
                    self.cut_time = self.start_time;
                }
            },
            StreamProgress::Advance => match (endpoint, speech_state) {
                (Endpoint::AfterSpeech, _)
                    if self.acoustic_mode || speech_state == SpeechState::Present =>
                {
                    self.commit(&open);
                    self.emit(&[], now, Some(FinalReason::Endpoint), &mut events)?;
                    self.reset_buffer(self.config.retained_silence_samples().get())?;
                    self.acoustic.clear_turn();
                    self.cut_time = self.start_time;
                }
                (Endpoint::NoSpeech, SpeechState::Absent)
                | (Endpoint::NoSpeech, SpeechState::Present) => {
                    self.emit(&open, now, None, &mut events)?;
                    self.reset_buffer(self.config.retained_silence_samples().get())?;
                    self.acoustic.clear_turn();
                    self.cut_time = self.start_time;
                }
                (Endpoint::AfterSpeech, _)
                | (Endpoint::None, SpeechState::Absent)
                | (Endpoint::None, SpeechState::Present) => {
                    if full {
                        self.emit(&open, now, None, &mut events)?;
                        self.previous =
                            Some(WindowWords::new(Window::new(self.start_time, now)?, open));
                        self.reset_buffer(self.config.overlap_samples().get())?;
                    } else {
                        self.emit(&open, now, None, &mut events)?;
                    }
                }
            },
        }
        Ok(events)
    }
}

fn same(left: &StreamWord, right: &StreamWord) -> bool {
    left.text() == right.text()
        && (left.start() - right.start()).abs() <= 0.1
        && (left.end() - right.end()).abs() <= 0.1
}

#[cfg(test)]
mod tests {
    use super::{EndpointDetector, StreamSession, StreamSetup};
    use crate::contracts::{EndpointSource, StreamConfig, StreamEvent, VadProbability};
    use gigaam_audio::{ChannelAudio, FeatureMatrixView, SampleRate};
    use gigaam_recognition::{
        Decoded, ExecutionControl, FrameRate, SpeechProbabilityDetector, WindowDecoder, Word,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn startup_analyzes_one_noise_window_per_session_and_warms_up_with_it() -> Result<(), String> {
        use std::sync::Mutex;

        type CapturedFeatures = (usize, usize, Vec<f32>);
        struct CaptureDecoder(Arc<Mutex<Vec<CapturedFeatures>>>);
        impl WindowDecoder for CaptureDecoder {
            fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
                gigaam_recognition::SilenceCapability::LegacyBlank
            }
            fn frame_rate(&self) -> FrameRate {
                FrameRate::new(8.0).expect("valid frame rate")
            }
            fn decode(&mut self, features: FeatureMatrixView<'_>) -> Result<Decoded, String> {
                self.0.lock().map_err(|_| "capture lock poisoned")?.push((
                    features.mel_bins(),
                    features.frames(),
                    features.values().to_vec(),
                ));
                Decoded::new(
                    vec![],
                    vec![false; features.frames()],
                    features.frames(),
                    0.0,
                )
            }
        }

        for (rate_hz, window_sec, channels) in [
            (16_000, 0.128, 1),
            (16_000, 2.0, 2),
            (8_000, 1.0, 3),
            (16, 0.125, 1),
        ] {
            let rate = SampleRate::new(rate_hz)?;
            let config = StreamConfig::timing_changes()
                .with_window_sec(window_sec)?
                .with_overlap_sec(0.0)?
                .with_step_sec(window_sec / 2.0)?
                .apply(StreamConfig::checked_default(rate)?)?
                .with_endpoint_source(EndpointSource::Manual)?;
            let frontend = crate::test_support::frontend_at_sample_rate(rate_hz);
            let expected = frontend.log_mel(&crate::padding::pad_noise(
                config.full_window_samples().get(),
                0x5eed,
            ))?;
            let analyses = AtomicUsize::new(0);
            let calls = Arc::new(Mutex::new(Vec::new()));
            for _ in 0..channels {
                let mut session = StreamSession::new_with_analysis(
                    StreamSetup {
                        frontend: Arc::clone(&frontend),
                        decoder: CaptureDecoder(Arc::clone(&calls)),
                        config: config.clone(),
                        detector: EndpointDetector::<NonFiniteDetector>::Manual,
                        control: ExecutionControl::without_deadline(),
                    },
                    |processor, samples| {
                        analyses.fetch_add(1, Ordering::SeqCst);
                        processor.log_mel(samples)
                    },
                )?;
                session.warmup()?;
            }
            assert_eq!(analyses.load(Ordering::SeqCst), channels);
            let calls = calls.lock().map_err(|_| "capture lock poisoned")?;
            assert_eq!(calls.len(), channels);
            for (bins, frames, values) in calls.iter() {
                assert_eq!((*bins, *frames), (expected.mel_bins(), expected.frames()));
                assert_eq!(values, expected.values());
            }
        }
        Ok(())
    }

    struct ScriptDecoder {
        lines: std::collections::VecDeque<Vec<Word>>,
    }

    impl WindowDecoder for ScriptDecoder {
        fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
            gigaam_recognition::SilenceCapability::LegacyBlank
        }
        fn frame_rate(&self) -> FrameRate {
            FrameRate::new(8.0).expect("the fixed test frame rate is valid")
        }
        fn decode(&mut self, features: FeatureMatrixView<'_>) -> Result<Decoded, String> {
            let words = self.lines.pop_front().ok_or("script exhausted")?;
            Decoded::new(
                words,
                vec![false; features.frames()],
                features.frames(),
                0.0,
            )
        }
    }

    fn scripted_word(text: &str, start: f32, end: f32) -> Result<Word, String> {
        Word::new(text.into(), start, end)
    }

    fn apply_patches(events: Vec<StreamEvent>, client: &mut Vec<crate::StreamWord>) {
        for event in events {
            match event {
                StreamEvent::Words(patch) => {
                    client.truncate(patch.revise_from());
                    client.extend_from_slice(patch.words());
                }
                StreamEvent::Stable(frontier) => {
                    for word in &mut client[..frontier.upto()] {
                        *word = word.clone().with_stability(crate::WordStability::Stable);
                    }
                }
                StreamEvent::Final(frontier) => {
                    for word in &mut client[..frontier.upto()] {
                        *word = word.clone().with_stability(crate::WordStability::Stable);
                    }
                }
            }
        }
    }

    fn script_session(
        lines: Vec<Vec<Word>>,
        seam_delay: f32,
    ) -> Result<StreamSession<ScriptDecoder, NonFiniteDetector>, String> {
        let rate = SampleRate::new(16_000)?;
        let config = StreamConfig::timing_changes()
            .with_window_sec(2.0)?
            .with_overlap_sec(0.5)?
            .with_step_sec(0.5)?
            .with_seam_after_sec(seam_delay)?
            .apply(StreamConfig::checked_default(rate)?)?
            .with_endpoint_source(EndpointSource::Manual)?;
        StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(rate.hertz()),
            decoder: ScriptDecoder {
                lines: lines.into(),
            },
            config,
            detector: EndpointDetector::Manual,
            control: ExecutionControl::without_deadline(),
        })
    }

    fn assert_line(client: &[crate::StreamWord], expected: &[(&str, f32, f32)]) {
        assert_eq!(client.len(), expected.len());
        for (word, (text, start, end)) in client.iter().zip(expected) {
            assert_eq!(word.text(), *text);
            assert!((word.start() - start).abs() < 0.0001);
            assert!((word.end() - end).abs() < 0.0001);
        }
    }

    #[test]
    fn wordless_window_keeps_provisional_revision_and_repetition() -> Result<(), String> {
        let mut session = script_session(
            vec![
                vec![],
                vec![],
                vec![],
                vec![],
                vec![scripted_word("Dob", 0.1, 0.3)?],
                vec![
                    scripted_word("Dobry", 0.1, 0.35)?,
                    scripted_word("day", 0.6, 0.8)?,
                ],
                vec![
                    scripted_word("Dobry", 0.1, 0.35)?,
                    scripted_word("day", 0.6, 0.8)?,
                    scripted_word("day", 1.0, 1.2)?,
                ],
            ],
            1.0,
        )?;
        let mut client = Vec::new();
        apply_patches(
            session.push(&ChannelAudio::new(vec![0.0; 32_000])?)?,
            &mut client,
        );
        assert_line(&client, &[]);
        apply_patches(
            session.push(&ChannelAudio::new(vec![0.0; 8_000])?)?,
            &mut client,
        );
        assert_line(&client, &[("Dob", 1.6, 1.8)]);
        apply_patches(
            session.push(&ChannelAudio::new(vec![0.0; 8_000])?)?,
            &mut client,
        );
        assert_line(&client, &[("Dobry", 1.6, 1.85), ("day", 2.1, 2.3)]);
        apply_patches(session.flush()?, &mut client);
        assert_line(
            &client,
            &[("Dobry", 1.6, 1.85), ("day", 2.1, 2.3), ("day", 2.5, 2.7)],
        );
        Ok(())
    }

    #[test]
    fn wordless_seam_resolved_before_first_word_does_not_cut_it() -> Result<(), String> {
        let mut session = script_session(
            vec![
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![scripted_word("first", 0.1, 0.3)?],
                vec![scripted_word("first", 0.1, 0.3)?],
            ],
            0.5,
        )?;
        let mut client = Vec::new();
        apply_patches(
            session.push(&ChannelAudio::new(vec![0.0; 40_000])?)?,
            &mut client,
        );
        assert_line(&client, &[]);
        apply_patches(
            session.push(&ChannelAudio::new(vec![0.0; 8_000])?)?,
            &mut client,
        );
        assert_line(&client, &[("first", 1.6, 1.8)]);
        apply_patches(session.flush()?, &mut client);
        assert_line(&client, &[("first", 1.6, 1.8)]);
        Ok(())
    }

    #[test]
    fn overlap_matching_keeps_committed_prefix_and_real_repetition() -> Result<(), String> {
        let prefix = || scripted_word("prefix", 0.1, 0.2);
        let mut session = script_session(
            vec![
                vec![prefix()?],
                vec![prefix()?],
                vec![prefix()?],
                vec![prefix()?, scripted_word("same", 1.6, 1.8)?],
                vec![
                    scripted_word("same", 0.1, 0.3)?,
                    scripted_word("same", 0.6, 0.8)?,
                ],
                vec![
                    scripted_word("same", 0.1, 0.3)?,
                    scripted_word("same", 0.6, 0.8)?,
                ],
                vec![
                    scripted_word("same", 0.1, 0.3)?,
                    scripted_word("same", 0.6, 0.8)?,
                ],
            ],
            1.0,
        )?;
        session.config = session
            .config
            .clone()
            .with_horizon_sec(0.5)?
            .with_lock_policy(crate::StreamLockPolicy::CommitStable)?;
        let mut client = Vec::new();
        for _ in 0..3 {
            apply_patches(
                session.push(&ChannelAudio::new(vec![0.0; 8_000])?)?,
                &mut client,
            );
            assert_line(&client, &[("prefix", 0.1, 0.2)]);
        }
        apply_patches(
            session.push(&ChannelAudio::new(vec![0.0; 8_000])?)?,
            &mut client,
        );
        assert_line(&client, &[("prefix", 0.1, 0.2), ("same", 1.6, 1.8)]);
        for _ in 0..2 {
            apply_patches(
                session.push(&ChannelAudio::new(vec![0.0; 8_000])?)?,
                &mut client,
            );
            assert_line(
                &client,
                &[("prefix", 0.1, 0.2), ("same", 1.6, 1.8), ("same", 2.1, 2.3)],
            );
        }
        apply_patches(session.flush()?, &mut client);
        assert_line(
            &client,
            &[("prefix", 0.1, 0.2), ("same", 1.6, 1.8), ("same", 2.1, 2.3)],
        );
        Ok(())
    }

    struct CandidateDecoder {
        calls: Arc<AtomicUsize>,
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
            FrameRate::new(8.0).expect("the fixed test frame rate is valid")
        }

        fn decode(&mut self, _features: FeatureMatrixView<'_>) -> Result<Decoded, String> {
            Err("the mismatch test must refuse before decoder execution".into())
        }
    }

    impl WindowDecoder for CandidateDecoder {
        fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
            gigaam_recognition::SilenceCapability::LegacyBlank
        }
        fn frame_rate(&self) -> FrameRate {
            FrameRate::new(8.0).expect("the fixed test frame rate is valid")
        }

        fn decode(&mut self, features: FeatureMatrixView<'_>) -> Result<Decoded, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let word =
                Word::new("candidate".into(), 0.0, 0.001).expect("the fixed test word is coherent");
            Decoded::new(
                vec![word],
                vec![false; features.frames()],
                features.frames(),
                0.0,
            )
        }
    }

    struct CancellingDetector {
        control: ExecutionControl,
        calls: Arc<AtomicUsize>,
    }

    struct NonFiniteDetector {
        probability: f32,
        calls: Arc<AtomicUsize>,
    }

    impl SpeechProbabilityDetector for NonFiniteDetector {
        fn probabilities(
            &mut self,
            audio: gigaam_audio::ChannelAudioView<'_>,
        ) -> Result<Vec<f32>, String> {
            if audio.is_empty() {
                return Err("test detector requires a nonempty borrowed waveform".into());
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(vec![self.probability])
        }
    }

    impl SpeechProbabilityDetector for CancellingDetector {
        fn probabilities(
            &mut self,
            audio: gigaam_audio::ChannelAudioView<'_>,
        ) -> Result<Vec<f32>, String> {
            if audio.is_empty() {
                return Err("test detector requires a nonempty borrowed waveform".into());
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.control.request_cancellation();
            Ok(vec![0.0])
        }
    }

    fn vad_config() -> StreamConfig {
        StreamConfig::timing_changes()
            .with_window_sec(0.001)
            .expect("test window duration is valid")
            .with_overlap_sec(0.0)
            .expect("test overlap duration is valid")
            .with_step_sec(0.001)
            .expect("test step duration is valid")
            .apply(
                StreamConfig::checked_default(
                    SampleRate::new(16_000).expect("the fixed VAD sample rate is positive"),
                )
                .expect("the default stream configuration is valid"),
            )
            .expect("test timing changes preserve a valid configuration")
            .with_endpoint_source(EndpointSource::Vad)
            .expect("the injected VAD endpoint source is valid")
            .with_vad_threshold(
                VadProbability::new(0.5).expect("the test VAD threshold is a probability"),
            )
            .expect("the typed VAD threshold preserves a valid configuration")
    }

    #[test]
    fn retained_silence_overflow_refuses_before_session_continuation_and_no_endpoint_keeps_it_unused()
    -> Result<(), String> {
        let rate = SampleRate::new(16)?;
        let continuation_calls = Arc::new(AtomicUsize::new(0));
        let configuration = StreamConfig::timing_changes()
            .with_keep_silence_sec(f32::MAX)?
            .apply(StreamConfig::checked_default(rate)?);
        let refused = configuration.and_then(|config| {
            continuation_calls.fetch_add(1, Ordering::SeqCst);
            StreamSession::new(StreamSetup {
                frontend: crate::test_support::frontend_at_sample_rate(rate.hertz()),
                decoder: CandidateDecoder {
                    calls: Arc::new(AtomicUsize::new(0)),
                },
                config,
                detector: EndpointDetector::<NonFiniteDetector>::Blank,
                control: ExecutionControl::without_deadline(),
            })
            .map(|_| ())
        });
        let error = match refused {
            Ok(()) => {
                return Err(
                    "overflowing retained silence must refuse before session continuation".into(),
                );
            }
            Err(error) => error,
        };
        assert!(error.contains("stream retained silence duration at 16 Hz"));
        assert_eq!(continuation_calls.load(Ordering::SeqCst), 0);

        let config = StreamConfig::timing_changes()
            .with_window_sec(1.0)?
            .with_overlap_sec(0.0)?
            .with_step_sec(0.5)?
            .with_keep_silence_sec(0.25)?
            .apply(StreamConfig::checked_default(rate)?)?;
        let decoder_calls = Arc::new(AtomicUsize::new(0));
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(rate.hertz()),
            decoder: CandidateDecoder {
                calls: Arc::clone(&decoder_calls),
            },
            config,
            detector: EndpointDetector::<NonFiniteDetector>::Blank,
            control: ExecutionControl::without_deadline(),
        })?;
        let input = ChannelAudio::new(vec![0.0; 8])?;
        let advancing = session.push(&input)?;
        assert!(
            advancing
                .iter()
                .all(|event| !matches!(event, StreamEvent::Final(_))),
            "a successful non-endpoint advance must not consume retained silence"
        );
        let terminal = session.flush()?;
        assert!(
            terminal
                .iter()
                .any(|event| matches!(event, StreamEvent::Final(_))),
            "the terminal flush must preserve the normal finalization behavior"
        );
        assert_eq!(decoder_calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    fn bound_stream_rate_mismatch_refuses_before_decoder_capability_work() {
        let frame_rate_calls = Arc::new(AtomicUsize::new(0));
        let result = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend(),
            decoder: FrameRateProbe {
                frame_rate_calls: Arc::clone(&frame_rate_calls),
            },
            config: StreamConfig::checked_default(
                SampleRate::new(8).expect("test sample rate is positive"),
            )
            .expect("the bound mismatched stream configuration is otherwise valid"),
            detector: EndpointDetector::<NonFiniteDetector>::Blank,
            control: ExecutionControl::without_deadline(),
        });
        let error = match result {
            Ok(_) => panic!("a mismatched bound stream rate must refuse"),
            Err(error) => error,
        };
        assert!(error.contains("stream configuration sample rate 8 Hz"));
        assert_eq!(frame_rate_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn detector_cancellation_commits_no_stream_candidate_or_successor() {
        let control = ExecutionControl::for_request();
        let decoder_calls = Arc::new(AtomicUsize::new(0));
        let detector_calls = Arc::new(AtomicUsize::new(0));
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(16_000),
            decoder: CandidateDecoder {
                calls: Arc::clone(&decoder_calls),
            },
            config: vad_config(),
            detector: EndpointDetector::Vad(CancellingDetector {
                control: control.clone(),
                calls: Arc::clone(&detector_calls),
            }),
            control: control.clone(),
        })
        .expect("the test VAD session is valid");
        let input = ChannelAudio::new(vec![0.0; 16])
            .expect("the test input contains finite model-rate samples");

        assert!(session.push(&input).is_err());
        assert_eq!(decoder_calls.load(Ordering::SeqCst), 1);
        assert_eq!(detector_calls.load(Ordering::SeqCst), 1);
        assert_eq!(session.decodes(), 0);
        assert!(session.committed().is_empty());
        assert!(session.transcript().is_empty());
        assert!(
            session
                .snapshot(0)
                .expect("a cancelled candidate still yields a public empty snapshot")
                .words()
                .is_empty()
        );

        assert!(session.flush().is_err());
        assert_eq!(decoder_calls.load(Ordering::SeqCst), 1);
        assert_eq!(detector_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn stream_refuses_nonfinite_vad_probabilities_before_committing_a_candidate() {
        for (name, probability) in [
            ("NaN", f32::NAN),
            ("positive infinity", f32::INFINITY),
            ("negative infinity", f32::NEG_INFINITY),
        ] {
            let control = ExecutionControl::for_request();
            let decoder_calls = Arc::new(AtomicUsize::new(0));
            let detector_calls = Arc::new(AtomicUsize::new(0));
            let mut session = StreamSession::new(StreamSetup {
                frontend: crate::test_support::frontend_at_sample_rate(16_000),
                decoder: CandidateDecoder {
                    calls: Arc::clone(&decoder_calls),
                },
                config: vad_config(),
                detector: EndpointDetector::Vad(NonFiniteDetector {
                    probability,
                    calls: Arc::clone(&detector_calls),
                }),
                control,
            })
            .expect("the test VAD session is valid");
            let input = ChannelAudio::new(vec![0.0; 16])
                .expect("the test input contains finite model-rate samples");

            assert!(
                session.push(&input).is_err(),
                "{name} VAD output must refuse the stream candidate"
            );
            assert_eq!(decoder_calls.load(Ordering::SeqCst), 1);
            assert_eq!(detector_calls.load(Ordering::SeqCst), 1);
            assert_eq!(session.decodes(), 0);
            assert!(session.committed().is_empty());
            assert!(session.transcript().is_empty());
        }
    }
}

#[cfg(test)]
mod acoustic_stream_tests {
    use super::{EndpointDetector, StreamSession, StreamSetup};
    use crate::{EndpointRules, EndpointSource, StreamConfig, StreamEvent};
    use gigaam_audio::{ChannelAudio, ChannelAudioView, FeatureMatrixView, SampleRate};
    use gigaam_recognition::{
        Decoded, ExecutionControl, FrameRate, SilenceCapability, SpeechProbabilityDetector,
        WindowDecoder, Word,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct Decoder {
        capability: SilenceCapability,
        calls: Arc<AtomicUsize>,
    }
    impl WindowDecoder for Decoder {
        fn silence_capability(&self) -> SilenceCapability {
            self.capability
        }
        fn frame_rate(&self) -> FrameRate {
            FrameRate::new(25.0).expect("valid rate")
        }
        fn decode(&mut self, features: FeatureMatrixView<'_>) -> Result<Decoded, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Decoded::new(
                vec![Word::new("speech".into(), 0.0, 0.01)?],
                vec![true; features.frames()],
                features.frames(),
                0.0,
            )
        }
    }
    struct Wave;
    impl SpeechProbabilityDetector for Wave {
        fn probabilities(&mut self, audio: ChannelAudioView<'_>) -> Result<Vec<f32>, String> {
            Ok(audio
                .samples()
                .chunks(512)
                .map(|chunk| {
                    if chunk.iter().any(|v| *v > 0.5) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect())
        }
    }
    fn config(source: EndpointSource) -> Result<StreamConfig, String> {
        StreamConfig::timing_changes()
            .with_window_sec(0.128)?
            .with_overlap_sec(0.032)?
            .with_step_sec(0.032)?
            .with_keep_silence_sec(0.0)?
            .apply(StreamConfig::checked_default(SampleRate::new(16_000)?)?)?
            .with_endpoint_source(source)?
            .with_rules(EndpointRules::new(0.320, 0.320)?)
    }
    #[test]
    fn acoustic_skip_preserves_context_and_flush_decodes() -> Result<(), String> {
        use crate::{SilenceSkipPolicy, VadProbability};
        let calls = Arc::new(AtomicUsize::new(0));
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(16_000),
            decoder: Decoder {
                capability: SilenceCapability::TokenAbsence,
                calls: Arc::clone(&calls),
            },
            config: config(EndpointSource::Manual)?.with_silence_skip(
                SilenceSkipPolicy::AcousticWindow {
                    threshold: VadProbability::new(0.5)?,
                },
            )?,
            detector: EndpointDetector::ManualWithVad(Wave),
            control: ExecutionControl::without_deadline(),
        })?;
        let events = session.push(&ChannelAudio::new(vec![0.0; 4096])?)?;
        assert!(events.is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(session.buffer_start_sample, 3072);
        assert_eq!(session.buffer.len(), 1024);
        assert_eq!(session.processed_samples, 1024);
        assert_eq!(session.real_full_frames, 0);
        assert!((session.now() - 0.256).abs() < 1e-6);
        session.flush()?;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(session.flush()?.is_empty());
        Ok(())
    }

    #[test]
    fn skip_threshold_equality_and_pending_words_require_decode() -> Result<(), String> {
        use crate::{SilenceSkipPolicy, VadProbability};
        struct EqualThenQuiet(usize);
        impl SpeechProbabilityDetector for EqualThenQuiet {
            fn probabilities(&mut self, audio: ChannelAudioView<'_>) -> Result<Vec<f32>, String> {
                let probability = if self.0 == 0 { 0.5 } else { 0.0 };
                self.0 += 1;
                Ok(vec![probability; audio.samples().len().div_ceil(512)])
            }
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(16_000),
            decoder: Decoder {
                capability: SilenceCapability::TokenAbsence,
                calls: Arc::clone(&calls),
            },
            config: config(EndpointSource::Manual)?.with_silence_skip(
                SilenceSkipPolicy::AcousticWindow {
                    threshold: VadProbability::new(0.5)?,
                },
            )?,
            detector: EndpointDetector::ManualWithVad(EqualThenQuiet(0)),
            control: ExecutionControl::without_deadline(),
        })?;
        session.push(&ChannelAudio::new(vec![0.0; 512])?)?;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(!session.current.is_empty());
        session.push(&ChannelAudio::new(vec![0.0; 512])?)?;
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    fn speech_on_either_observation_edge_requires_recognition() -> Result<(), String> {
        use crate::{SilenceSkipPolicy, VadProbability};
        for index in [0, 511] {
            let calls = Arc::new(AtomicUsize::new(0));
            let mut session = StreamSession::new(StreamSetup {
                frontend: crate::test_support::frontend_at_sample_rate(16_000),
                decoder: Decoder {
                    capability: SilenceCapability::TokenAbsence,
                    calls: Arc::clone(&calls),
                },
                config: config(EndpointSource::Manual)?.with_silence_skip(
                    SilenceSkipPolicy::AcousticWindow {
                        threshold: VadProbability::new(0.5)?,
                    },
                )?,
                detector: EndpointDetector::ManualWithVad(Wave),
                control: ExecutionControl::without_deadline(),
            })?;
            let mut samples = vec![0.0; 512];
            samples[index] = 1.0;
            session.push(&ChannelAudio::new(samples)?)?;
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        }
        Ok(())
    }

    #[test]
    fn empty_seam_does_not_prevent_a_silent_skip() -> Result<(), String> {
        use crate::{SilenceSkipPolicy, VadProbability};
        let calls = Arc::new(AtomicUsize::new(0));
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(16_000),
            decoder: Decoder {
                capability: SilenceCapability::TokenAbsence,
                calls: Arc::clone(&calls),
            },
            config: config(EndpointSource::Manual)?.with_silence_skip(
                SilenceSkipPolicy::AcousticWindow {
                    threshold: VadProbability::new(0.5)?,
                },
            )?,
            detector: EndpointDetector::ManualWithVad(Wave),
            control: ExecutionControl::without_deadline(),
        })?;
        session.previous = Some(crate::stitch::WindowWords::new(
            crate::stitch::Window::new(0.0, 0.01)?,
            vec![],
        ));
        session.push(&ChannelAudio::new(vec![0.0; 512])?)?;
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(session.previous.is_none());
        Ok(())
    }

    #[test]
    fn vad_skip_reuses_one_observation_and_recognizes_returning_speech() -> Result<(), String> {
        use crate::{SilenceSkipPolicy, VadProbability};
        struct CountingVad(Arc<AtomicUsize>);
        impl SpeechProbabilityDetector for CountingVad {
            fn probabilities(&mut self, audio: ChannelAudioView<'_>) -> Result<Vec<f32>, String> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(audio
                    .samples()
                    .chunks(512)
                    .map(|chunk| {
                        if chunk.iter().any(|sample| *sample > 0.5) {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect())
            }
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let vad_calls = Arc::new(AtomicUsize::new(0));
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(16_000),
            decoder: Decoder {
                capability: SilenceCapability::TokenAbsence,
                calls: Arc::clone(&calls),
            },
            config: config(EndpointSource::Vad)?.with_silence_skip(
                SilenceSkipPolicy::AcousticWindow {
                    threshold: VadProbability::new(0.5)?,
                },
            )?,
            detector: EndpointDetector::Vad(CountingVad(Arc::clone(&vad_calls))),
            control: ExecutionControl::without_deadline(),
        })?;
        session.push(&ChannelAudio::new(vec![0.0; 512])?)?;
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        session.push(&ChannelAudio::new(vec![1.0; 512])?)?;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(vad_calls.load(Ordering::SeqCst), 2);
        assert_eq!(session.buffer_start_sample, 0);
        assert_eq!(session.decoded_samples, 1024);
        assert!(!session.current.is_empty());
        Ok(())
    }

    #[test]
    fn cancellation_inside_skip_observation_keeps_accepted_state() -> Result<(), String> {
        use crate::{SilenceSkipPolicy, VadProbability};
        struct Cancelling(ExecutionControl);
        impl SpeechProbabilityDetector for Cancelling {
            fn probabilities(&mut self, audio: ChannelAudioView<'_>) -> Result<Vec<f32>, String> {
                self.0.request_cancellation();
                Ok(vec![0.0; audio.samples().len().div_ceil(512)])
            }
        }
        let control = ExecutionControl::for_request();
        let calls = Arc::new(AtomicUsize::new(0));
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(16_000),
            decoder: Decoder {
                capability: SilenceCapability::TokenAbsence,
                calls: Arc::clone(&calls),
            },
            config: config(EndpointSource::Vad)?.with_silence_skip(
                SilenceSkipPolicy::AcousticWindow {
                    threshold: VadProbability::new(0.5)?,
                },
            )?,
            detector: EndpointDetector::Vad(Cancelling(control.clone())),
            control,
        })?;
        assert!(session.push(&ChannelAudio::new(vec![0.0; 512])?).is_err());
        assert_eq!(session.buffer_start_sample, 0);
        assert_eq!(session.processed_samples, 0);
        assert_eq!(
            session.acoustic,
            crate::endpoint::AcousticEndpointState::default()
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[test]
    fn invalid_skip_observation_leaves_tick_unaccepted() -> Result<(), String> {
        use crate::{SilenceSkipPolicy, VadProbability};
        struct Invalid;
        impl SpeechProbabilityDetector for Invalid {
            fn probabilities(&mut self, _: ChannelAudioView<'_>) -> Result<Vec<f32>, String> {
                Ok(vec![f32::NAN])
            }
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(16_000),
            decoder: Decoder {
                capability: SilenceCapability::TokenAbsence,
                calls: Arc::clone(&calls),
            },
            config: config(EndpointSource::Manual)?.with_silence_skip(
                SilenceSkipPolicy::AcousticWindow {
                    threshold: VadProbability::new(0.5)?,
                },
            )?,
            detector: EndpointDetector::ManualWithVad(Invalid),
            control: ExecutionControl::without_deadline(),
        })?;
        assert!(session.push(&ChannelAudio::new(vec![0.0; 512])?).is_err());
        assert_eq!(session.buffer_start_sample, 0);
        assert_eq!(session.processed_samples, 0);
        assert_eq!(session.decoded_samples, 0);
        assert_eq!(
            session.acoustic,
            crate::endpoint::AcousticEndpointState::default()
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[test]
    fn stream_warmup_and_flush_deliver_the_request_control() -> Result<(), String> {
        struct ContextDecoder {
            control: ExecutionControl,
            calls: Arc<AtomicUsize>,
        }
        impl WindowDecoder for ContextDecoder {
            fn silence_capability(&self) -> SilenceCapability {
                SilenceCapability::LegacyBlank
            }
            fn frame_rate(&self) -> FrameRate {
                FrameRate::new(25.0).expect("valid rate")
            }
            fn decode(&mut self, _: FeatureMatrixView<'_>) -> Result<Decoded, String> {
                Err("legacy path used".into())
            }
            fn decode_in_context(
                &mut self,
                features: FeatureMatrixView<'_>,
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
            let mut session = StreamSession::new(StreamSetup {
                frontend: crate::test_support::frontend_at_sample_rate(16_000),
                decoder: ContextDecoder {
                    control: control.clone(),
                    calls: Arc::clone(&calls),
                },
                config: config(EndpointSource::Manual)?,
                detector: EndpointDetector::<Wave>::Manual,
                control,
            })?;
            let result = if warmup {
                session.warmup()
            } else {
                session.push(&ChannelAudio::new(vec![0.1; 256])?)?;
                session.flush().map(|_| ())
            };
            assert!(result.is_err());
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        }
        Ok(())
    }

    #[test]
    fn incompatible_blank_refuses_before_decoder_calls() -> Result<(), String> {
        for capability in [SilenceCapability::Unknown, SilenceCapability::TokenAbsence] {
            let calls = Arc::new(AtomicUsize::new(0));
            assert!(
                StreamSession::new(StreamSetup {
                    frontend: crate::test_support::frontend_at_sample_rate(16_000),
                    decoder: Decoder {
                        capability,
                        calls: Arc::clone(&calls)
                    },
                    config: config(EndpointSource::Blank)?,
                    detector: EndpointDetector::<Wave>::Blank,
                    control: ExecutionControl::without_deadline()
                })
                .is_err()
            );
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }
        Ok(())
    }
    #[test]
    fn acoustic_turn_crosses_windows_and_manual_flush_commits() -> Result<(), String> {
        for capability in [SilenceCapability::Unknown, SilenceCapability::TokenAbsence] {
            let mut session = StreamSession::new(StreamSetup {
                frontend: crate::test_support::frontend_at_sample_rate(16_000),
                decoder: Decoder {
                    capability,
                    calls: Arc::new(AtomicUsize::new(0)),
                },
                config: config(EndpointSource::Vad)?,
                detector: EndpointDetector::Vad(Wave),
                control: ExecutionControl::without_deadline(),
            })?;
            let events = session.push(&ChannelAudio::new(vec![1.0; 4096])?)?;
            assert!(!events.iter().any(
                |e| matches!(e, StreamEvent::Final(f) if f.reason() == crate::FinalReason::Endpoint)
            ));
            session.push(&ChannelAudio::new(vec![0.0; 5632])?)?;
            assert_eq!(session.buffer_start_sample, 9216);
            assert_eq!(session.buffer.len(), 512);
        }
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(16_000),
            decoder: Decoder {
                capability: SilenceCapability::TokenAbsence,
                calls: Arc::new(AtomicUsize::new(0)),
            },
            config: config(EndpointSource::Manual)?,
            detector: EndpointDetector::<Wave>::Manual,
            control: ExecutionControl::without_deadline(),
        })?;
        session.push(&ChannelAudio::new(vec![0.0; 4096])?)?;
        session.flush()?;
        assert!(session.buffer.is_empty());
        assert_eq!(session.final_sent, session.committed.len());
        assert!(!session.committed.is_empty());
        assert!(session.flush()?.is_empty());
        Ok(())
    }
    struct CancelsSecond {
        control: ExecutionControl,
        calls: usize,
    }
    impl SpeechProbabilityDetector for CancelsSecond {
        fn probabilities(&mut self, audio: ChannelAudioView<'_>) -> Result<Vec<f32>, String> {
            self.calls += 1;
            if self.calls == 2 {
                self.control.request_cancellation();
            }
            Ok(vec![1.0; audio.samples().len().div_ceil(512)])
        }
    }

    #[test]
    fn cancellation_during_nonlegacy_vad_preserves_accepted_candidate_state() -> Result<(), String>
    {
        for capability in [SilenceCapability::Unknown, SilenceCapability::TokenAbsence] {
            let control = ExecutionControl::without_deadline();
            let mut session = StreamSession::new(StreamSetup {
                frontend: crate::test_support::frontend_at_sample_rate(16_000),
                decoder: Decoder {
                    capability,
                    calls: Arc::new(AtomicUsize::new(0)),
                },
                config: config(EndpointSource::Vad)?,
                detector: EndpointDetector::Vad(CancelsSecond {
                    control: control.clone(),
                    calls: 0,
                }),
                control,
            })?;
            session.push(&ChannelAudio::new(vec![1.0; 512])?)?;
            let acoustic = session.acoustic;
            let decodes = session.decodes;
            let decode_seconds = session.decode_seconds;
            let encoder_seconds = session.encoder_seconds;
            let words = session.current.clone();
            let transcript = session.transcript().to_vec();
            assert!(session.push(&ChannelAudio::new(vec![1.0; 512])?).is_err());
            assert_eq!(session.acoustic, acoustic);
            assert_eq!(session.decodes, decodes);
            assert_eq!(session.decode_seconds, decode_seconds);
            assert_eq!(session.encoder_seconds, encoder_seconds);
            assert_eq!(session.current, words);
            assert_eq!(session.transcript(), transcript);
        }
        Ok(())
    }

    #[test]
    fn retained_silence_does_not_retrigger_after_acoustic_endpoint() -> Result<(), String> {
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(16_000),
            decoder: Decoder {
                capability: SilenceCapability::TokenAbsence,
                calls: Arc::new(AtomicUsize::new(0)),
            },
            config: StreamConfig::timing_changes()
                .with_keep_silence_sec(0.064)?
                .apply(config(EndpointSource::Vad)?)?,
            detector: EndpointDetector::Vad(Wave),
            control: ExecutionControl::without_deadline(),
        })?;
        session.push(&ChannelAudio::new(vec![1.0; 4096])?)?;
        session.push(&ChannelAudio::new(vec![0.0; 5120])?)?;
        assert_eq!(session.buffer_start_sample, 8192);
        assert_eq!(session.buffer.len(), 1024);
        let events = session.push(&ChannelAudio::new(vec![0.0; 512])?)?;
        assert!(!events.iter().any(|event| matches!(event, StreamEvent::Final(final_event) if final_event.reason() == crate::FinalReason::Endpoint)));
        assert_eq!(session.buffer_start_sample, 8192);
        assert_eq!(session.buffer.len(), 1536);
        Ok(())
    }
    struct Wordless;
    impl WindowDecoder for Wordless {
        fn silence_capability(&self) -> SilenceCapability {
            SilenceCapability::TokenAbsence
        }
        fn frame_rate(&self) -> FrameRate {
            FrameRate::new(25.0).expect("valid rate")
        }
        fn decode(&mut self, features: FeatureMatrixView<'_>) -> Result<Decoded, String> {
            Decoded::new(
                Vec::new(),
                vec![true; features.frames()],
                features.frames(),
                0.0,
            )
        }
    }

    #[test]
    fn empty_buffer_flush_commits_zero_overlap_seam_once() -> Result<(), String> {
        for (capability, source) in [
            (SilenceCapability::LegacyBlank, EndpointSource::Manual),
            (SilenceCapability::TokenAbsence, EndpointSource::Manual),
            (SilenceCapability::TokenAbsence, EndpointSource::Vad),
        ] {
            let mut session = StreamSession::new(StreamSetup {
                frontend: crate::test_support::frontend_at_sample_rate(16_000),
                decoder: Decoder {
                    capability,
                    calls: Arc::new(AtomicUsize::new(0)),
                },
                config: StreamConfig::timing_changes()
                    .with_overlap_sec(0.0)?
                    .apply(config(source)?)?,
                detector: if source == EndpointSource::Vad {
                    EndpointDetector::Vad(Wave)
                } else {
                    EndpointDetector::Manual
                },
                control: ExecutionControl::without_deadline(),
            })?;
            let full = session.full_samples;
            session.push(&ChannelAudio::new(vec![1.0; full])?)?;
            assert!(session.buffer.is_empty());
            assert!(session.previous.is_some());
            let clock = session.buffer_start_sample;
            let events = session.flush()?;
            assert!(events.iter().any(|event| matches!(event, StreamEvent::Final(final_event) if final_event.reason() == crate::FinalReason::ForcedOrLocked)));
            assert!(session.previous.is_none());
            assert_eq!(session.buffer_start_sample, clock);
            assert!(session.flush()?.is_empty());
        }
        Ok(())
    }

    #[test]
    fn wordless_acoustic_speech_survives_rollovers_and_closes_without_final() -> Result<(), String>
    {
        let mut session = StreamSession::new(StreamSetup {
            frontend: crate::test_support::frontend_at_sample_rate(16_000),
            decoder: Wordless,
            config: config(EndpointSource::Vad)?.with_rules(EndpointRules::new(0.320, 0.128)?)?,
            detector: EndpointDetector::Vad(Wave),
            control: ExecutionControl::without_deadline(),
        })?;
        // A 2048-sample window with 512 samples of overlap drops 1536 per rollover.
        // 8192 voiced samples therefore cause five rollovers, leaving 512 samples.
        let events = session.push(&ChannelAudio::new(vec![1.0; 8192])?)?;
        assert_eq!(session.buffer_start_sample, 7680);
        assert_eq!(session.buffer.len(), 512);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, StreamEvent::Final(_)))
        );
        // 2560 silent samples exceed the no-speech rule, but not the after-speech rule.
        // One normal rollover has occurred, retaining the still-open acoustic turn.
        let events = session.push(&ChannelAudio::new(vec![0.0; 2560])?)?;
        assert_eq!(session.buffer_start_sample, 9216);
        assert_eq!(session.buffer.len(), 1536);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, StreamEvent::Final(_)))
        );
        // At 5120 silent samples the after-speech rule closes and drops the buffer.
        let events = session.push(&ChannelAudio::new(vec![0.0; 2560])?)?;
        assert!(session.buffer.is_empty());
        assert_eq!(session.buffer_start_sample, 13_312);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, StreamEvent::Final(_)))
        );
        assert!(session.transcript().is_empty());
        Ok(())
    }
}
