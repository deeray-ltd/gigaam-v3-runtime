// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.

//! Versioned window-evidence file writer for `transcribe --evidence`.
//!
//! Plain UTF-8 text, ASCII content only, one line per record, fields separated by single
//! spaces: an `evidence v1` line, a `model` line, an `audio` line, then one
//! `window`/`labels`/`mask`/`tokens`/`words`/`end` block per successfully decoded window. Token
//! ids are written as bare integers; SentencePiece vocabulary text never crosses this boundary.
//! The `words` line carries the same token-index spans the decoder's own word rule produced, one
//! `first-last` pair per word in word order, both ends inclusive indices into that window's
//! `tokens` line; a window with no words writes `words` with no pairs after it. Transcription
//! never writes files or reads the environment; this module is the CLI's own process-boundary
//! adapter around the crate's typed `WindowEvidenceObserver` port.
//! Explicit v2 also records physical channels and sample crop origins, applied VAD policy,
//! and successful selected-channel coverage including zero-window channels. Its closing
//! record is structural evidence, not an atomic publication or durability guarantee.

use crate::grammar::EvidenceVersion;
use gigaam_recognition::{Token, vad::VAD_SR};
use gigaam_transcription::{
    BatchChannelSelection, DuplicateClassification, VadPolicyConfig, WindowEvidence,
    WindowEvidenceObserver, WindowKind,
};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;

/// Extracts one path's final component as a validated evidence-file field: non-empty, ASCII, and free of
/// whitespace, since the format splits fields on single spaces.
pub(crate) fn evidence_token(path: &Path, field: &str) -> Result<String, String> {
    let name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or_else(|| {
            format!(
                "--evidence {field}: {} has no representable name",
                path.display()
            )
        })?;
    if !name.bytes().all(|byte| byte.is_ascii_graphic()) {
        return Err(format!(
            "--evidence {field}: name {name:?} must be non-empty ASCII with no whitespace"
        ));
    }
    Ok(name.to_owned())
}

/// Named inputs for the one-time `model` header line.
pub(crate) struct EvidenceModelHeader<'a> {
    pub(crate) model_id: &'a str,
    pub(crate) frames_per_sec: f32,
    pub(crate) blank: usize,
    pub(crate) vocab_size: usize,
    pub(crate) space: Option<usize>,
    pub(crate) subsampling: usize,
}

/// Named inputs for the one-time `audio` header line.
pub(crate) struct EvidenceAudioHeader<'a> {
    pub(crate) audio_name: &'a str,
    pub(crate) sample_rate: u32,
    pub(crate) samples: usize,
    pub(crate) total_seconds: f32,
}

/// One decoded window's fields in the exact order the `window`/`labels`/`mask`/`tokens` lines
/// need them. Decoupled from `WindowEvidence` so the wire format can be exercised with literal
/// values in a test, without depending on transcription's internal construction path.
struct WindowRecord<'a> {
    channel: Option<usize>,
    frontend_origin_sample: usize,
    index: usize,
    kind: WindowKind,
    start_sec: f32,
    end_sec: f32,
    first_sample: usize,
    first_feature_frame: usize,
    feature_frames: usize,
    residue: usize,
    origin: usize,
    output_frames: usize,
    keep_until_sec: f32,
    label_kind: gigaam_recognition::FrameLabelKind,
    labels: &'a [usize],
    mask: &'a [bool],
    tokens: &'a [Token],
    word_spans: &'a [(usize, usize)],
}

/// A file-writing observer that formats each successfully decoded window in the selected schema.
/// Window writes are best-effort while transcription runs, matching the infallible observer
/// port; `finish` reports the first write failure, if any, and flushes the file.
pub(crate) struct EvidenceWriter {
    writer: Mutex<BufWriter<File>>,
    failure: Mutex<Option<String>>,
    version: EvidenceVersion,
    label_kind: gigaam_recognition::FrameLabelKind,
    emitted_windows: Mutex<BTreeMap<usize, usize>>,
}

#[derive(Clone, Copy)]
pub(crate) enum EvidenceDecoding<'a> {
    Builtin(gigaam_recognition::DecodingMode),
    Registered(&'a gigaam_recognition::strategy::StrategyDescriptor),
}

fn selection(
    version: EvidenceVersion,
    decoding: EvidenceDecoding<'_>,
) -> Result<(gigaam_recognition::FrameLabelKind, String), String> {
    use gigaam_recognition::{DecodingMode, FrameLabelKind, SilenceCapability};
    let (legacy, labels, silence) = match decoding {
        EvidenceDecoding::Builtin(mode) => (
            Some(mode),
            Some(match mode {
                DecodingMode::Greedy => FrameLabelKind::GreedyArgmax,
                DecodingMode::Beam { .. } => FrameLabelKind::CtcRepresentativePath,
            }),
            Some(match mode {
                DecodingMode::Greedy => SilenceCapability::LegacyBlank,
                DecodingMode::Beam { .. } => SilenceCapability::RepresentativeAlignment,
            }),
        ),
        EvidenceDecoding::Registered(descriptor) => {
            if descriptor.family() != gigaam_model_package::ModelFamily::Ctc {
                return Err("evidence requires CTC frame labels".into());
            }
            let caps = descriptor.capabilities();
            (descriptor.legacy_mode(), caps.labels, caps.silence)
        }
    };
    let labels = labels.ok_or("evidence requires CTC frame labels")?;
    let required_silence = match labels {
        FrameLabelKind::GreedyArgmax => SilenceCapability::LegacyBlank,
        FrameLabelKind::CtcRepresentativePath => SilenceCapability::RepresentativeAlignment,
    };
    if silence != Some(required_silence) {
        return Err("evidence requires a compatible silence mask".into());
    }
    let mut line = String::new();
    if version != EvidenceVersion::V4 {
        match (legacy, labels, version) {
            (Some(DecodingMode::Greedy), FrameLabelKind::GreedyArgmax, _) => {
                if version == EvidenceVersion::V3 {
                    line.push_str("decoding ctc-greedy width none\n");
                }
            }
            (
                Some(DecodingMode::Beam { width }),
                FrameLabelKind::CtcRepresentativePath,
                EvidenceVersion::V3,
            ) => {
                line = format!("decoding ctc-prefix-beam width {width}\n");
            }
            _ => return Err(
                "unsupported legacy evidence selection; registered strategies require version 4"
                    .into(),
            ),
        }
    } else {
        let (id, parameters) = match decoding {
            EvidenceDecoding::Registered(descriptor) => {
                (descriptor.id().to_owned(), descriptor.parameters().clone())
            }
            EvidenceDecoding::Builtin(DecodingMode::Greedy) => ("greedy".into(), BTreeMap::new()),
            EvidenceDecoding::Builtin(DecodingMode::Beam { width }) => (
                "beam".into(),
                BTreeMap::from([("width".into(), width.to_string())]),
            ),
        };
        line = format!(
            "decoding family ctc id {} parameters {}\n",
            encoded(&id),
            parameters.len()
        );
        for (key, value) in parameters {
            line.push_str(&format!(
                "decoding_parameter key {} value {}\n",
                encoded(&key),
                encoded(&value)
            ));
        }
    }
    Ok((labels, line))
}

fn encoded(value: &str) -> String {
    use std::fmt::Write as _;
    let mut output = format!("{}:", value.len());
    for byte in value.bytes() {
        let _ = write!(output, "{byte:02x}");
    }
    output
}

impl EvidenceWriter {
    pub(crate) fn preflight(
        version: EvidenceVersion,
        decoding: EvidenceDecoding<'_>,
    ) -> Result<(), String> {
        selection(version, decoding).map(|_| ())
    }

    /// Creates the evidence file only after validating the complete selection header.
    pub(crate) fn create(
        path: &Path,
        header: EvidenceModelHeader<'_>,
        version: EvidenceVersion,
        decoding: EvidenceDecoding<'_>,
    ) -> Result<Self, String> {
        let (label_kind, line) = selection(version, decoding)?;
        let file = File::create(path)
            .map_err(|error| format!("--evidence {}: {error}", path.display()))?;
        let mut writer = BufWriter::new(file);
        write_model_header(&mut writer, &header, version)
            .and_then(|_| writer.write_all(line.as_bytes()))
            .map_err(|error| format!("--evidence {}: {error}", path.display()))?;
        Ok(Self {
            writer: Mutex::new(writer),
            failure: Mutex::new(None),
            version,
            label_kind,
            emitted_windows: Mutex::new(BTreeMap::new()),
        })
    }

    /// Writes the one-time `audio` header line once the resampled input's properties are known.
    pub(crate) fn write_audio_header(&self, header: EvidenceAudioHeader<'_>) -> Result<(), String> {
        let mut writer = self
            .writer
            .lock()
            .expect("evidence writer lock must not be poisoned");
        write_audio_header_line(&mut *writer, &header).map_err(|error| error.to_string())
    }

    pub(crate) fn write_vad_policy(&self, policy: Option<VadPolicyConfig>) -> Result<(), String> {
        if self.version == EvidenceVersion::V1 {
            return Ok(());
        }
        let mut writer = self
            .writer
            .lock()
            .expect("evidence writer lock must not be poisoned");
        write_vad_policy_line(&mut *writer, policy)
            .map_err(|error| format!("--evidence write: {error}"))
    }

    /// Flushes the file and returns the first window-write failure observed during decoding, if
    /// any occurred.
    pub(crate) fn finish(&self, result: &BatchChannelSelection) -> Result<(), String> {
        if let Some(failure) = self
            .failure
            .lock()
            .expect("evidence failure lock must not be poisoned")
            .clone()
        {
            return Err(format!("--evidence write: {failure}"));
        }
        let mut writer = self
            .writer
            .lock()
            .expect("evidence writer lock must not be poisoned");
        match self.version {
            EvidenceVersion::V1 => writer.flush(),
            EvidenceVersion::V2 | EvidenceVersion::V3 | EvidenceVersion::V4 => {
                let selected = result
                    .selection()
                    .channels()
                    .iter()
                    .map(|channel| channel.index())
                    .collect::<Vec<_>>();
                let counts = self
                    .emitted_windows
                    .lock()
                    .expect("evidence count lock must not be poisoned");
                write_completion(
                    &mut *writer,
                    &Coverage {
                        source_channels: result.source_channels().get(),
                        selected: &selected,
                        duplicate: result.duplicate(),
                        emitted_windows: &counts,
                    },
                )
            }
        }
        .map_err(|error| format!("--evidence write: {error}"))
    }

    fn record_failure(&self, error: String) {
        let mut failure = self
            .failure
            .lock()
            .expect("evidence failure lock must not be poisoned");
        if failure.is_none() {
            *failure = Some(error);
        }
    }
}

impl WindowEvidenceObserver for EvidenceWriter {
    fn observe(&self, observation: WindowEvidence) {
        let record = WindowRecord {
            channel: observation.channel().map(|channel| channel.index()),
            frontend_origin_sample: observation.frontend_origin_sample(),
            index: observation.index(),
            kind: observation.kind(),
            start_sec: observation.start_sec(),
            end_sec: observation.end_sec(),
            first_sample: observation.first_sample(),
            first_feature_frame: observation.first_feature_frame(),
            feature_frames: observation.feature_frames(),
            residue: observation.residue(),
            origin: observation.origin(),
            output_frames: observation.output_frames(),
            keep_until_sec: observation.keep_until_sec(),
            label_kind: observation.frame_labels().kind(),
            labels: observation.frame_labels().values(),
            mask: observation.mask(),
            tokens: observation.tokens(),
            word_spans: observation.word_spans(),
        };
        let mut writer = self
            .writer
            .lock()
            .expect("evidence writer lock must not be poisoned");
        if let Err(error) =
            write_window_checked(&mut *writer, &record, self.version, self.label_kind)
        {
            drop(writer);
            self.record_failure(error.to_string());
            return;
        }
        if self.version != EvidenceVersion::V1 {
            let channel = record
                .channel
                .expect("v2 window serialization validates physical identity");
            let mut counts = self
                .emitted_windows
                .lock()
                .expect("evidence count lock must not be poisoned");
            let count = counts.entry(channel).or_insert(0);
            match count.checked_add(1) {
                Some(next) => *count = next,
                None => self.record_failure("emitted window count overflows".into()),
            }
        }
    }
}

#[cfg(test)]
fn write_decoding_line(
    writer: &mut dyn Write,
    mode: gigaam_recognition::DecodingMode,
) -> io::Result<()> {
    match mode {
        gigaam_recognition::DecodingMode::Greedy => {
            writeln!(writer, "decoding ctc-greedy width none")
        }
        gigaam_recognition::DecodingMode::Beam { width } => {
            writeln!(writer, "decoding ctc-prefix-beam width {width}")
        }
    }
}

fn write_model_header(
    writer: &mut dyn Write,
    header: &EvidenceModelHeader<'_>,
    version: EvidenceVersion,
) -> io::Result<()> {
    let version = match version {
        EvidenceVersion::V1 => "v1",
        EvidenceVersion::V2 => "v2",
        EvidenceVersion::V3 => "v3",
        EvidenceVersion::V4 => "v4",
    };
    writeln!(writer, "evidence {version}")?;
    writeln!(
        writer,
        "model {} frames_per_sec {} blank {} vocab_size {} space {} subsampling {}",
        header.model_id,
        header.frames_per_sec,
        header.blank,
        header.vocab_size,
        space_field(header.space),
        header.subsampling,
    )
}

fn write_audio_header_line(
    writer: &mut dyn Write,
    header: &EvidenceAudioHeader<'_>,
) -> io::Result<()> {
    writeln!(
        writer,
        "audio {} sample_rate {} samples {} total_seconds {}",
        header.audio_name, header.sample_rate, header.samples, header.total_seconds,
    )
}

fn write_vad_policy_line(
    writer: &mut dyn Write,
    policy: Option<VadPolicyConfig>,
) -> io::Result<()> {
    match policy {
        None => writeln!(writer, "vad disabled"),
        Some(policy) => writeln!(
            writer,
            "vad enabled sample_rate {} threshold {} neg_threshold {} min_speech_ms {} min_silence_ms {} speech_pad_ms {}",
            VAD_SR,
            policy.thresholds().speech().get(),
            policy.thresholds().silence().get(),
            policy.durations().minimum_speech_milliseconds(),
            policy.durations().minimum_silence_milliseconds(),
            policy.padding().milliseconds()
        ),
    }
}

struct Coverage<'a> {
    source_channels: usize,
    selected: &'a [usize],
    duplicate: DuplicateClassification,
    emitted_windows: &'a BTreeMap<usize, usize>,
}

/// A closing record describes successful structural completion, not durable file publication.
/// Previously buffered records must flush first; a late final-write/flush failure still fails CLI.
fn write_completion(writer: &mut dyn Write, coverage: &Coverage<'_>) -> io::Result<()> {
    if coverage.selected.is_empty()
        || coverage
            .selected
            .iter()
            .any(|channel| *channel >= coverage.source_channels)
        || coverage.selected.windows(2).any(|pair| pair[0] >= pair[1])
        || coverage
            .emitted_windows
            .keys()
            .any(|channel| coverage.selected.binary_search(channel).is_err())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "evidence windows do not match successful selected-channel coverage",
        ));
    }
    writer.flush()?;
    let duplicate = match coverage.duplicate {
        DuplicateClassification::DualMono => "dual-mono",
        DuplicateClassification::NotDualMono => "not-dual-mono",
    };
    write!(
        writer,
        "coverage source_channels {} selected_channels",
        coverage.source_channels
    )?;
    for channel in coverage.selected {
        write!(writer, " {channel}")?;
    }
    writeln!(writer, " duplicate {duplicate}")?;
    for channel in coverage.selected {
        let count = coverage.emitted_windows.get(channel).copied().unwrap_or(0);
        writeln!(writer, "channel_windows {channel} emitted {count}")?;
    }
    writer.flush()?;
    writeln!(writer, "complete")?;
    writer.flush()
}

fn write_window_checked(
    writer: &mut dyn Write,
    record: &WindowRecord<'_>,
    version: EvidenceVersion,
    expected: gigaam_recognition::FrameLabelKind,
) -> io::Result<()> {
    if record.label_kind != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "evidence label kind conflicts with decoding selection",
        ));
    }
    write_window(writer, record, version)
}

fn write_window(
    writer: &mut dyn Write,
    record: &WindowRecord<'_>,
    version: EvidenceVersion,
) -> io::Result<()> {
    if version != EvidenceVersion::V1 && record.channel.is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "evidence v2 requires a physical source channel",
        ));
    }
    if matches!(version, EvidenceVersion::V1 | EvidenceVersion::V2)
        && record.label_kind != gigaam_recognition::FrameLabelKind::GreedyArgmax
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "legacy evidence requires greedy labels",
        ));
    }
    write!(writer, "window {}", record.index)?;
    if version != EvidenceVersion::V1 {
        write!(
            writer,
            " channel {} frontend_origin_sample {}",
            record
                .channel
                .expect("v2 channel was validated before writing"),
            record.frontend_origin_sample
        )?;
    }
    writeln!(
        writer,
        " kind {} start_sec {} end_sec {} first_sample {} first_feature_frame {} feature_frames {} residue {} origin {} output_frames {} keep_until_sec {}",
        window_kind_field(record.kind),
        record.start_sec,
        record.end_sec,
        record.first_sample,
        record.first_feature_frame,
        record.feature_frames,
        record.residue,
        record.origin,
        record.output_frames,
        record.keep_until_sec,
    )?;
    if matches!(version, EvidenceVersion::V3 | EvidenceVersion::V4) {
        match record.label_kind {
            gigaam_recognition::FrameLabelKind::GreedyArgmax => {
                writeln!(writer, "label_kind greedy-argmax mask_kind legacy-blank")?
            }
            gigaam_recognition::FrameLabelKind::CtcRepresentativePath => writeln!(
                writer,
                "label_kind ctc-representative-path mask_kind representative-alignment"
            )?,
        }
    }
    write!(writer, "labels")?;
    for label in record.labels {
        write!(writer, " {label}")?;
    }
    writeln!(writer)?;
    write!(writer, "mask")?;
    for silent in record.mask {
        write!(writer, " {}", u8::from(*silent))?;
    }
    writeln!(writer)?;
    write!(writer, "tokens")?;
    for token in record.tokens {
        write!(writer, " {}@{}", token.id(), token.frame())?;
    }
    writeln!(writer)?;
    write!(writer, "words")?;
    for (first, last) in record.word_spans {
        write!(writer, " {first}-{last}")?;
    }
    writeln!(writer)?;
    writeln!(writer, "end")
}

fn window_kind_field(kind: WindowKind) -> &'static str {
    match kind {
        WindowKind::Body => "body",
        WindowKind::Tail => "tail",
    }
}

fn space_field(space: Option<usize>) -> String {
    match space {
        Some(space) => space.to_string(),
        None => "none".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        EvidenceAudioHeader, EvidenceModelHeader, WindowRecord, evidence_token,
        write_audio_header_line, write_model_header, write_window,
    };
    use crate::grammar::EvidenceVersion;
    use gigaam_recognition::Token;
    use gigaam_transcription::WindowKind;
    use std::path::Path;

    #[test]
    fn v4_registered_descriptor_writes_complete_file_with_encoded_parameters() {
        use gigaam_model_package::{ModelFamily, VariantPackage};
        use gigaam_recognition::strategy::{
            DecodingParameters, DecodingRequest, PreparedStrategy, Strategy, StrategyCapabilities,
            StrategyFactory, StrategyGeometry, StrategyRegistry,
        };
        use gigaam_recognition::{FrameLabelKind, SilenceCapability};
        struct Factory;
        struct Prepared(DecodingParameters);
        impl StrategyFactory for Factory {
            fn identity(&self) -> (ModelFamily, &str) {
                (ModelFamily::Ctc, "é\n")
            }
            fn prepare(
                &self,
                geometry: StrategyGeometry,
                parameters: &DecodingParameters,
            ) -> Result<Box<dyn PreparedStrategy>, String> {
                assert_eq!((geometry.vocabulary, geometry.blank), (3, 2));
                Ok(Box::new(Prepared(parameters.clone())))
            }
        }
        impl PreparedStrategy for Prepared {
            fn capabilities(&self) -> StrategyCapabilities {
                StrategyCapabilities {
                    token_scores: false,
                    labels: Some(FrameLabelKind::GreedyArgmax),
                    silence: Some(SilenceCapability::LegacyBlank),
                }
            }
            fn effective_parameters(&self) -> DecodingParameters {
                self.0.clone()
            }
            fn create(&self) -> Strategy {
                panic!("selection test does not execute strategy")
            }
        }
        let root = std::env::temp_dir().join(format!("gigaam-v4-evidence-{}", std::process::id()));
        std::fs::create_dir(&root).expect("unique test root");
        let config = "format_version=3\nvariant=v3_ctc\nartifact_format=onnx\nsample_rate=16000\nn_mels=64\nhop_length=160\nwin_length=320\nn_fft=320\ncenter=false\nlog_clamp_min=1e-09\nlog_clamp_max=1000000000\nsubsampling_factor=4\nframes_per_sec=25\nfrontend.window=stft_window.f32\nfrontend.filterbank=mel_fbank.f32\ntokenizer.kind=characters\ntokenizer.vocab=vocab.txt\ntokenizer.vocab_size=2\ntokenizer.blank_id=2\nctc.encoder_fp32=encoder.onnx\nctc.input_names=features,feature_lengths\nctc.output_names=log_probs,encoded_lengths\nctc.out_dim=3\nctc.out_layout=t_d\nvad.model=silero_vad.onnx\n";
        std::fs::write(root.join("config.kv"), config).unwrap();
        let package = VariantPackage::open(&root).unwrap();
        let mut registry = StrategyRegistry::new();
        registry.register(Box::new(Factory)).unwrap();
        let request = DecodingRequest::resolve(
            Some("é\n"),
            None,
            None,
            None,
            &["z=".into(), "a=é\n".into()],
        )
        .unwrap();
        let prepared = registry.prepare(&package, &request).unwrap();
        let decoding = super::EvidenceDecoding::Registered(prepared.descriptor());
        let path = root.join("evidence");
        let header = || EvidenceModelHeader {
            model_id: "model",
            frames_per_sec: 25.0,
            blank: 2,
            vocab_size: 2,
            space: None,
            subsampling: 4,
        };
        assert!(
            super::EvidenceWriter::create(&path, header(), EvidenceVersion::V3, decoding).is_err()
        );
        assert!(!path.exists());
        let writer =
            super::EvidenceWriter::create(&path, header(), EvidenceVersion::V4, decoding).unwrap();
        writer
            .write_audio_header(EvidenceAudioHeader {
                audio_name: "a.wav",
                sample_rate: 16000,
                samples: 0,
                total_seconds: 0.0,
            })
            .unwrap();
        writer.write_vad_policy(None).unwrap();
        {
            let mut output = writer.writer.lock().unwrap();
            let record = WindowRecord {
                channel: Some(0),
                frontend_origin_sample: 0,
                index: 0,
                kind: WindowKind::Body,
                start_sec: 0.0,
                end_sec: 1.0,
                first_sample: 0,
                first_feature_frame: 0,
                feature_frames: 1,
                residue: 0,
                origin: 0,
                output_frames: 1,
                keep_until_sec: 1.0,
                label_kind: FrameLabelKind::GreedyArgmax,
                labels: &[0],
                mask: &[true],
                tokens: &[],
                word_spans: &[],
            };
            super::write_window_checked(
                &mut *output,
                &record,
                EvidenceVersion::V4,
                writer.label_kind,
            )
            .unwrap();
            super::write_completion(
                &mut *output,
                &super::Coverage {
                    source_channels: 1,
                    selected: &[0],
                    duplicate: gigaam_transcription::DuplicateClassification::NotDualMono,
                    emitted_windows: &std::collections::BTreeMap::from([(0, 1)]),
                },
            )
            .unwrap();
        }
        drop(writer);
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            text,
            "evidence v4\nmodel model frames_per_sec 25 blank 2 vocab_size 2 space none subsampling 4\ndecoding family ctc id 3:c3a90a parameters 2\ndecoding_parameter key 1:61 value 3:c3a90a\ndecoding_parameter key 1:7a value 0:\naudio a.wav sample_rate 16000 samples 0 total_seconds 0\nvad disabled\nwindow 0 channel 0 frontend_origin_sample 0 kind body start_sec 0 end_sec 1 first_sample 0 first_feature_frame 0 feature_frames 1 residue 0 origin 0 output_frames 1 keep_until_sec 1\nlabel_kind greedy-argmax mask_kind legacy-blank\nlabels 0\nmask 1\ntokens\nwords\nend\ncoverage source_channels 1 selected_channels 0 duplicate not-dual-mono\nchannel_windows 0 emitted 1\ncomplete\n"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn beam_evidence_version_is_checked_before_file_creation() {
        let root =
            std::env::temp_dir().join(format!("gigaam-beam-evidence-{}", std::process::id()));
        std::fs::create_dir(&root).expect("create evidence test root");
        let path = root.join("evidence.txt");
        let header = || EvidenceModelHeader {
            model_id: "model",
            frames_per_sec: 25.0,
            blank: 2,
            vocab_size: 2,
            space: None,
            subsampling: 4,
        };
        let mode = gigaam_recognition::DecodingMode::Beam {
            width: std::num::NonZeroUsize::new(2).expect("positive width"),
        };
        assert!(
            super::EvidenceWriter::create(
                &path,
                header(),
                EvidenceVersion::V2,
                super::EvidenceDecoding::Builtin(mode)
            )
            .is_err()
        );
        assert!(!path.exists());
        let writer = super::EvidenceWriter::create(
            &path,
            header(),
            EvidenceVersion::V3,
            super::EvidenceDecoding::Builtin(mode),
        )
        .expect("V3 beam accepted");
        drop(writer);
        let text = std::fs::read_to_string(&path).expect("evidence header");
        assert!(text.starts_with("evidence v3\nmodel "));
        assert!(text.contains("\ndecoding ctc-prefix-beam width 2\n"));
        std::fs::remove_dir_all(root).expect("remove evidence test root");
    }

    #[test]
    fn v3_complete_evidence_round_trips_geometry_alignment_and_coverage() {
        use gigaam_recognition::{DecodingMode, FrameLabelKind};
        let mode = DecodingMode::Beam {
            width: std::num::NonZeroUsize::new(2).expect("positive"),
        };
        let header = EvidenceModelHeader {
            model_id: "model",
            frames_per_sec: 25.0,
            blank: 2,
            vocab_size: 2,
            space: None,
            subsampling: 4,
        };
        let audio = EvidenceAudioHeader {
            audio_name: "audio.wav",
            sample_rate: 16_000,
            samples: 4096,
            total_seconds: 0.256,
        };
        let record = WindowRecord {
            channel: Some(1),
            frontend_origin_sample: 511,
            index: 0,
            kind: WindowKind::Tail,
            start_sec: 0.0319375,
            end_sec: 0.0640625,
            first_sample: 511,
            first_feature_frame: 0,
            feature_frames: 256,
            residue: 0,
            origin: 0,
            output_frames: 2,
            keep_until_sec: 0.0640625,
            label_kind: FrameLabelKind::CtcRepresentativePath,
            labels: &[1, 0],
            mask: &[false, true],
            tokens: &[Token::new(1, 0)],
            word_spans: &[(0, 0)],
        };
        let mut bytes = Vec::new();
        write_model_header(&mut bytes, &header, EvidenceVersion::V3).expect("model");
        super::write_decoding_line(&mut bytes, mode).expect("selection");
        write_audio_header_line(&mut bytes, &audio).expect("audio");
        super::write_vad_policy_line(&mut bytes, None).expect("policy");
        super::write_window_checked(
            &mut bytes,
            &record,
            EvidenceVersion::V3,
            FrameLabelKind::CtcRepresentativePath,
        )
        .expect("window");
        let counts = std::collections::BTreeMap::from([(1, 1)]);
        super::write_completion(
            &mut bytes,
            &super::Coverage {
                source_channels: 3,
                selected: &[0, 1, 2],
                duplicate: gigaam_transcription::DuplicateClassification::NotDualMono,
                emitted_windows: &counts,
            },
        )
        .expect("completion");
        let text = String::from_utf8(bytes).expect("UTF-8");
        fn parse_complete(text: &str) -> Result<(), &'static str> {
            let mut lines = text.lines();
            if lines.next() != Some("evidence v3") {
                return Err("version");
            }
            let model = lines
                .next()
                .ok_or("model")?
                .split_whitespace()
                .collect::<Vec<_>>();
            if model.first() != Some(&"model") || field(&model, "blank") != "2" {
                return Err("model");
            }
            let selection = lines.next().ok_or("selection")?;
            if selection != "decoding ctc-prefix-beam width 2" {
                return Err("selection");
            }
            if !lines.next().ok_or("audio")?.starts_with("audio audio.wav ")
                || lines.next() != Some("vad disabled")
            {
                return Err("audio/policy");
            }
            let window = lines
                .next()
                .ok_or("window")?
                .split_whitespace()
                .collect::<Vec<_>>();
            if window.first() != Some(&"window")
                || field(&window, "channel") != "1"
                || field(&window, "frontend_origin_sample") != "511"
                || field(&window, "first_sample") != "511"
                || field(&window, "output_frames") != "2"
            {
                return Err("geometry");
            }
            if lines.next()
                != Some("label_kind ctc-representative-path mask_kind representative-alignment")
            {
                return Err("kind");
            }
            if lines.next() != Some("labels 1 0")
                || lines.next() != Some("mask 0 1")
                || lines.next() != Some("tokens 1@0")
                || lines.next() != Some("words 0-0")
                || lines.next() != Some("end")
            {
                return Err("alignment");
            }
            if lines.next()
                != Some(
                    "coverage source_channels 3 selected_channels 0 1 2 duplicate not-dual-mono",
                )
                || lines.next() != Some("channel_windows 0 emitted 0")
                || lines.next() != Some("channel_windows 1 emitted 1")
                || lines.next() != Some("channel_windows 2 emitted 0")
                || lines.next() != Some("complete")
                || lines.next().is_some()
            {
                return Err("coverage");
            }
            Ok(())
        }
        assert!(parse_complete(&text).is_ok());
        assert!(parse_complete(&text.replace("ctc-representative-path", "greedy-argmax")).is_err());
        assert!(
            parse_complete(
                &text.replace("frontend_origin_sample 511", "frontend_origin_sample 512")
            )
            .is_err()
        );
        assert!(
            parse_complete(
                &text.replace("channel_windows 1 emitted 1", "channel_windows 1 emitted 0")
            )
            .is_err()
        );
    }

    #[test]
    fn v3_records_representative_kind_and_legacy_refuses_before_writing() {
        let record = WindowRecord {
            channel: Some(0),
            frontend_origin_sample: 3,
            index: 0,
            kind: WindowKind::Body,
            start_sec: 0.0,
            end_sec: 1.0,
            first_sample: 3,
            first_feature_frame: 0,
            feature_frames: 2,
            residue: 0,
            origin: 0,
            output_frames: 2,
            keep_until_sec: 1.0,
            label_kind: gigaam_recognition::FrameLabelKind::CtcRepresentativePath,
            labels: &[1, 0],
            mask: &[false, true],
            tokens: &[Token::new(1, 0)],
            word_spans: &[(0, 0)],
        };
        let mut mismatched = Vec::new();
        assert!(
            super::write_window_checked(
                &mut mismatched,
                &record,
                EvidenceVersion::V3,
                gigaam_recognition::FrameLabelKind::GreedyArgmax
            )
            .is_err()
        );
        assert!(mismatched.is_empty());
        let mut legacy = Vec::new();
        assert!(write_window(&mut legacy, &record, EvidenceVersion::V2).is_err());
        assert!(legacy.is_empty());
        let mut v3 = Vec::new();
        write_window(&mut v3, &record, EvidenceVersion::V3)
            .expect("V3 accepts representative alignment");
        let text = String::from_utf8(v3).expect("UTF-8 evidence");
        assert!(text.contains("channel 0 frontend_origin_sample 3"));
        assert!(text.contains(
            "label_kind ctc-representative-path mask_kind representative-alignment\nlabels 1 0\n"
        ));
    }

    #[test]
    fn v2_preserves_local_geometry_and_closes_unequal_selected_channel_coverage() {
        let mut output = Vec::new();
        let record = WindowRecord {
            channel: Some(1),
            frontend_origin_sample: 511,
            index: 0,
            kind: WindowKind::Tail,
            start_sec: 0.0319375,
            end_sec: 0.0640625,
            first_sample: 511,
            first_feature_frame: 0,
            feature_frames: 256,
            residue: 0,
            origin: 0,
            output_frames: 2,
            keep_until_sec: 0.0640625,
            label_kind: gigaam_recognition::FrameLabelKind::GreedyArgmax,
            labels: &[1, 0],
            mask: &[false, true],
            tokens: &[Token::new(1, 0)],
            word_spans: &[(0, 0)],
        };
        write_window(&mut output, &record, EvidenceVersion::V2)
            .expect("in-memory v2 window must write");
        let counts = std::collections::BTreeMap::from([(1, 2), (2, 1)]);
        super::write_completion(
            &mut output,
            &super::Coverage {
                source_channels: 3,
                selected: &[0, 1, 2],
                duplicate: gigaam_transcription::DuplicateClassification::NotDualMono,
                emitted_windows: &counts,
            },
        )
        .expect("successful coverage includes the silent selected channel");
        let text = String::from_utf8(output).expect("evidence is ASCII");
        let fields = text
            .lines()
            .next()
            .expect("window line exists")
            .split_whitespace()
            .collect::<Vec<_>>();
        assert_eq!(field(&fields, "channel"), "1");
        assert_eq!(field(&fields, "frontend_origin_sample"), "511");
        assert_eq!(field(&fields, "first_sample"), "511");
        assert_eq!(field(&fields, "first_feature_frame"), "0");
        assert!(text.contains("tokens 1@0\nwords 0-0\n"));
        assert!(text.ends_with("coverage source_channels 3 selected_channels 0 1 2 duplicate not-dual-mono\nchannel_windows 0 emitted 0\nchannel_windows 1 emitted 2\nchannel_windows 2 emitted 1\ncomplete\n"));

        let unknown = WindowRecord {
            channel: None,
            ..record
        };
        let mut refused = Vec::new();
        assert!(write_window(&mut refused, &unknown, EvidenceVersion::V2).is_err());
        assert!(
            refused.is_empty(),
            "unknown physical identity refuses before a partial window line"
        );
        let mut old = Vec::new();
        let mut labelled = Vec::new();
        write_window(&mut old, &unknown, EvidenceVersion::V1)
            .expect("v1 retains its existing fields");
        write_window(
            &mut labelled,
            &WindowRecord {
                channel: Some(2),
                frontend_origin_sample: 0,
                ..unknown
            },
            EvidenceVersion::V1,
        )
        .expect("v1 ignores newly available library metadata");
        assert_eq!(old, labelled, "new metadata must not change v1 bytes");
    }

    #[test]
    fn v2_completion_refuses_unknown_channels_and_known_flush_failures() {
        use std::io::{self, Write};
        struct FailFlush {
            bytes: Vec<u8>,
            flushes: usize,
            fail_at: usize,
        }
        impl Write for FailFlush {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.bytes.extend(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                self.flushes += 1;
                if self.flushes == self.fail_at {
                    Err(io::Error::other("injected flush refusal"))
                } else {
                    Ok(())
                }
            }
        }
        let counts = std::collections::BTreeMap::new();
        let coverage = super::Coverage {
            source_channels: 2,
            selected: &[0],
            duplicate: gigaam_transcription::DuplicateClassification::DualMono,
            emitted_windows: &counts,
        };
        for fail_at in [1, 2, 3] {
            let mut writer = FailFlush {
                bytes: Vec::new(),
                flushes: 0,
                fail_at,
            };
            assert!(super::write_completion(&mut writer, &coverage).is_err());
            let text = String::from_utf8(writer.bytes).expect("written fields are ASCII");
            assert_eq!(
                text.ends_with("complete\n"),
                fail_at == 3,
                "prior known failures suppress complete; a late failure is not atomic publication"
            );
        }
        let unknown_counts = std::collections::BTreeMap::from([(1, 1)]);
        let mut output = Vec::new();
        assert!(
            super::write_completion(
                &mut output,
                &super::Coverage {
                    emitted_windows: &unknown_counts,
                    ..coverage
                }
            )
            .is_err()
        );
        assert!(output.is_empty());
    }

    #[test]
    fn v2_applied_policy_records_disabled_and_exact_enabled_values() {
        let mut output = Vec::new();
        super::write_vad_policy_line(&mut output, None).expect("disabled policy line writes");
        super::write_vad_policy_line(
            &mut output,
            Some(gigaam_transcription::VadPolicyConfig::default()),
        )
        .expect("enabled policy line writes");
        assert_eq!(
            String::from_utf8(output).expect("policy is ASCII"),
            "vad disabled\nvad enabled sample_rate 16000 threshold 0.5 neg_threshold 0.35 min_speech_ms 250 min_silence_ms 100 speech_pad_ms 30\n"
        );
    }

    #[test]
    fn evidence_token_accepts_a_plain_ascii_basename_and_refuses_embedded_whitespace() {
        assert_eq!(
            evidence_token(Path::new("/tmp/model"), "model"),
            Ok("model".to_owned())
        );
        assert_eq!(
            evidence_token(Path::new("call.wav"), "audio"),
            Ok("call.wav".to_owned())
        );
        assert!(evidence_token(Path::new("has space.wav"), "audio").is_err());
    }

    /// A minimal evidence-file reader, independent of the writer, that only needs to prove the writer's
    /// output round-trips: it does not need to be a general-purpose parser.
    struct ParsedWindow {
        index: usize,
        kind: String,
        start_sec: f32,
        end_sec: f32,
        first_sample: usize,
        first_feature_frame: usize,
        feature_frames: usize,
        residue: usize,
        origin: usize,
        output_frames: usize,
        keep_until_sec: f32,
        labels: Vec<usize>,
        mask: Vec<bool>,
        tokens: Vec<(usize, usize)>,
        words: Vec<(usize, usize)>,
    }

    fn field<'a>(pairs: &[&'a str], key: &str) -> &'a str {
        let position = pairs
            .iter()
            .position(|candidate| *candidate == key)
            .unwrap_or_else(|| panic!("evidence line must contain field {key:?}"));
        pairs[position + 1]
    }

    fn parse_usize(value: &str) -> usize {
        value
            .parse()
            .unwrap_or_else(|_| panic!("evidence field {value:?} must be an unsigned integer"))
    }

    fn parse_f32(value: &str) -> f32 {
        value
            .parse()
            .unwrap_or_else(|_| panic!("evidence field {value:?} must be a finite number"))
    }

    struct ParsedEvidence {
        model_id: String,
        model_pairs: Vec<(String, String)>,
        audio_name: String,
        audio_pairs: Vec<(String, String)>,
        window: ParsedWindow,
    }

    fn parse_evidence(text: &str) -> ParsedEvidence {
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some("evidence v1"));

        let model_line = lines.next().expect("evidence must have a model line");
        let model_fields: Vec<&str> = model_line.split_whitespace().collect();
        assert_eq!(model_fields[0], "model");
        let model_id = model_fields[1].to_owned();
        let model_pairs: Vec<(String, String)> = model_fields[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0].to_owned(), pair[1].to_owned()))
            .collect();

        let audio_line = lines.next().expect("evidence must have an audio line");
        let audio_fields: Vec<&str> = audio_line.split_whitespace().collect();
        assert_eq!(audio_fields[0], "audio");
        let audio_name = audio_fields[1].to_owned();
        let audio_pairs: Vec<(String, String)> = audio_fields[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| (pair[0].to_owned(), pair[1].to_owned()))
            .collect();

        let window_line = lines.next().expect("evidence must have a window line");
        let window_fields: Vec<&str> = window_line.split_whitespace().collect();
        assert_eq!(window_fields[0], "window");
        let index = parse_usize(window_fields[1]);
        let rest = &window_fields[2..];

        let labels_line = lines.next().expect("evidence must have a labels line");
        let mut labels_fields = labels_line.split_whitespace();
        assert_eq!(labels_fields.next(), Some("labels"));
        let labels: Vec<usize> = labels_fields.map(parse_usize).collect();

        let mask_line = lines.next().expect("evidence must have a mask line");
        let mut mask_fields = mask_line.split_whitespace();
        assert_eq!(mask_fields.next(), Some("mask"));
        let mask: Vec<bool> = mask_fields
            .map(|value| match value {
                "0" => false,
                "1" => true,
                other => panic!("evidence mask value must be 0 or 1, got {other:?}"),
            })
            .collect();

        let tokens_line = lines.next().expect("evidence must have a tokens line");
        let mut tokens_fields = tokens_line.split_whitespace();
        assert_eq!(tokens_fields.next(), Some("tokens"));
        let tokens: Vec<(usize, usize)> = tokens_fields
            .map(|entry| {
                let (id, frame) = entry
                    .split_once('@')
                    .unwrap_or_else(|| panic!("evidence token {entry:?} must contain '@'"));
                (parse_usize(id), parse_usize(frame))
            })
            .collect();

        let words_line = lines.next().expect("evidence must have a words line");
        let mut words_fields = words_line.split_whitespace();
        assert_eq!(words_fields.next(), Some("words"));
        let words: Vec<(usize, usize)> = words_fields
            .map(|entry| {
                let (first, last) = entry
                    .split_once('-')
                    .unwrap_or_else(|| panic!("evidence word span {entry:?} must contain '-'"));
                (parse_usize(first), parse_usize(last))
            })
            .collect();

        assert_eq!(lines.next(), Some("end"));
        assert_eq!(
            lines.next(),
            None,
            "the synthetic record has exactly one window"
        );

        let window = ParsedWindow {
            index,
            kind: field(rest, "kind").to_owned(),
            start_sec: parse_f32(field(rest, "start_sec")),
            end_sec: parse_f32(field(rest, "end_sec")),
            first_sample: parse_usize(field(rest, "first_sample")),
            first_feature_frame: parse_usize(field(rest, "first_feature_frame")),
            feature_frames: parse_usize(field(rest, "feature_frames")),
            residue: parse_usize(field(rest, "residue")),
            origin: parse_usize(field(rest, "origin")),
            output_frames: parse_usize(field(rest, "output_frames")),
            keep_until_sec: parse_f32(field(rest, "keep_until_sec")),
            labels,
            mask,
            tokens,
            words,
        };
        ParsedEvidence {
            model_id,
            model_pairs,
            audio_name,
            audio_pairs,
            window,
        }
    }

    #[test]
    fn writer_output_for_a_synthetic_record_parses_back_exactly() {
        let mut buffer = Vec::new();
        write_model_header(
            &mut buffer,
            &EvidenceModelHeader {
                model_id: "model",
                frames_per_sec: 25.0,
                blank: 256,
                vocab_size: 257,
                space: Some(3),
                subsampling: 4,
            },
            EvidenceVersion::V1,
        )
        .expect("writing the model header to an in-memory buffer must succeed");
        write_audio_header_line(
            &mut buffer,
            &EvidenceAudioHeader {
                audio_name: "call.wav",
                sample_rate: 16_000,
                samples: 1_140_000,
                total_seconds: 71.25,
            },
        )
        .expect("writing the audio header to an in-memory buffer must succeed");
        let record = WindowRecord {
            channel: None,
            frontend_origin_sample: 0,
            index: 2,
            kind: WindowKind::Tail,
            start_sec: 41.25,
            end_sec: 71.25,
            first_sample: 660_000,
            first_feature_frame: 4123,
            feature_frames: 751,
            residue: 3,
            origin: 1030,
            output_frames: 188,
            keep_until_sec: 71.25,
            label_kind: gigaam_recognition::FrameLabelKind::GreedyArgmax,
            labels: &[256, 1, 1, 0, 2],
            mask: &[true, false, false, true, false],
            tokens: &[Token::new(1, 1), Token::new(2, 4)],
            word_spans: &[(0, 0), (1, 1)],
        };
        write_window(&mut buffer, &record, EvidenceVersion::V1)
            .expect("writing one window record to an in-memory buffer must succeed");

        let text = String::from_utf8(buffer).expect("evidence output must be UTF-8");
        assert!(text.is_ascii(), "evidence output must be ASCII-only");
        let parsed = parse_evidence(&text);

        assert_eq!(parsed.model_id, "model");
        assert_eq!(
            parsed.model_pairs,
            vec![
                ("frames_per_sec".to_owned(), "25".to_owned()),
                ("blank".to_owned(), "256".to_owned()),
                ("vocab_size".to_owned(), "257".to_owned()),
                ("space".to_owned(), "3".to_owned()),
                ("subsampling".to_owned(), "4".to_owned()),
            ]
        );
        assert_eq!(parsed.audio_name, "call.wav");
        assert_eq!(
            parsed.audio_pairs,
            vec![
                ("sample_rate".to_owned(), "16000".to_owned()),
                ("samples".to_owned(), "1140000".to_owned()),
                ("total_seconds".to_owned(), "71.25".to_owned()),
            ]
        );
        let window = parsed.window;
        assert_eq!(window.index, 2);
        assert_eq!(window.kind, "tail");
        assert_eq!((window.start_sec, window.end_sec), (41.25, 71.25));
        assert_eq!(window.first_sample, 660_000);
        assert_eq!(window.first_feature_frame, 4123);
        assert_eq!(window.feature_frames, 751);
        assert_eq!(window.residue, 3);
        assert_eq!(window.origin, 1030);
        assert_eq!(window.output_frames, 188);
        assert_eq!(window.keep_until_sec, 71.25);
        assert_eq!(window.labels, vec![256, 1, 1, 0, 2]);
        assert_eq!(window.mask, vec![true, false, false, true, false]);
        assert_eq!(window.tokens, vec![(1, 1), (2, 4)]);
        assert_eq!(window.words, vec![(0, 0), (1, 1)]);
    }

    #[test]
    fn writer_output_for_a_window_with_no_words_writes_an_empty_words_line() {
        let mut buffer = Vec::new();
        let record = WindowRecord {
            channel: None,
            frontend_origin_sample: 0,
            index: 0,
            kind: WindowKind::Body,
            start_sec: 0.0,
            end_sec: 1.0,
            first_sample: 0,
            first_feature_frame: 0,
            feature_frames: 4,
            residue: 0,
            origin: 0,
            output_frames: 2,
            keep_until_sec: 1.0,
            label_kind: gigaam_recognition::FrameLabelKind::GreedyArgmax,
            labels: &[0, 0],
            mask: &[true, true],
            tokens: &[],
            word_spans: &[],
        };
        write_window(&mut buffer, &record, EvidenceVersion::V1)
            .expect("writing a wordless window record to an in-memory buffer must succeed");
        let text = String::from_utf8(buffer).expect("evidence output must be UTF-8");
        assert!(
            text.lines().any(|line| line == "words"),
            "a window with no words must write a bare words line"
        );
    }

    #[test]
    fn model_header_writes_none_for_a_vocabulary_without_a_standalone_space_token() {
        let mut buffer = Vec::new();
        write_model_header(
            &mut buffer,
            &EvidenceModelHeader {
                model_id: "model",
                frames_per_sec: 25.0,
                blank: 0,
                vocab_size: 32,
                space: None,
                subsampling: 4,
            },
            EvidenceVersion::V1,
        )
        .expect("writing the model header to an in-memory buffer must succeed");
        let text = String::from_utf8(buffer).expect("evidence output must be UTF-8");
        let parsed = parse_evidence(&format!(
            "{text}audio a sample_rate 1 samples 1 total_seconds 1\nwindow 0 kind body start_sec 0 end_sec 1 first_sample 0 first_feature_frame 0 feature_frames 1 residue 0 origin 0 output_frames 0 keep_until_sec 1\nlabels\nmask\ntokens\nwords\nend\n"
        ));
        assert_eq!(
            parsed
                .model_pairs
                .iter()
                .find(|(key, _)| key == "space")
                .map(|(_, value)| value.as_str()),
            Some("none")
        );
    }
}
