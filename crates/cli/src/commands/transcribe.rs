// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.

//! Offline batch-transcription command adapter.

use crate::composition;
use crate::composition::Package;
use crate::configuration;
use crate::grammar::{
    ChannelOutput, DecoderChoice, EvidenceVersion, TranscribeInvocation, TranscribeOutput,
    TurnOutput,
};
use crate::projection::{
    self, EvidenceAudioHeader, EvidenceModelHeader, EvidenceWriter, TranscribeSummary,
    evidence_token,
};
use gigaam_audio::{ReplayAudio, ReplayError};
use gigaam_primitives::{f64_to_f32, u32_to_f32, usize_to_f32};
use gigaam_recognition::{ExecutionControl, FrameRate, RequiredEncoderRoles, vad::VAD_SR};
use gigaam_transcription::{
    BatchChannelPolicy, BatchConfig, BatchSetup, MultiChannelBatchOptions, MultiChannelBatchSetup,
    MultiChannelBatchTranscriber, ReplayObservations, ScratchSpace, TurnGap,
    WindowEvidenceObserver, WordRecords, subsampling_factor,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Executes a complete direct batch transcription without a service scheduler.
pub(crate) fn run(
    invocation: TranscribeInvocation,
    provider: &gigaam_recognition::SelectedVadProvider,
    strategies: &gigaam_recognition::strategy::StrategyRegistry,
) -> Result<(), String> {
    let variant = composition::resolve_variant(&invocation.runtime)?;
    let request = configuration::decoding(&invocation.runtime)?;
    let decoder = selected_decoder(
        variant,
        invocation.decoder,
        DecoderAssertions {
            rnnt: invocation.rnnt_asserted,
            ctc_precision: invocation.ctc_precision.is_some(),
            rnnt_precision: invocation.rnnt_precision.is_some(),
        },
    )?;
    let ctc_precision = match decoder {
        DecoderChoice::Ctc => Some(configuration::ctc_precision(
            invocation.ctc_precision,
            invocation.precision == gigaam_model_package::EncoderPrecision::Fp16Io32,
        )?),
        DecoderChoice::Rnnt => None,
    };
    let required_roles = match decoder {
        DecoderChoice::Ctc => RequiredEncoderRoles::ctc(),
        DecoderChoice::Rnnt => RequiredEncoderRoles::rnnt(),
    };
    let rnnt_precision = match decoder {
        DecoderChoice::Ctc => None,
        DecoderChoice::Rnnt => configuration::rnnt_precision(
            invocation.rnnt_precision,
            invocation.precision == gigaam_model_package::EncoderPrecision::Fp16Io32,
        )?,
    };
    let evidence_path = configuration::evidence_path(invocation.evidence.clone())?;
    if evidence_path.is_some()
        && matches!(
            request.legacy_mode(),
            Ok(gigaam_recognition::DecodingMode::Beam { .. })
        )
        && matches!(
            invocation.evidence_version,
            EvidenceVersion::V1 | EvidenceVersion::V2
        )
    {
        return Err("beam evidence requires version 3".into());
    }
    if evidence_path.is_some() && decoder == DecoderChoice::Rnnt {
        return Err("--evidence requires CTC; it does not support --rnnt".into());
    }
    if evidence_path.is_some()
        && invocation.vad.is_some()
        && invocation.evidence_version == EvidenceVersion::V1
    {
        return Err("--vad requires --evidence-version 2 when --evidence is enabled".into());
    }
    let vad_policy = invocation.vad.map(|policy| policy.bind()).transpose()?;
    let runtime = configuration::runtime(&invocation.runtime, required_roles)
        .map_err(|error| format!("runtime configuration: {error}"))?;
    let turn_gap = TurnGap::new(invocation.turn_gap_seconds)?;
    let options = MultiChannelBatchOptions::new(batch_channel_policy(invocation.output), turn_gap);
    let scratch = scratch_space()?;
    let trace_mode = configuration::trace_mode()?;
    let started = Instant::now();
    let frontend_mode =
        configuration::frontend_mode().map_err(|error| format!("frontend: {error}"))?;
    let mut observations = projection::observations(trace_mode);

    let package = composition::open_package(&invocation.model, variant)?;
    let strategy = package.prepare(strategies, &request)?;
    strategy.admit(evidence_output_request(
        evidence_path.is_some(),
        invocation.evidence_version,
    ))?;
    if evidence_path.is_some() {
        EvidenceWriter::preflight(invocation.evidence_version, evidence_decoding(&strategy))?;
    }
    let sample_rate = composition::package_sample_rate(&package)?;
    if vad_policy.is_some() && sample_rate.as_usize()? != VAD_SR {
        return Err(format!(
            "batch VAD requires a {VAD_SR} Hz model/frontend rate"
        ));
    }
    let config = BatchConfig::new(
        sample_rate,
        invocation.window_seconds,
        invocation.overlap_seconds,
        invocation.padding,
    )?;
    let native = composition::initialize_runtime(&runtime)?;
    let mut vad = vad_policy
        .map(|policy| {
            composition::vad(
                &package,
                provider,
                Some(&native),
                runtime.plan().intra_threads(),
            )
            .map(|detector| (detector, policy))
            .map_err(|error| format!("vad: {error}"))
        })
        .transpose()?;
    let frontend = composition::frontend_for_package(&package, frontend_mode)
        .map_err(|error| format!("frontend: {error}"))?;
    let decoder_choice = decoder;
    let decoder = match decoder_choice {
        DecoderChoice::Ctc => {
            let decoder = composition::ctc_recognizer(
                &package,
                &runtime,
                &native,
                composition::CtcSelection {
                    precision: ctc_precision.expect("CTC branch resolves CTC precision"),
                    strategy: &strategy,
                },
            )
            .map_err(|error| format!("decoder: {error}"))?;
            projection::emit_ctc_construction_notice(&decoder);
            projection::emit_unverified_cuda_assignment(
                runtime.plan(),
                gigaam_recognition::EncoderRole::Ctc,
                decoder.assignment_evidence(),
            );
            decoder
        }
        DecoderChoice::Rnnt => {
            let decoder = composition::rnnt_recognizer(
                &package,
                (&runtime, &native),
                composition::RnntSelection {
                    precision: invocation.precision,
                    heads: rnnt_precision,
                    strategy: &strategy,
                },
            )
            .map_err(|error| format!("RNNT decoder: {error}"))?;
            projection::emit_unverified_cuda_assignment(
                runtime.plan(),
                gigaam_recognition::EncoderRole::Rnnt,
                decoder.assignment_evidence(),
            );
            decoder
        }
    };

    let effective_precision = decoder.encoder_precision();
    let evidence: Option<Arc<EvidenceWriter>> = match &evidence_path {
        Some(path) => Some(Arc::new(open_evidence_writer(
            path,
            &invocation.model,
            &package,
            invocation.evidence_version,
            &strategy,
        )?)),
        None => None,
    };
    if let Some(evidence) = &evidence {
        observations =
            observations.with_evidence(Arc::clone(evidence) as Arc<dyn WindowEvidenceObserver>);
    }

    let mut transcriber = MultiChannelBatchTranscriber::new(MultiChannelBatchSetup::new(
        BatchSetup {
            frontend,
            decoder,
            config,
            control: ExecutionControl::without_deadline(),
            observations,
        },
        options,
    ))?;
    transcriber
        .warmup()
        .map_err(|error| format!("warmup: {error}"))?;
    let loading_elapsed = started.elapsed();

    let audio_scratch = scratch.clone();
    let audio_context = gigaam_audio::AudioContext::new(
        || Ok(()),
        move || {
            audio_scratch
                .create()
                .map(|file| Box::new(file) as Box<dyn gigaam_audio::AudioScratch>)
                .map_err(|error| gigaam_audio::AudioError::Storage(error.to_string()))
        },
    );
    let loaded = crate::audio_io::open_with_context(&invocation.input, audio_context)?;
    let source_rate = loaded.metadata().sample_rate().hertz();
    let mut audio = ReplayAudio::prepare(
        loaded,
        scratch.create().map_err(scratch_error)?,
        config.sample_rate(),
        false,
        || Ok(()),
    )
    .map_err(|error| match error {
        ReplayError::Audio(message) | ReplayError::Cancelled(message) => message,
        ReplayError::Storage(error) => scratch_error(error),
    })?;
    let duration = usize_to_f32(audio.frames()) / u32_to_f32(audio.sample_rate().hertz());
    if let Some(evidence) = &evidence {
        let audio_name = evidence_token(&invocation.input, "audio")?;
        evidence.write_audio_header(EvidenceAudioHeader {
            audio_name: &audio_name,
            sample_rate: audio.sample_rate().hertz(),
            samples: audio.frames(),
            total_seconds: duration,
        })?;
        evidence.write_vad_policy(vad_policy)?;
    }
    let mut records = WordRecords::new(scratch.create().map_err(scratch_error)?, audio.channels())?;
    let observation = vad.as_mut().map(|(detector, policy)| ReplayObservations {
        detector,
        policy: Some(*policy),
        scored: false,
    });
    let inference_started = Instant::now();
    let (selection, timings) = transcriber
        .transcribe_replay(
            &mut audio,
            observation,
            || scratch.create(),
            |channel, word| records.push(channel.index(), word),
        )
        .map_err(|error| error.to_string())?;
    let inference_elapsed = inference_started.elapsed();
    let mut words = records.finish()?;
    drop(audio);
    if let Some(evidence) = &evidence {
        evidence.finish(&selection)?;
    }
    projection::transcribe(
        TranscribeSummary {
            selection: &selection,
            timings,
            duration,
            source_rate,
            config,
            output: invocation.output,
            turn_gap,
            precision: effective_precision,
            rnnt_head_precision: match decoder_choice {
                DecoderChoice::Ctc => None,
                DecoderChoice::Rnnt => {
                    Some(rnnt_precision.unwrap_or(gigaam_recognition::RnntPrecisionSelection::Fp32))
                }
            },
            window_seconds: invocation.window_seconds,
            overlap_seconds: invocation.overlap_seconds,
            loading_elapsed,
            inference_elapsed,
            vad_policy,
        },
        &mut words,
    )
}

fn scratch_space() -> Result<ScratchSpace, String> {
    let directory = std::env::var_os("ASR_BATCH_SCRATCH_DIR").map(PathBuf::from);
    let limit = match std::env::var("ASR_BATCH_SCRATCH_MAX_BYTES") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(format!("ASR_BATCH_SCRATCH_MAX_BYTES: {error}")),
    };
    ScratchSpace::from_settings(directory, limit.as_deref()).map_err(scratch_error)
}

fn scratch_error(error: std::io::Error) -> String {
    format!("batch scratch storage: {error}")
}

struct DecoderAssertions {
    rnnt: bool,
    ctc_precision: bool,
    rnnt_precision: bool,
}

fn selected_decoder(
    variant: Option<gigaam_model_package::VariantId>,
    legacy: DecoderChoice,
    options: DecoderAssertions,
) -> Result<DecoderChoice, String> {
    let DecoderAssertions {
        rnnt: rnnt_asserted,
        ctc_precision,
        rnnt_precision,
    } = options;
    let decoder = match variant {
        Some(variant) => match variant.family() {
            gigaam_model_package::ModelFamily::Ctc if rnnt_asserted => {
                return Err("--rnnt conflicts with CTC variant".into());
            }
            gigaam_model_package::ModelFamily::Ctc => DecoderChoice::Ctc,
            gigaam_model_package::ModelFamily::Rnnt => DecoderChoice::Rnnt,
        },
        None => legacy,
    };
    if decoder == DecoderChoice::Rnnt && ctc_precision {
        return Err("--ctc-precision does not apply to RNN-T".into());
    }
    if decoder == DecoderChoice::Ctc && rnnt_precision {
        return Err("--rnnt-precision requires RNN-T".into());
    }
    Ok(decoder)
}

/// Opens the evidence file and writes its selected version and `model` header lines from the
/// package's own typed frontend and CTC definitions. The subsampling factor is derived, never a
/// hard-coded constant, through the exact function the batch window loop uses internally.
fn open_evidence_writer(
    path: &Path,
    model_path: &Path,
    package: &Package,
    version: EvidenceVersion,
    strategy: &composition::Selection,
) -> Result<EvidenceWriter, String> {
    let model_id = evidence_token(model_path, "model")?;
    let frame_rate = FrameRate::new(f64_to_f32(package.frontend().frames_per_second()))
        .map_err(|error| format!("model: {error}"))?;
    let subsampling = subsampling_factor(
        package.frontend().sample_rate(),
        package.frontend().hop_length(),
        frame_rate,
    )
    .map_err(|error| format!("model: {error}"))?;
    let vocabulary = package
        .ctc_vocabulary()
        .map_err(|error| format!("model: {error}"))?;
    let space = vocabulary
        .iter()
        .position(|piece| piece == package.space_piece());
    EvidenceWriter::create(
        path,
        EvidenceModelHeader {
            model_id: &model_id,
            frames_per_sec: frame_rate.get(),
            blank: package.blank_id(),
            vocab_size: vocabulary.len(),
            space,
            subsampling,
        },
        version,
        evidence_decoding(strategy),
    )
}

fn evidence_output_request(
    enabled: bool,
    version: EvidenceVersion,
) -> gigaam_recognition::strategy::OutputRequest {
    use gigaam_recognition::strategy::{LabelRequest, OutputRequest};
    OutputRequest {
        detail: gigaam_recognition::ScoreDetail::None,
        labels: if !enabled {
            LabelRequest::None
        } else if matches!(version, EvidenceVersion::V3 | EvidenceVersion::V4) {
            LabelRequest::Any
        } else {
            LabelRequest::Kind(gigaam_recognition::FrameLabelKind::GreedyArgmax)
        },
        silence: None,
    }
}

fn evidence_decoding(strategy: &composition::Selection) -> crate::projection::EvidenceDecoding<'_> {
    match strategy {
        composition::Selection::Legacy(mode) => crate::projection::EvidenceDecoding::Builtin(*mode),
        composition::Selection::Registered(prepared) => {
            crate::projection::EvidenceDecoding::Registered(prepared.descriptor())
        }
    }
}

/// Maps every independent CLI output choice to the shared batch channel-selection policy.
fn batch_channel_policy(output: TranscribeOutput) -> BatchChannelPolicy {
    match (output.channels, output.turns) {
        (ChannelOutput::Combined, TurnOutput::Omitted) => BatchChannelPolicy::single_output(),
        (ChannelOutput::Combined, TurnOutput::Included)
        | (ChannelOutput::Split, TurnOutput::Omitted)
        | (ChannelOutput::Split, TurnOutput::Included) => BatchChannelPolicy::separate_channels(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn evidence_admission_requests_labels_without_token_scores() {
        use gigaam_recognition::strategy::LabelRequest;
        use gigaam_recognition::{FrameLabelKind, ScoreDetail};
        for (version, labels) in [
            (
                super::EvidenceVersion::V1,
                LabelRequest::Kind(FrameLabelKind::GreedyArgmax),
            ),
            (
                super::EvidenceVersion::V2,
                LabelRequest::Kind(FrameLabelKind::GreedyArgmax),
            ),
            (super::EvidenceVersion::V3, LabelRequest::Any),
            (super::EvidenceVersion::V4, LabelRequest::Any),
        ] {
            let output = super::evidence_output_request(true, version);
            assert_eq!(output.detail, ScoreDetail::None);
            assert_eq!(output.labels, labels);
        }
    }

    #[test]
    fn variant_selects_family_and_validates_assertions() {
        use super::{DecoderAssertions, DecoderChoice, selected_decoder};
        use gigaam_model_package::VariantId;
        let options = || DecoderAssertions {
            rnnt: false,
            ctc_precision: false,
            rnnt_precision: false,
        };
        assert_eq!(
            selected_decoder(Some(VariantId::V3E2eRnnt), DecoderChoice::Ctc, options())
                .expect("variant selects RNN-T"),
            DecoderChoice::Rnnt
        );
        assert_eq!(
            selected_decoder(None, DecoderChoice::Ctc, options()).expect("legacy default"),
            DecoderChoice::Ctc
        );
        assert!(
            selected_decoder(
                Some(VariantId::V3Ctc),
                DecoderChoice::Rnnt,
                DecoderAssertions {
                    rnnt: true,
                    ..options()
                }
            )
            .is_err()
        );
        assert!(
            selected_decoder(
                Some(VariantId::V3Rnnt),
                DecoderChoice::Ctc,
                DecoderAssertions {
                    ctc_precision: true,
                    ..options()
                }
            )
            .is_err()
        );
        assert!(
            selected_decoder(
                None,
                DecoderChoice::Ctc,
                DecoderAssertions {
                    rnnt_precision: true,
                    ..options()
                }
            )
            .is_err()
        );
    }

    use super::batch_channel_policy;
    use crate::grammar::{ChannelOutput, TranscribeOutput, TurnOutput, WordOutput};
    use gigaam_transcription::BatchChannelPolicy;

    #[test]
    fn cli_output_choices_exhaustively_map_to_the_typed_batch_policy() {
        for (output, expected) in [
            (
                TranscribeOutput {
                    words: WordOutput::Text,
                    channels: ChannelOutput::Combined,
                    turns: TurnOutput::Omitted,
                },
                BatchChannelPolicy::single_output(),
            ),
            (
                TranscribeOutput {
                    words: WordOutput::Text,
                    channels: ChannelOutput::Combined,
                    turns: TurnOutput::Included,
                },
                BatchChannelPolicy::separate_channels(),
            ),
            (
                TranscribeOutput {
                    words: WordOutput::Text,
                    channels: ChannelOutput::Split,
                    turns: TurnOutput::Omitted,
                },
                BatchChannelPolicy::separate_channels(),
            ),
            (
                TranscribeOutput {
                    words: WordOutput::Text,
                    channels: ChannelOutput::Split,
                    turns: TurnOutput::Included,
                },
                BatchChannelPolicy::separate_channels(),
            ),
        ] {
            assert_eq!(batch_channel_policy(output), expected);
        }
    }
}
