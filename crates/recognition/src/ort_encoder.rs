// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.
//
// This file is part of GigaAM v3 Runtime, free software distributed under
// the terms of the GNU Lesser General Public License, either version 3 of the
// License, or (at your option) any later version. See COPYING.LESSER and COPYING
// for the full terms. There is NO WARRANTY, to the extent permitted by law.

//! ONNX Runtime encoder sessions for the one resolved execution-provider plan.

use crate::NativeRuntime;
use crate::contracts::Encoder;
use crate::native_output::{
    ExpectedCardinality, NativeOutputRole, validate_f16_output, validate_f32_output,
};
use crate::ort_assignment::{self, CudaAssignmentEvidence};
#[cfg(feature = "cuda")]
use crate::provider::CudaArena;
use crate::provider::{Device, EncoderRole, ProviderPlan};
use gigaam_audio::FeatureMatrixView;
use gigaam_model_package::{
    EncoderArtifact, EncoderPrecision, ModelFamily, ModelPackage, OutputLayout, VariantPackage,
};
#[cfg(feature = "cuda")]
use ort::ep::CUDA;
#[cfg(feature = "cuda")]
use ort::ep::cuda::ConvAlgorithmSearch;
use ort::session::{Session, SessionOutputs};
use ort::value::{Tensor, TensorElementType};

/// One native encoder session built for one exact provider plan.
pub struct OrtEncoder {
    session: Session,
    in_names: [String; 2],
    out_name: String,
    ctc_length_name: Option<String>,
    out_dim: usize,
    /// `false` is `[1, time, dimension]`; `true` is `[1, dimension, time]`.
    dimension_first: bool,
    precision: EncoderPrecision,
    assignment_evidence: Option<CudaAssignmentEvidence>,
}

impl OrtEncoder {
    /// Opens the selected CTC encoder artifact for one resolved provider plan.
    pub fn ctc(
        pack: &ModelPackage,
        runtime: &NativeRuntime,
        plan: &ProviderPlan,
        precision: EncoderPrecision,
    ) -> Result<Self, String> {
        check_artifact_format(pack.artifact_format(), plan)?;
        let artifact = pack
            .ctc_encoder(precision)
            .map_err(|error| error.to_string())?;
        Self::open(artifact, runtime, plan, EncoderRole::Ctc)
    }

    /// Opens the selected RNN-T encoder artifact for one resolved provider plan.
    pub fn rnnt(
        pack: &ModelPackage,
        runtime: &NativeRuntime,
        plan: &ProviderPlan,
        precision: EncoderPrecision,
    ) -> Result<Self, String> {
        check_artifact_format(pack.artifact_format(), plan)?;
        let artifact = pack
            .rnnt_encoder(precision)
            .map_err(|error| error.to_string())?;
        Self::open(artifact, runtime, plan, EncoderRole::Rnnt)
    }

    /// Opens the encoder declared by a selected V3 package.
    pub fn variant(
        pack: &VariantPackage,
        runtime: &NativeRuntime,
        plan: &ProviderPlan,
        precision: EncoderPrecision,
    ) -> Result<Self, String> {
        check_artifact_format(pack.artifact_format(), plan)?;
        let role = match pack.variant().family() {
            ModelFamily::Ctc => EncoderRole::Ctc,
            ModelFamily::Rnnt => EncoderRole::Rnnt,
        };
        let artifact = pack.encoder(precision).map_err(|error| error.to_string())?;
        Self::open(artifact, runtime, plan, role)
    }

    /// Opens one typed encoder artifact only through its declared process role.
    fn open(
        artifact: EncoderArtifact,
        runtime: &NativeRuntime,
        plan: &ProviderPlan,
        role: EncoderRole,
    ) -> Result<Self, String> {
        let path = artifact.artifact().path();
        let tensor_contract = artifact.tensor_contract();
        let out_dim = artifact.output_dimension();
        let precision = artifact.precision();
        let dimension_first = match artifact.output_layout() {
            OutputLayout::TimeThenDimension => false,
            OutputLayout::DimensionThenTime => true,
        };
        if plan.device() == Device::Cuda {
            plan.preflight_cuda_role(role)?;
        }
        let mut builder =
            Session::builder(runtime.environment()).map_err(|error| error.to_string())?;
        if plan.config.memory_pattern == crate::provider::MemoryPattern::Disabled {
            builder = builder
                .with_memory_pattern(false)
                .map_err(|error| error.to_string())?;
        }
        if let Some(threads) = plan.config.intra_threads {
            builder = builder
                .with_intra_threads(threads.get())
                .map_err(|error| error.to_string())?;
        }

        // CPU uses the built-in CPU provider. CUDA registers only CUDA and deliberately retains
        // CPU placement while assignment evidence is collected; TensorRT alone disables CPU
        // fallback because it has no CUDA-assignment observation contract.
        match plan.device() {
            Device::Cpu => {}
            Device::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    builder = builder
                        .with_config_entry("session.record_ep_graph_assignment_info", "1")
                        .map_err(|error| error.to_string())?
                        .with_execution_providers([Self::cuda_ep(plan.config.cuda_arena)
                            .build()
                            .error_on_failure()])
                        .map_err(|error| error.to_string())?;
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Err(
                        "cuda EP is unavailable in this build; rebuild with --features cuda".into(),
                    );
                }
            }
            Device::Tensorrt => {
                #[cfg(feature = "tensorrt")]
                {
                    let mut tensorrt = ort::ep::TensorRT::default().with_fp16(matches!(
                        precision,
                        EncoderPrecision::Fp16Io32 | EncoderPrecision::Fp16
                    ));
                    if let Some(directory) = &plan.config.tensorrt.cache_dir {
                        tensorrt = tensorrt
                            .with_engine_cache(true)
                            .with_engine_cache_path(directory.display().to_string());
                    }
                    if let Some(profile) = &plan.config.tensorrt.profile {
                        tensorrt = tensorrt
                            .with_profile_min_shapes(profile.min.ort_value())
                            .with_profile_opt_shapes(profile.opt.ort_value())
                            .with_profile_max_shapes(profile.max.ort_value());
                    }
                    builder = builder
                        .with_execution_providers([tensorrt.build().error_on_failure()])
                        .map_err(|error| error.to_string())?
                        .with_disable_cpu_fallback()
                        .map_err(|error| error.to_string())?;
                }
                #[cfg(not(feature = "tensorrt"))]
                {
                    return Err("tensorrt EP requires building with --features tensorrt".into());
                }
            }
        }

        let session = builder
            .commit_from_file(path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let assignment_evidence = match plan.device() {
            Device::Cuda => {
                let evidence = ort_assignment::inspect(&session)?;
                plan.verify_cuda_assignment(role, evidence.fingerprint())?;
                eprintln!(
                    "CUDA encoder {role:?} CPU operator assignments: {:?}",
                    evidence.cpu_operator_types()
                );
                Some(evidence)
            }
            Device::Cpu | Device::Tensorrt => None,
        };
        Ok(Self {
            session,
            in_names: [
                tensor_contract.data_input().to_owned(),
                tensor_contract.length_input().to_owned(),
            ],
            out_name: tensor_contract.data_output().to_owned(),
            ctc_length_name: (role == EncoderRole::Ctc)
                .then(|| tensor_contract.length_output().to_owned()),
            out_dim,
            dimension_first,
            precision,
            assignment_evidence,
        })
    }

    /// CUDA EP configuration. Heuristic convolution search avoids an exhaustive first shape search.
    #[cfg(feature = "cuda")]
    fn cuda_ep(arena: CudaArena) -> CUDA {
        let mut cuda = CUDA::default().with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic);
        if arena == CudaArena::SameAsRequested {
            cuda = cuda.with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested);
        }
        cuda
    }

    /// The selected encoder graph precision, including its native I/O boundary.
    pub const fn precision(&self) -> EncoderPrecision {
        self.precision
    }

    /// Returns owned CUDA graph-assignment evidence after the session passed its startup gate.
    pub const fn assignment_evidence(&self) -> Option<&CudaAssignmentEvidence> {
        self.assignment_evidence.as_ref()
    }
}

pub(crate) enum EncodedRnntWindow {
    F32(Vec<f32>, usize),
    F16(Vec<half::f16>, usize),
}

impl OrtEncoder {
    pub(crate) fn forward_rnnt(
        &mut self,
        features: FeatureMatrixView<'_>,
    ) -> Result<EncodedRnntWindow, String> {
        let mel_bins = features.mel_bins();
        let frames = features.frames();
        let input_frames = if self.ctc_length_name.is_some() {
            features.valid_frames()
        } else {
            frames
        };
        let frame_count = i64::try_from(input_frames)
            .map_err(|_| format!("encoder input length {input_frames} exceeds i64"))?;
        let length_tensor =
            Tensor::from_array(([1usize], vec![frame_count])).map_err(|error| error.to_string())?;
        if self.precision == EncoderPrecision::Fp16 {
            let values: Vec<half::f16> = features
                .values()
                .iter()
                .copied()
                .map(half::f16::from_f32)
                .collect();
            if values.iter().any(|value| !value.is_finite()) {
                return Err("encoder FP16 input contains non-finite or out-of-range values".into());
            }
            let feature_tensor = Tensor::from_array(([1usize, mel_bins, frames], values))
                .map_err(|error| error.to_string())?;
            let outputs = self.session.run(ort::inputs![self.in_names[0].as_str() => feature_tensor, self.in_names[1].as_str() => length_tensor]).map_err(|error| error.to_string())?;
            let (shape, data) = outputs
                .get(self.out_name.as_str())
                .ok_or_else(|| format!("encoder output {} is missing", self.out_name))?
                .try_extract_tensor::<half::f16>()
                .map_err(|error| error.to_string())?;
            validate_f16_output(
                NativeOutputRole::Encoder,
                shape,
                data,
                ExpectedCardinality::ShapeDerived,
            )?;
            let valid = ctc_output_length(&outputs, self.ctc_length_name.as_deref(), input_frames)?;
            let (values, count) =
                reorder_encoder(shape, data, self.out_dim, self.dimension_first, valid)?;
            Ok(EncodedRnntWindow::F16(values, count))
        } else {
            let feature_tensor =
                Tensor::from_array(([1usize, mel_bins, frames], features.values().to_vec()))
                    .map_err(|error| error.to_string())?;
            let outputs = self.session.run(ort::inputs![self.in_names[0].as_str() => feature_tensor, self.in_names[1].as_str() => length_tensor]).map_err(|error| error.to_string())?;
            let (shape, data) = outputs
                .get(self.out_name.as_str())
                .ok_or_else(|| format!("encoder output {} is missing", self.out_name))?
                .try_extract_tensor::<f32>()
                .map_err(|error| error.to_string())?;
            validate_f32_output(
                NativeOutputRole::Encoder,
                shape,
                data,
                ExpectedCardinality::ShapeDerived,
            )?;
            let valid = ctc_output_length(&outputs, self.ctc_length_name.as_deref(), input_frames)?;
            let (values, count) =
                reorder_encoder(shape, data, self.out_dim, self.dimension_first, valid)?;
            Ok(EncodedRnntWindow::F32(values, count))
        }
    }
}

fn ctc_output_length(
    outputs: &SessionOutputs<'_>,
    name: Option<&str>,
    input_frames: usize,
) -> Result<Option<usize>, String> {
    let Some(name) = name else {
        return Ok(None);
    };
    let value = outputs
        .get(name)
        .ok_or_else(|| format!("CTC encoder length output {name} is missing"))?;
    let length = match value.dtype().tensor_type() {
        Some(TensorElementType::Int32) => {
            let (shape, data) = value
                .try_extract_tensor::<i32>()
                .map_err(|e| e.to_string())?;
            i64::from(single_ctc_length(shape, data)?)
        }
        Some(TensorElementType::Int64) => {
            let (shape, data) = value
                .try_extract_tensor::<i64>()
                .map_err(|e| e.to_string())?;
            single_ctc_length(shape, data)?
        }
        _ => {
            return Err(format!(
                "CTC encoder length output {name} must be Int32 or Int64"
            ));
        }
    };
    let frames = usize::try_from(length)
        .map_err(|_| format!("CTC encoder output length {length} is invalid"))?;
    if input_frames == 0 && frames != 0 {
        return Err("CTC encoder returned valid frames for an empty feature input".into());
    }
    Ok(Some(frames))
}

fn single_ctc_length<T: Copy>(shape: &[i64], data: &[T]) -> Result<T, String> {
    match (shape, data) {
        ([] | [1], [length]) => Ok(*length),
        _ => Err(format!(
            "CTC encoder length output must contain one scalar or one vector element, got shape {shape:?}"
        )),
    }
}

/// Copies the valid time prefix from a fully validated native tensor into frame-major storage.
fn reorder_encoder<T: Copy>(
    shape: &[i64],
    data: &[T],
    out_dim: usize,
    dimension_first: bool,
    valid_frames: Option<usize>,
) -> Result<(Vec<T>, usize), String> {
    let dimensions: Vec<usize> = shape
        .iter()
        .map(|&dimension| {
            usize::try_from(dimension)
                .map_err(|_| format!("encoder output dimension {dimension} is invalid"))
        })
        .collect::<Result<_, _>>()?;
    let total_frames = match (dimension_first, dimensions.as_slice()) {
        (false, [1, frames, dimension]) | (true, [1, dimension, frames])
            if *dimension == out_dim =>
        {
            *frames
        }
        _ => {
            return Err(format!(
                "encoder: unexpected output shape {dimensions:?}, expected dimension {out_dim}"
            ));
        }
    };
    let count = valid_frames.unwrap_or(total_frames);
    if count > total_frames {
        return Err(format!(
            "CTC encoder output length {count} exceeds tensor time axis {total_frames}"
        ));
    }
    // Full cardinality validation bounds these products and indices by the native slice.
    let size = count * out_dim;
    if !dimension_first {
        return Ok((data[..size].to_vec(), count));
    }
    let mut values = Vec::with_capacity(size);
    for frame in 0..count {
        for dimension in 0..out_dim {
            values.push(data[dimension * total_frames + frame]);
        }
    }
    Ok((values, count))
}

impl Encoder for OrtEncoder {
    fn out_dim(&self) -> usize {
        self.out_dim
    }
    fn forward(&mut self, features: FeatureMatrixView<'_>) -> Result<(Vec<f32>, usize), String> {
        match self.forward_rnnt(features)? {
            EncodedRnntWindow::F32(values, frames) => Ok((values, frames)),
            EncodedRnntWindow::F16(values, frames) => {
                Ok((values.into_iter().map(f32::from).collect(), frames))
            }
        }
    }
}

fn check_artifact_format(
    format: gigaam_model_package::ArtifactFormat,
    plan: &ProviderPlan,
) -> Result<(), String> {
    use gigaam_model_package::ArtifactFormat;
    match (plan.device(), format) {
        (Device::Tensorrt, ArtifactFormat::TrtEpContext) => Ok(()),
        (Device::Tensorrt, _) => Err("TensorRT requires a prepared EP context package".into()),
        (_, ArtifactFormat::TrtEpContext) => {
            Err("TensorRT EP context package requires TensorRT".into())
        }
        (_, ArtifactFormat::Onnx) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::{reorder_encoder, single_ctc_length};
    use crate::ScoreDetail;
    use crate::ctc;
    use crate::ctc_beam::{CtcBeamInput, CtcBeamOptions, decode};

    #[test]
    fn padded_ctc_rows_do_not_enter_greedy_or_beam() -> Result<(), String> {
        // The valid rows select label 0 followed by blank. The excluded rows would
        // add label 1 to the transcript even at beam width 1.
        let native = [0.0, -20.0, -20.0, -20.0, -20.0, 0.0, -20.0, 0.0, -20.0];
        let (full, frames) = reorder_encoder(&[1, 3, 3], &native, 3, false, None)?;
        let full_tokens = ctc::greedy(&full, frames, 3, 2)?;
        assert_eq!(
            full_tokens.iter().map(crate::Token::id).collect::<Vec<_>>(),
            vec![0, 1]
        );

        let (bounded, frames) = reorder_encoder(&[1, 3, 3], &native, 3, false, Some(2))?;
        let greedy = ctc::greedy(&bounded, frames, 3, 2)?;
        let input = CtcBeamInput::new(
            &bounded,
            frames,
            3,
            CtcBeamOptions {
                blank: 2,
                width: 4,
                detail: ScoreDetail::None,
            },
        )?;
        let beam = decode(&input, || Ok(()))?;
        assert_eq!(greedy, [crate::Token::new(0, 0)]);
        assert_eq!(beam.tokens(), greedy);
        assert_eq!(beam.labels(), [0, 2]);
        Ok(())
    }

    #[test]
    fn dimension_first_prefix_uses_the_physical_time_stride() -> Result<(), String> {
        let native = [0_u32, 1, 2, 10, 11, 12];
        assert_eq!(
            reorder_encoder(&[1, 2, 3], &native, 2, true, Some(2))?,
            (vec![0, 10, 1, 11], 2),
        );
        assert_eq!(
            reorder_encoder(&[1, 2, 3], &native, 2, true, None)?,
            (vec![0, 10, 1, 11, 2, 12], 3),
        );
        assert_eq!(
            reorder_encoder(&[1, 2, 3], &native, 2, true, Some(0))?,
            (vec![], 0),
        );
        assert!(reorder_encoder(&[1, 2, 3], &native, 2, true, Some(4)).is_err());
        Ok(())
    }

    #[test]
    fn a_length_is_one_scalar_or_one_batch_entry() -> Result<(), String> {
        assert_eq!(single_ctc_length(&[], &[0_i32])?, 0);
        assert_eq!(single_ctc_length(&[1], &[2_i64])?, 2);
        for shape in [&[1, 1][..], &[2], &[0]] {
            assert!(single_ctc_length(shape, &[0_i32]).is_err());
        }
        assert!(single_ctc_length::<i32>(&[1], &[]).is_err());
        Ok(())
    }
}
