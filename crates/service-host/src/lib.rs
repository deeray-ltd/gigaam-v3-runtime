// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.
//
// This file is part of GigaAM v3 Runtime, free software distributed under
// the terms of the GNU Lesser General Public License, either version 3 of the
// License, or (at your option) any later version. See COPYING.LESSER and COPYING
// for the full terms. There is NO WARRANTY, to the extent permitted by law.

//! GigaAM v3 Runtime Service assembly and process entrypoint.

mod admission;
mod api;
pub mod batch;
pub mod batch_file;
mod config;
mod context;
mod health;
mod health_response;
pub mod json;
mod lifecycle;
pub mod live;
mod log;
mod metrics;
#[cfg(test)]
#[path = "../../api-openai/src/openai.rs"]
mod openai;
#[cfg(test)]
#[path = "../../api-openai/src/openai_response.rs"]
mod openai_response;
mod protocol;
#[cfg(test)]
#[path = "../../api-native/src/response.rs"]
mod response;
mod router;
#[cfg(test)]
mod scored_response_test;
mod scratch;
mod telemetry;
pub mod upload;
pub mod wire;
// Exercise adapter terminal and projection code against the controlled host fixtures.
#[cfg(test)]
#[path = "../../api-native/src/stream_response.rs"]
mod stream_response;
#[cfg(test)]
#[path = "ws_tests.rs"]
mod ws;

#[cfg(test)]
extern crate self as gigaam_service_host;

use admission::AdmissionState;
use axum::Router;
use context::ApplicationContext;
use metrics::{RuntimeGaugeSnapshot, RuntimeGaugeSource};
use std::sync::Arc;
use std::time::Duration;
use telemetry::PreparedTelemetry;

pub use admission::{AdmissionRefusal, RequestBodyLimit, ServiceAdmission};
pub use api::{ApiAdapter, ApiOperations, ApiRegistry};
pub use context::{
    ServiceApplicationParameters, ServiceCapabilities, ServiceCapabilitiesParameters,
    ServicePolicy, ServicePolicyParameters,
};

/// Runs the service with the API and VAD implementations linked by its executable.
pub fn run_with_registries(vad: gigaam_recognition::VadRegistry, apis: &ApiRegistry) {
    run_with_strategy_registries(
        vad,
        apis,
        gigaam_recognition::strategy::StrategyRegistry::with_builtins(),
    );
}

/// Runs with the linked API, VAD and decoding strategy providers.
pub fn run_with_strategy_registries(
    vad: gigaam_recognition::VadRegistry,
    apis: &ApiRegistry,
    strategies: gigaam_recognition::strategy::StrategyRegistry,
) {
    lifecycle::run_process(
        vad,
        apis,
        strategies,
        |parameters, metrics, telemetry, adapter| {
            ServiceApplication::assemble_prepared(parameters, metrics, telemetry, adapter)
                .map(ServiceApplication::into_process_parts)
        },
    );
}

/// The facade-owned dynamic gauge reader deliberately samples runtime truth only at scrape time.
struct ServiceRuntimeGaugeSource {
    admission: Arc<AdmissionState>,
    scheduler: Arc<gigaam_recognition::ExecutionScheduler>,
    family: gigaam_model_package::ModelFamily,
}

impl RuntimeGaugeSource for ServiceRuntimeGaugeSource {
    fn snapshot(&self) -> RuntimeGaugeSnapshot {
        RuntimeGaugeSnapshot {
            available_http: self.admission.available_http(),
            available_ws: self.admission.available_ws(),
            ctc_pending: if self.family == gigaam_model_package::ModelFamily::Ctc {
                Some(self.scheduler.pending())
            } else {
                None
            },
            rnnt_pending: if self.family == gigaam_model_package::ModelFamily::Rnnt {
                Some(self.scheduler.pending())
            } else {
                None
            },
        }
    }
}

/// A fully validated, independently runnable service application.
pub struct ServiceApplication {
    router: Router,
    admission: Arc<admission::AdmissionState>,
}

/// Fully validated assembly state after telemetry has started but before route ownership exists.
struct StartedAssembly {
    context: Arc<ApplicationContext>,
    admission: Arc<AdmissionState>,
    metrics: Arc<metrics::Metrics>,
    producer: telemetry::TelemetryProducer,
    request_timeout: Duration,
    upload_timeout: Duration,
    request_body_limit: RequestBodyLimit,
}

/// Assembly inputs that remain unstarted until every fail-first boundary has accepted them.
struct UnstartedAssembly {
    capabilities: ServiceCapabilities,
    policy: ServicePolicy,
    admission_settings: ServiceAdmission,
    request_body_limit: RequestBodyLimit,
    metrics: Arc<metrics::Metrics>,
    telemetry: PreparedTelemetry,
}

impl ServiceApplication {
    /// Assembles private runtime context and route adapters from cohesive validated inputs.
    pub fn assemble(
        parameters: ServiceApplicationParameters,
        apis: &ApiRegistry,
    ) -> Result<Self, String> {
        let (capabilities, policy, admission, request_body_limit) =
            parameters.into_assembly_parts();
        let adapter = apis.select(admission.api_mode())?;
        let metrics = Arc::new(metrics::Metrics::new(
            admission.max_http(),
            admission.max_ws(),
        ));
        let telemetry = PreparedTelemetry::prepare(&admission, Arc::clone(&metrics))?;
        Self::assemble_parts(
            capabilities,
            policy,
            admission,
            request_body_limit,
            metrics,
            telemetry,
            adapter,
        )
    }

    fn assemble_prepared(
        parameters: ServiceApplicationParameters,
        metrics: Arc<metrics::Metrics>,
        telemetry: PreparedTelemetry,
        adapter: &dyn ApiAdapter,
    ) -> Result<Self, String> {
        let (capabilities, policy, admission, request_body_limit) =
            parameters.into_assembly_parts();
        Self::assemble_parts(
            capabilities,
            policy,
            admission,
            request_body_limit,
            metrics,
            telemetry,
            adapter,
        )
    }

    fn assemble_parts(
        capabilities: ServiceCapabilities,
        policy: ServicePolicy,
        admission_settings: ServiceAdmission,
        request_body_limit: RequestBodyLimit,
        metrics: Arc<metrics::Metrics>,
        telemetry: PreparedTelemetry,
        adapter: &dyn ApiAdapter,
    ) -> Result<Self, String> {
        Self::assemble_parts_with(
            UnstartedAssembly {
                capabilities,
                policy,
                admission_settings,
                request_body_limit,
                metrics,
                telemetry,
            },
            PreparedTelemetry::start,
            |started| Self::assemble_started(started, adapter),
        )
    }

    /// Keeps validation, telemetry launch, and route ownership in their required fail-first order.
    fn assemble_parts_with(
        unstarted: UnstartedAssembly,
        start_telemetry: impl FnOnce(PreparedTelemetry) -> Result<telemetry::TelemetryProducer, String>,
        continue_after_start: impl FnOnce(StartedAssembly) -> Result<Self, String>,
    ) -> Result<Self, String> {
        let UnstartedAssembly {
            capabilities,
            policy,
            admission_settings,
            request_body_limit,
            metrics,
            telemetry,
        } = unstarted;
        let request_timeout = admission_settings.request_timeout();
        let upload_timeout = admission_settings.upload_timeout();
        let admission = Arc::new(AdmissionState::new(&admission_settings)?);
        let context = Arc::new(ApplicationContext::new(capabilities, policy)?);
        if !telemetry.matches_admission(&admission_settings, admission.as_ref()) {
            return Err("telemetry capacity does not match admission".into());
        }
        let producer = start_telemetry(telemetry)?;
        continue_after_start(StartedAssembly {
            context,
            admission,
            metrics,
            producer,
            request_timeout,
            upload_timeout,
            request_body_limit,
        })
    }

    /// Constructs route state only after every shared assembly boundary has succeeded.
    fn assemble_started(
        started: StartedAssembly,
        adapter: &dyn ApiAdapter,
    ) -> Result<Self, String> {
        let StartedAssembly {
            context,
            admission,
            metrics,
            producer,
            request_timeout,
            upload_timeout,
            request_body_limit,
        } = started;
        let gauges: Arc<dyn RuntimeGaugeSource> = Arc::new(ServiceRuntimeGaugeSource {
            admission: Arc::clone(&admission),
            scheduler: Arc::clone(&context.capabilities.scheduler),
            family: context.capabilities.pack.variant().family(),
        });
        let health = health::HealthState::new(
            Arc::clone(&admission),
            Arc::clone(&context.capabilities.scheduler),
            health_response::HealthProjection::new(
                context.capabilities.provider,
                context.capabilities.pack.variant(),
            ),
        );
        let routes = adapter.routes(ApiOperations {
            batch: batch::BatchService::new(batch::HttpStateParameters {
                context: Arc::clone(&context),
                admission: Arc::clone(&admission),
                metrics: Arc::clone(&metrics),
                telemetry: producer.clone(),
                request_timeout,
                upload_timeout,
                request_body_limit,
            })?,
            live: live::LiveService::new(
                Arc::clone(&context),
                Arc::clone(&admission),
                Arc::clone(&metrics),
                producer,
            ),
        });
        let router = router::router(routes, health, metrics::MetricsState::new(metrics, gauges));
        Ok(Self { router, admission })
    }

    /// Transfers the complete HTTP/WebSocket application to an embedding runtime or test.
    pub fn into_router(self) -> Router {
        self.router
    }

    pub(crate) fn into_process_parts(self) -> (Router, Arc<admission::AdmissionState>) {
        (self.router, self.admission)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        PreparedTelemetry, RequestBodyLimit, ServiceAdmission, ServiceApplication,
        ServiceApplicationParameters, ServiceCapabilities, ServiceCapabilitiesParameters,
        ServicePolicy, ServicePolicyParameters,
    };
    use gigaam_audio::{FeatureMatrixView, FrontendMode, FrontendProcessor, SampleRate};
    use gigaam_model_package::VariantPackage;
    use gigaam_recognition::{Decoded, Device, ExecutionScheduler, FrameRate, WindowDecoder};
    use gigaam_transcription::{ObservationMode, WindowTiming, WindowTimingObserver};

    struct NativeFixtureApi;

    impl super::ApiAdapter for NativeFixtureApi {
        fn name(&self) -> &'static str {
            "native"
        }

        fn routes(&self, operations: super::ApiOperations) -> axum::Router {
            crate::batch::native_test_routes(operations.batch)
        }
    }

    fn native_fixture_apis() -> Result<super::ApiRegistry, String> {
        let mut apis = super::ApiRegistry::default();
        apis.register_file_formats(
            NativeFixtureApi,
            gigaam_audio::FileDecoders::new(vec![std::sync::Arc::new(gigaam_format_wav::Wave)])?,
        )?;
        Ok(apis)
    }

    struct ProbeApi;

    impl super::ApiAdapter for ProbeApi {
        fn name(&self) -> &'static str {
            "probe"
        }

        fn routes(&self, operations: super::ApiOperations) -> axum::Router {
            let variant = operations.batch.variant().as_str();
            axum::Router::new().route("/probe", axum::routing::get(move || async move { variant }))
        }
    }

    #[tokio::test]
    async fn selected_linked_adapter_uses_the_common_application() -> Result<(), String> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::{TcpListener, TcpStream};

        let fixture = assembly_fixture()?;
        let parameters = || -> Result<_, String> {
            let (capabilities, policy, admission, limit) =
                valid_parameters(&fixture, ObservationMode::disabled())?.into_assembly_parts();
            Ok(ServiceApplicationParameters::new(
                capabilities,
                policy,
                admission.with_api_mode("probe")?,
                limit,
            ))
        };
        let mut apis = native_fixture_apis()?;
        let unavailable = ServiceApplication::assemble(parameters()?, &apis);
        assert!(
            matches!(unavailable, Err(error) if error.contains("probe") && error.contains("unavailable"))
        );
        apis.register(ProbeApi)?;
        assert_eq!(
            apis.register(ProbeApi),
            Err("duplicate API family: probe".into())
        );
        let service = ServiceApplication::assemble(parameters()?, &apis)?.into_router();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|error| error.to_string())?;
        let address = listener.local_addr().map_err(|error| error.to_string())?;
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            axum::serve(listener, service)
                .with_graceful_shutdown(async {
                    let _ = stopped.await;
                })
                .await
        });
        let requests = async {
            for (target, status, body) in [
                ("/probe", "200", fixture.pack.variant().as_str()),
                ("/health", "200", fixture.pack.variant().as_str()),
                ("/v1/transcribe", "404", ""),
            ] {
                let mut client = TcpStream::connect(address)
                    .await
                    .map_err(|error| error.to_string())?;
                client
                    .write_all(
                        format!(
                            "GET {target} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .await
                    .map_err(|error| error.to_string())?;
                let mut response = String::new();
                client
                    .read_to_string(&mut response)
                    .await
                    .map_err(|error| error.to_string())?;
                assert!(
                    response.starts_with(&format!("HTTP/1.1 {status}")),
                    "{target}: {response}"
                );
                assert!(response.contains(body), "{target}: {response}");
            }
            Ok::<(), String>(())
        }
        .await;
        let _ = stop.send(());
        server
            .await
            .map_err(|error| error.to_string())?
            .map_err(|error| error.to_string())?;
        requests
    }
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    static NEXT_ASSEMBLY_FIXTURE: AtomicU64 = AtomicU64::new(0);

    /// Test-owned package assets provide a fully validated frontend for facade assembly only.
    struct AssemblyPackage {
        root: PathBuf,
    }

    impl AssemblyPackage {
        fn new() -> Result<Self, String> {
            let sequence = NEXT_ASSEMBLY_FIXTURE.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "gigaam-service-assembly-{}-{sequence}",
                std::process::id()
            ));
            fs::create_dir(&root)
                .map_err(|error| format!("create service assembly package: {error}"))?;
            let package = Self { root };
            fs::write(
                package.root.join("config.kv"),
                include_str!("../../../model/config.kv"),
            )
            .map_err(|error| format!("write service assembly configuration: {error}"))?;
            Ok(package)
        }

        fn path(&self) -> &Path {
            &self.root
        }

        fn write_f32_asset(
            &self,
            name: &str,
            dimensions: &[usize],
            values: &[f32],
        ) -> Result<(), String> {
            let expected = dimensions.iter().try_fold(1_usize, |total, dimension| {
                total
                    .checked_mul(*dimension)
                    .ok_or_else(|| "test frontend dimensions overflow usize".to_owned())
            })?;
            if values.len() != expected {
                return Err(format!(
                    "test frontend asset {name} has {} values, expected {expected}",
                    values.len()
                ));
            }
            let dimension_count = u32::try_from(dimensions.len())
                .map_err(|_| "test frontend dimension count exceeds u32".to_owned())?;
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&dimension_count.to_le_bytes());
            for dimension in dimensions {
                let dimension = u32::try_from(*dimension)
                    .map_err(|_| "test frontend dimension exceeds u32".to_owned())?;
                bytes.extend_from_slice(&dimension.to_le_bytes());
            }
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            fs::write(self.root.join(name), bytes)
                .map_err(|error| format!("write test frontend asset {name}: {error}"))
        }
    }

    impl Drop for AssemblyPackage {
        fn drop(&mut self) {
            if let Err(error) = fs::remove_dir_all(&self.root) {
                panic!(
                    "test-owned service assembly package cleanup must succeed for {}: {error}",
                    self.root.display()
                );
            }
        }
    }

    pub(crate) struct AssemblyFixture {
        _package: AssemblyPackage,
        pub(crate) pack: Arc<VariantPackage>,
        pub(crate) frontend: Arc<FrontendProcessor>,
    }

    impl AssemblyFixture {
        /// A regular placeholder is selected by package validation, never passed to native ORT.
        pub(crate) fn write_injected_vad_asset(&self) -> Result<(), String> {
            let name = "silero_vad.onnx";
            fs::write(
                self._package.path().join(name),
                b"injected detector fixture",
            )
            .map_err(|error| format!("write injected VAD asset: {error}"))
        }
    }

    fn test_weight_values(length: usize, asset: &str) -> Result<Vec<f32>, String> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(length)
            .map_err(|_| format!("reserve test frontend {asset} values"))?;
        values.resize(length, 1.0);
        Ok(values)
    }

    pub(crate) fn assembly_fixture() -> Result<AssemblyFixture, String> {
        assembly_fixture_at_rate(16000)
    }

    pub(crate) fn assembly_fixture_at_rate(rate: u32) -> Result<AssemblyFixture, String> {
        let package = AssemblyPackage::new()?;
        let rate_fps = f64::from(rate) / 640.0;
        let config = format!(
            "format_version=3\nvariant=v3_ctc\nartifact_format=onnx\nsample_rate={rate}\nn_mels=64\nhop_length=160\nwin_length=320\nn_fft=320\ncenter=false\nlog_clamp_min=1e-09\nlog_clamp_max=1000000000\nsubsampling_factor=4\nframes_per_sec={rate_fps}\nfrontend.window=stft_window.f32\nfrontend.filterbank=mel_fbank.f32\ntokenizer.kind=characters\ntokenizer.vocab=vocab.txt\ntokenizer.vocab_size=2\ntokenizer.blank_id=2\nctc.encoder_fp32=encoder.onnx\nctc.input_names=features,feature_lengths\nctc.output_names=log_probs,encoded_lengths\nctc.out_dim=3\nctc.out_layout=t_d\nvad.model=silero_vad.onnx\n"
        );
        fs::write(package.path().join("config.kv"), config)
            .map_err(|error| format!("write fixture model rate: {error}"))?;
        let pack = Arc::new(
            VariantPackage::open(package.path())
                .map_err(|error| format!("open service assembly package: {error}"))?,
        );
        let definition = pack.frontend();
        let frequency_bins = definition
            .n_fft()
            .checked_div(2)
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| "test frontend frequency bins overflow usize".to_owned())?;
        let filterbank_values = frequency_bins
            .checked_mul(definition.n_mels())
            .ok_or_else(|| "test frontend filterbank values overflow usize".to_owned())?;
        let window = test_weight_values(definition.n_fft(), "window")?;
        let filterbank = test_weight_values(filterbank_values, "filterbank")?;
        package.write_f32_asset("stft_window.f32", &[definition.n_fft()], &window)?;
        package.write_f32_asset(
            "mel_fbank.f32",
            &[frequency_bins, definition.n_mels()],
            &filterbank,
        )?;
        let weights = pack
            .frontend_weights()
            .map_err(|error| format!("load service assembly frontend weights: {error}"))?;
        let frontend = Arc::new(FrontendProcessor::new(
            definition,
            weights,
            FrontendMode::Scalar,
        )?);
        Ok(AssemblyFixture {
            _package: package,
            pack,
            frontend,
        })
    }

    struct IdleDecoder;

    impl WindowDecoder for IdleDecoder {
        fn silence_capability(&self) -> gigaam_recognition::SilenceCapability {
            gigaam_recognition::SilenceCapability::LegacyBlank
        }
        fn frame_rate(&self) -> FrameRate {
            FrameRate::new(25.0).expect("the fixed assembly decoder frame rate is positive")
        }

        fn decode(&mut self, features: FeatureMatrixView<'_>) -> Result<Decoded, String> {
            Decoded::new(
                Vec::new(),
                vec![false; features.frames()],
                features.frames(),
                0.0,
            )
        }
    }

    struct RecordingWindowObserver {
        records: Mutex<Vec<WindowTiming>>,
    }

    impl RecordingWindowObserver {
        fn count(&self) -> usize {
            match self.records.lock() {
                Ok(records) => records.len(),
                Err(_) => panic!("caller observation records must not be poisoned"),
            }
        }
    }

    impl WindowTimingObserver for RecordingWindowObserver {
        fn observe(&self, observation: WindowTiming) {
            match self.records.lock() {
                Ok(mut records) => records.push(observation),
                Err(_) => panic!("caller observation records must not be poisoned"),
            }
        }
    }

    pub(crate) fn service_policy(
        sample_rate: SampleRate,
        observations: ObservationMode,
    ) -> Result<ServicePolicy, String> {
        ServicePolicy::new(ServicePolicyParameters {
            model_sample_rate: sample_rate,
            window_seconds: 1.0,
            overlap_seconds: 0.0,
            dedup_default: true,
            dedup_window_samples: 1,
            dedup_threshold: 0.99,
            observations,
            backchannel_max_seconds: 0.0,
        })
    }

    pub(crate) fn service_capabilities(
        fixture: &AssemblyFixture,
    ) -> Result<ServiceCapabilities, String> {
        ServiceCapabilities::new(ServiceCapabilitiesParameters {
            native_runtime: None,
            pack: Arc::clone(&fixture.pack),
            frontend: Arc::clone(&fixture.frontend),
            scheduler: Arc::new(ExecutionScheduler::spawn(IdleDecoder)),
            provider: Device::Cpu,
            intra_threads: None,
        })
    }

    fn valid_parameters(
        fixture: &AssemblyFixture,
        observations: ObservationMode,
    ) -> Result<ServiceApplicationParameters, String> {
        let admission = ServiceAdmission::new(1, 1, Duration::from_secs(1))?;
        Ok(ServiceApplicationParameters::new(
            service_capabilities(fixture)?,
            service_policy(fixture.frontend.sample_rate(), observations)?,
            admission,
            RequestBodyLimit::new(8_192)?,
        ))
    }

    pub(crate) fn pcm16_wav_silence(sample_rate: u32, frames: usize) -> Result<Vec<u8>, String> {
        let data_length = frames
            .checked_mul(2)
            .ok_or_else(|| "test WAV data length overflows usize".to_owned())?;
        let data_length = u32::try_from(data_length)
            .map_err(|_| "test WAV data length exceeds u32".to_owned())?;
        let riff_length = data_length
            .checked_add(36)
            .ok_or_else(|| "test WAV RIFF length overflows u32".to_owned())?;
        let byte_rate = sample_rate
            .checked_mul(2)
            .ok_or_else(|| "test WAV byte rate overflows u32".to_owned())?;
        let reserve = usize::try_from(data_length)
            .map_err(|_| "test WAV data length does not fit usize".to_owned())?
            .checked_add(44)
            .ok_or_else(|| "test WAV buffer length overflows usize".to_owned())?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(reserve)
            .map_err(|_| "reserve test WAV payload".to_owned())?;
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_length.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_length.to_le_bytes());
        bytes.resize(reserve, 0);
        Ok(bytes)
    }

    #[test]
    fn synthetic_service_refuses_native_vad_without_runtime_capability() -> Result<(), String> {
        let fixture = assembly_fixture()?;
        let capabilities = service_capabilities(&fixture)?;
        assert_eq!(
            capabilities
                .native_runtime()
                .expect_err("native VAD requires a runtime"),
            "native runtime capability is required for VAD"
        );
        Ok(())
    }

    #[test]
    fn facade_assembly_refuses_policy_frontend_rate_mismatch_before_routes_exist()
    -> Result<(), String> {
        let fixture = assembly_fixture()?;
        let policy_rate = SampleRate::new(8_000)?;
        assert_ne!(
            fixture.frontend.sample_rate(),
            policy_rate,
            "the assembly fixture must exercise distinct policy and frontend rates"
        );
        let capabilities = ServiceCapabilities::new(ServiceCapabilitiesParameters {
            native_runtime: None,
            pack: Arc::clone(&fixture.pack),
            frontend: Arc::clone(&fixture.frontend),
            scheduler: Arc::new(ExecutionScheduler::spawn(IdleDecoder)),
            provider: Device::Cpu,
            intra_threads: None,
        })?;
        let policy = ServicePolicy::new(ServicePolicyParameters {
            model_sample_rate: policy_rate,
            window_seconds: 1.0,
            overlap_seconds: 0.0,
            dedup_default: true,
            dedup_window_samples: 1,
            dedup_threshold: 0.99,
            observations: ObservationMode::disabled(),
            backchannel_max_seconds: 0.0,
        })?;
        let admission = ServiceAdmission::new(1, 1, Duration::from_secs(1))?;
        let request_body_limit = RequestBodyLimit::new(1)?;
        let result = ServiceApplication::assemble(
            ServiceApplicationParameters::new(capabilities, policy, admission, request_body_limit),
            &native_fixture_apis()?,
        );
        let error = match result {
            Ok(_) => {
                return Err(
                    "a policy/frontend mismatch must refuse before a route application is returned"
                        .into(),
                );
            }
            Err(error) => error,
        };
        assert_eq!(error, "service policy sample rate must match the frontend");
        Ok(())
    }

    #[test]
    fn common_assembly_refusals_stop_before_telemetry_start_or_route_construction()
    -> Result<(), String> {
        use std::sync::atomic::AtomicUsize;

        let fixture = assembly_fixture()?;

        let invalid_context_admission = ServiceAdmission::new(1, 1, Duration::from_secs(1))?;
        let invalid_context_metrics = Arc::new(crate::metrics::Metrics::new(1, 1));
        let invalid_context_telemetry = PreparedTelemetry::prepare(
            &invalid_context_admission,
            Arc::clone(&invalid_context_metrics),
        )?;
        let invalid_context_starts = AtomicUsize::new(0);
        let invalid_context_routes = AtomicUsize::new(0);
        let invalid_context = ServiceApplication::assemble_parts_with(
            super::UnstartedAssembly {
                capabilities: service_capabilities(&fixture)?,
                policy: service_policy(SampleRate::new(8_000)?, ObservationMode::disabled())?,
                admission_settings: invalid_context_admission,
                request_body_limit: RequestBodyLimit::new(8_192)?,
                metrics: invalid_context_metrics,
                telemetry: invalid_context_telemetry,
            },
            |telemetry| {
                invalid_context_starts.fetch_add(1, Ordering::Relaxed);
                telemetry.start()
            },
            |_| {
                invalid_context_routes.fetch_add(1, Ordering::Relaxed);
                Err("route construction must not follow an invalid context".to_owned())
            },
        );
        let invalid_context_error = match invalid_context {
            Ok(_) => return Err("invalid context must refuse common assembly".to_owned()),
            Err(error) => error,
        };
        assert_eq!(
            invalid_context_error,
            "service policy sample rate must match the frontend"
        );
        assert_eq!(invalid_context_starts.load(Ordering::Relaxed), 0);
        assert_eq!(invalid_context_routes.load(Ordering::Relaxed), 0);

        let mismatch_admission = ServiceAdmission::new(1, 1, Duration::from_secs(1))?;
        let mismatched_preparation_admission = ServiceAdmission::new(2, 1, Duration::from_secs(1))?;
        let mismatch_metrics = Arc::new(crate::metrics::Metrics::new(1, 1));
        let mismatched_telemetry = PreparedTelemetry::prepare(
            &mismatched_preparation_admission,
            Arc::clone(&mismatch_metrics),
        )?;
        let mismatch_starts = AtomicUsize::new(0);
        let mismatch_routes = AtomicUsize::new(0);
        let mismatch = ServiceApplication::assemble_parts_with(
            super::UnstartedAssembly {
                capabilities: service_capabilities(&fixture)?,
                policy: service_policy(
                    fixture.frontend.sample_rate(),
                    ObservationMode::disabled(),
                )?,
                admission_settings: mismatch_admission,
                request_body_limit: RequestBodyLimit::new(8_192)?,
                metrics: mismatch_metrics,
                telemetry: mismatched_telemetry,
            },
            |telemetry| {
                mismatch_starts.fetch_add(1, Ordering::Relaxed);
                telemetry.start()
            },
            |_| {
                mismatch_routes.fetch_add(1, Ordering::Relaxed);
                Err("route construction must not follow a telemetry mismatch".to_owned())
            },
        );
        let mismatch_error = match mismatch {
            Ok(_) => return Err("telemetry mismatch must refuse common assembly".to_owned()),
            Err(error) => error,
        };
        assert_eq!(
            mismatch_error,
            "telemetry capacity does not match admission"
        );
        assert_eq!(mismatch_starts.load(Ordering::Relaxed), 0);
        assert_eq!(mismatch_routes.load(Ordering::Relaxed), 0);

        let launch_admission = ServiceAdmission::new(1, 1, Duration::from_secs(1))?;
        let launch_metrics = Arc::new(crate::metrics::Metrics::new(1, 1));
        let launch_telemetry =
            PreparedTelemetry::prepare(&launch_admission, Arc::clone(&launch_metrics))?;
        let launch_starts = AtomicUsize::new(0);
        let launch_routes = AtomicUsize::new(0);
        let launcher_refusal = ServiceApplication::assemble_parts_with(
            super::UnstartedAssembly {
                capabilities: service_capabilities(&fixture)?,
                policy: service_policy(
                    fixture.frontend.sample_rate(),
                    ObservationMode::disabled(),
                )?,
                admission_settings: launch_admission,
                request_body_limit: RequestBodyLimit::new(8_192)?,
                metrics: launch_metrics,
                telemetry: launch_telemetry,
            },
            |telemetry| {
                launch_starts.fetch_add(1, Ordering::Relaxed);
                telemetry.refuse_start_for_test()
            },
            |_| {
                launch_routes.fetch_add(1, Ordering::Relaxed);
                Err("route construction must not follow launcher refusal".to_owned())
            },
        );
        let launcher_error = match launcher_refusal {
            Ok(_) => return Err("launcher refusal must refuse common assembly".to_owned()),
            Err(error) => error,
        };
        assert_eq!(launcher_error, "controlled telemetry launcher refusal");
        assert_eq!(launch_starts.load(Ordering::Relaxed), 1);
        assert_eq!(launch_routes.load(Ordering::Relaxed), 0);
        Ok(())
    }

    #[tokio::test]
    async fn public_assembly_keeps_the_caller_observer_on_a_real_loopback_batch_request()
    -> Result<(), String> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::{TcpListener, TcpStream};

        let fixture = assembly_fixture()?;
        let observer = Arc::new(RecordingWindowObserver {
            records: Mutex::new(Vec::new()),
        });
        let router = ServiceApplication::assemble(
            valid_parameters(&fixture, ObservationMode::enabled(observer.clone()))?,
            &native_fixture_apis()?,
        )?
        .into_router();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|error| format!("bind service loopback listener: {error}"))?;
        let address = listener
            .local_addr()
            .map_err(|error| format!("read service loopback listener address: {error}"))?;
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    shutdown_rx
                        .await
                        .expect("the service loopback test sends one shutdown signal");
                })
                .await
        });

        let body = pcm16_wav_silence(fixture.frontend.sample_rate().hertz(), 640)?;
        let mut client = TcpStream::connect(address)
            .await
            .map_err(|error| format!("connect service loopback client: {error}"))?;
        let request = format!(
            "POST /v1/transcribe?ext=wav HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\nx-request-id: caller-observer\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        client
            .write_all(request.as_bytes())
            .await
            .map_err(|error| format!("write service loopback request headers: {error}"))?;
        client
            .write_all(&body)
            .await
            .map_err(|error| format!("write service loopback request body: {error}"))?;
        let mut response = Vec::new();
        client
            .read_to_end(&mut response)
            .await
            .map_err(|error| format!("read service loopback response: {error}"))?;
        let response = String::from_utf8(response)
            .map_err(|error| format!("service loopback response must be UTF-8: {error}"))?;
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "the public service facade must preserve successful batch response status: {response}"
        );
        assert!(
            response.contains("x-request-id: caller-observer"),
            "the public service facade must preserve the caller request identifier: {response}"
        );
        assert_eq!(
            observer.count(),
            1,
            "the caller observer must receive the successful production batch window"
        );

        shutdown_tx
            .send(())
            .map_err(|_| "service loopback listener shutdown receiver dropped".to_owned())?;
        let stopped = server
            .await
            .map_err(|error| format!("service loopback server task failed: {error}"))?;
        stopped.map_err(|error| format!("service loopback server failed: {error}"))?;
        Ok(())
    }
}
