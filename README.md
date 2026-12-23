# GigaAM Runtime

[![Latest release](https://img.shields.io/github/v/release/deeray-ltd/gigaam-runtime)](https://github.com/deeray-ltd/gigaam-runtime/releases/latest)
[![CI](https://github.com/deeray-ltd/gigaam-runtime/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/deeray-ltd/gigaam-runtime/actions/workflows/ci.yml?query=branch%3Amain)

GigaAM Runtime is a Rust speech-recognition runtime for GigaAM v3 model packages.
It prepares audio, runs a selected ONNX Runtime provider, decodes CTC or RNN-T batch
audio, and serves revisable streaming word and dialog events. Python and a deep-learning
framework are absent from the serving path; ONNX Runtime is loaded dynamically through an
explicit shared-library path.

See the [latest release](https://github.com/deeray-ltd/gigaam-runtime/releases/latest)
for its version, image digests and validation boundaries. This README describes the current
branch; use the documentation at a release tag when deploying that release. Pre-1.0 interfaces
may change.

## What it provides

- HTTP batch transcription through asr-serve, including an OpenAI-compatible transcription/model-list subset.
- WebSocket CTC streaming with tail revisions, stable/final frontiers, and multichannel
  dialog turn patches.
- Offline commands through asr: transcribe, bench, stream, vad, and dialog.
- CPU and CUDA execution, plus TensorRT loading of engines prepared offline.
- RNN-T encoder, prediction and joint use the selected provider, with explicit FP32/FP16 selection.
- Typed V3 single-variant Service package validation; V1/V2 remain available to library and CLI users.
- Bounded Service admission, cooperative HTTP batch cancellation, Prometheus metrics, and
  bounded best-effort runtime access/trace telemetry.

## Package structure

The repository is one modular monolith with seven workspace packages:

| Package | Responsibility |
| --- | --- |
| gigaam-primitives | Dependency-free checked numeric conversions. |
| gigaam-model-package | Versioned package schema, compatibility, and selected asset validation. |
| gigaam-audio | Audio decoding, resampling, channel analysis, and log-mel frontend. |
| gigaam-recognition | Decoders, native-output validation, ONNX Runtime/provider assembly, and scheduling. |
| gigaam-transcription | Batch/stream workflows, revisions, endpointing, channel policy, and dialog reconstruction. |
| gigaam-service | HTTP/WebSocket process, admission, lifecycle, metrics, and telemetry; builds as asr-serve. |
| gigaam-cli | Offline adapter; builds as asr. |

The exact dependency graph and logical ownership are described in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Prerequisites

- Rust 1.98.0 with a C toolchain.
- A valid external GigaAM v3 model package; see [docs/MODELS.md](docs/MODELS.md).
- A regular ONNX Runtime library passed through --ort-dylib or ORT_DYLIB_PATH.
- CUDA/cuDNN and the selected provider libraries for GPU operation.

Weights, vocabularies, frontend tables, and VAD artifacts are not bundled. Their exact
terms remain external to this repository.

## Quick start

~~~sh
cargo build --release --package gigaam-cli --no-default-features --features decoders
cargo build --release --package gigaam-service --no-default-features

export ORT_DYLIB_PATH=/path/to/libonnxruntime.so.1.32.0
export LD_LIBRARY_PATH=/path/to/onnxruntime/lib

# The example package declares variant=v3_ctc.
./target/release/asr transcribe audio.wav --model model --variant v3_ctc --words
./target/release/asr-serve --model model --variant v3_ctc --port 8080

curl --data-binary @audio.wav \
  'http://127.0.0.1:8080/v1/transcribe?model=ctc&words=true'
~~~

The default `ASR_API_MODE=native` serves native HTTP and WebSocket routes. Set
`ASR_API_MODE=openai` to accept OpenAI Python SDK transcription requests at
`/v1/audio/transcriptions` instead of the native API (supported model IDs and fields are
documented in [docs/API.md](docs/API.md)). The SDK bearer token is not authenticated; bind
locally or place the service behind a trusted ingress. This mode supports file transcription
and model listing; OpenAI-compatible SSE and Realtime APIs are not implemented.

This quick start is CPU-only. Default-feature Service and CLI builds select CUDA and require
role-specific verified CTC/RNN-T assignment fingerprints. Explicit
`ASR_CUDA_ASSIGNMENT_POLICY=allow-unverified` is only for collecting initial assignment evidence;
it does not accept CUDA results. See [docs/OPERATIONS.md](docs/OPERATIONS.md) for the exact
role, environment, and evidence rules.

Provider selection is strict: the provider must be compiled into the executable, agree
between command line and environment when both are supplied, and initialize successfully.
CUDA encoder placement follows the existing assignment policy and may include CPU graph
nodes; RNN-T GPU heads disable CPU fallback. TensorRT uses prepared EPContext artifacts,
not serving-time compilation of ordinary ONNX models.

| Precision choice | Behavior |
| --- | --- |
| Default | FP32 encoder and RNN-T heads; CPU execution remains available. |
| `--ctc-precision fp32\|fp16io32\|fp16` or `ASR_CTC_PRECISION` | Select the exact CTC encoder precision; `fp16` uses native FP16 tensor I/O. |
| Service `--ctc-fp16` or CTC CLI `--fp16` | FP16Io32 encoder: FP16 model with FP32 tensor I/O. |
| Service `--rnnt-fp16` or `asr transcribe --rnnt --fp16` | Encoder-only FP16Io32; RNN-T heads stay FP32. |
| `--rnnt-precision fp16` or `ASR_RNNT_PRECISION=fp16` | FP16 RNN-T heads on GPU; V2 uses native FP16 encoder I/O, V1 uses the explicit FP16Io32 boundary conversion. |

The all-role RNN-T choice also accepts `fp32`, requires compatible assets and conflicts
with the legacy encoder-only flag. CLI/environment choices must agree. It applies to
service RNN-T and offline `asr transcribe --rnnt`, not CTC-only commands. Missing FP16
assets refuse rather than silently substituting FP32. CTC selection applies to Service and
CLI `transcribe` (CTC), `bench`, `stream`, and `dialog`. CLI and environment selections
must agree; either conflicts with the applicable legacy CTC flag. RNN-T transcription and
VAD ignore the CTC environment setting. CPU native-FP16 execution remains unverified.
See [API](docs/API.md) and [operations](docs/OPERATIONS.md) for exact configuration rules.

Streaming on the CPU provider at the default 30-second window can be slower than real time
for one stream, depending on the host and `ASR_ORT_THREADS`; measure on the target host
before relying on it, and prefer a CUDA or TensorRT provider for streaming.

## Docker images

Published images are on Docker Hub at [deerayltd/asr](https://hub.docker.com/r/deerayltd/asr)
under explicit provider tags (`deerayltd/asr:0.2.0-cpu`, `0.2.0-cuda`, and `0.2.0-tensorrt`;
there is no `latest` tag). Pin the immutable `@sha256` manifest digest and consult the tested
hardware, native-library, and provider boundaries in the
[0.2.0 release notes](https://github.com/deeray-ltd/gigaam-runtime/releases/tag/v0.2.0).

### Service contract change and rollback (`0.1.1` vs `0.2.0`)

`0.2.0` changes the `asr-serve` Service contract from paired V1/V2 packages to a single
external V3 package (`format_version=3`) selected explicitly with `--variant` or
`ASR_MODEL_VARIANT` (`v3_ctc`, `v3_rnnt`, `v3_e2e_ctc`, or `v3_e2e_rnnt`). Reusing a legacy
`0.1.1` V1/V2 mount with `0.2.0` startup settings—or omitting `ASR_MODEL_VARIANT`—refuses
startup explicitly rather than falling back. Established CLI commands retain V1/V2 support
when `--variant` is omitted. Model and runtime versions remain independent.

- **Selecting and verifying external Word Timing V3 packages:** Both the
  [Word Timing `v0.1.0` checkpoint](https://huggingface.co/YuriyKrasilnikov/GigaAM-v3-E2E-CTC-Word-Timing/tree/f65d47d57634ecf665dc2a70d8cd8dc002c9e27a)
  and the [original E2E CTC snapshot](https://huggingface.co/YuriyKrasilnikov/GigaAM-v3-E2E-CTC-Word-Timing/tree/66affbf151dffe30731883e5540e170ab5af96af)
  declare `variant=v3_e2e_ctc`. Export each offline into its own directory and verify its
  commit and asset digests before mounting (see [docs/MODELS.md](docs/MODELS.md)):

  ~~~sh
  python3 scripts/prepare_gpu_model.py export-hf packs/word-timing-v0.1.0 --revision v0.1.0
  python3 scripts/prepare_gpu_model.py export-hf packs/word-timing-original \
    --revision 66affbf151dffe30731883e5540e170ab5af96af

  python3 scripts/prepare_gpu_model.py verify-hf packs/word-timing-v0.1.0 \
    --commit f65d47d57634ecf665dc2a70d8cd8dc002c9e27a \
    --receipt-sha256 <receipt-sha256>

  docker run --rm -p 127.0.0.1:8080:8080 \
    -e ASR_MODEL_VARIANT=v3_e2e_ctc \
    --mount type=bind,src="$PWD/packs/word-timing-v0.1.0",dst=/app/model,readonly \
    deerayltd/asr:0.2.0-cpu
  ~~~

  | Package choice | Resolved model commit | `v3_e2e_ctc.onnx` SHA-256 |
  | --- | --- | --- |
  | Word Timing `v0.1.0` (`fitted`) | `f65d47d57634ecf665dc2a70d8cd8dc002c9e27a` | `d7a90c3979989f55c0fb223e0515e26bd2134633663dd4a7d37cdfce33e2c535` |
  | Original E2E CTC (`original`) | `66affbf151dffe30731883e5540e170ab5af96af` | `2c5f9a3aee823fbbbb9e2b729a247c970695ebac0412989a4514e9cbe85797d4` |

  Shared V3 package assets (`PyTorch 2.15.0+cu132`, `onnx 1.24.0`, `sentencepiece 0.2.3`):
  `config.kv` `749f3f9c20f35e3063ac0f9a5bf1fbc42481c173965e6cd389deb1cb2e34cd7a`,
  `mel_fbank.f32` `5bd880350fdd11dc81fd37a0051877f51bd30fc43c87071343a2f2d48e7d8824`,
  `stft_window.f32` `c0d7bc7ef464df0d1e86a91ea572a9bd0ab42218b45a3530597b9d6fc465d2f3`,
  `tokenizer.model` `0b9a1960898fbfdf5424ab852ea17445eb3da960fba23e977ff100eb0054fbc8`,
  `vocab.txt` `a5aac1a2913150f1e5400cfca1765406c01d0792c5842e3a1deea85bc8dfbc09`.
  Check `sha256sum` or `verify-hf` against these digests to distinguish the mounted weights
  even when both packages produce the same transcript.

- **Rolling back weights on `0.2.0`:** Switch the read-only `/app/model` mount from
  `packs/word-timing-v0.1.0` to the verified `packs/word-timing-original` directory (or the
  corresponding prepared TensorRT EPContext package) and restart the container. Neither the
  `0.2.0` image nor either package directory needs to be rebuilt or overwritten.
- **Rolling back a full deployment to `0.1.1`:** Retain the prior `0.1.1` image digest, its
  paired V1/V2 package directory, and its `0.1.1` configuration (without `ASR_MODEL_VARIANT`)
  together; consult the [pinned 0.1.1 documentation](https://github.com/deeray-ltd/gigaam-runtime/tree/v0.1.1)
  for its startup and model requirements.

### Building from source

Dockerfile.cpu, Dockerfile.cuda, and Dockerfile.tensorrt define standalone source builds
for CPU, CUDA, and TensorRT. Each builds gigaam-service from the repository root, carries
only selected runtime libraries and notices into a non-root final image, and expects a
read-only model mount at /app/model.

~~~sh
docker buildx build --load --platform linux/amd64 \
  -f Dockerfile.cpu -t gigaam-runtime:cpu .

docker run --rm -p 127.0.0.1:8080:8080 \
  -e ASR_MODEL_VARIANT=v3_ctc \
  --mount type=bind,src="$PWD/model",dst=/app/model,readonly \
  gigaam-runtime:cpu
~~~

Building an image from source is not the same as validating it: an image built locally must
still be run against a real model package, and a real GPU for the accelerator variants, before
it is described as accepted.

## Validation

~~~sh
cargo test --workspace
cargo check --workspace --all-targets --no-default-features
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets --all-features --no-run
~~~

The normal workspace suite is fixture-free. Golden tests require externally supplied model
and binary artifacts; compile their targets without executing them when those artifacts
are unavailable. Build or source checks alone do not prove successful inference for a
particular model, native library, GPU, or deployment.

## Documentation

- [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) — canonical product and engineering requirements
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — capability ownership and data flow
- [docs/DECISIONS.md](docs/DECISIONS.md) — design choices and costs
- [docs/MODELS.md](docs/MODELS.md) — V1/V2 and V3 package contracts and offline engine preparation
- [docs/API.md](docs/API.md) — HTTP, WebSocket, and CLI contracts
- [docs/OPERATIONS.md](docs/OPERATIONS.md) — configuration, telemetry, lifecycle, and images
- [docs/ROADMAP.md](docs/ROADMAP.md) — deferred work, why it is deferred, and what unlocks it
- [THIRD_PARTY.md](THIRD_PARTY.md) — dependency and native-payload notices
- [CONTRIBUTING.md](CONTRIBUTING.md) — contributor guidance

## License

Copyright (C) 2026 [Yuriy Krasilnikov](https://github.com/YuriyKrasilnikov) and Deeray Ltd.

GigaAM Runtime is free software under the GNU Lesser General Public License, version 3
or later. Read [COPYING.LESSER](COPYING.LESSER) and [COPYING](COPYING) for the complete
terms. Third-party terms are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
