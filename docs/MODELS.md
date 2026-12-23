# GigaAM v3 model packs

GigaAM v3 Runtime accepts only a GigaAM v3 model package. Weights, vocabularies, and
the optional VAD graph are external artifacts under their own terms; neither this
repository nor its container definitions include a model package.

The runtime reads one authoritative file, config.kv, from a package directory. A nonblank,
non-comment line must be one nonempty key=value pair. Duplicate keys, empty keys or
values, malformed lines, non-UTF-8 configuration, unsupported values, and unknown keys
are refusals. The package is validated before a frontend asset, an ONNX graph, or an ONNX
Runtime session is selected.

## Version 1 schema

format_version=1 is mandatory. It is the required schema discriminator and is validated
and consumed separately from the runtime definitions. There is no unversioned or legacy
configuration path.

Version 1 is a closed inventory:

| Class | Count | Meaning |
| --- | ---: | --- |
| Required schema discriminator | 1 | format_version |
| Required typed runtime keys | 35 | Frontend, CTC, RNN-T, and VAD definitions below |
| Required entries | 36 | The discriminator plus all typed runtime keys |
| Optional opaque retained keys | 8 | Named metadata/extensions below |
| Admitted version-1 keys | 44 | No other key is accepted |

### Required discriminator

- format_version

### Required typed runtime keys

| Capability | Keys |
| --- | --- |
| Frontend (8) | sample_rate, n_mels, hop_length, n_fft, center, log_clamp_min, log_clamp_max, frames_per_sec |
| CTC (8) | ctc.vocab, ctc.blank_id, ctc.encoder_fp32, ctc.encoder_fp16io32, ctc.input_names, ctc.output_names, ctc.out_dim, ctc.out_layout |
| RNN-T (18) | rnnt.vocab, rnnt.blank_id, rnnt.pred_hidden, rnnt.max_symbols_per_step, rnnt.encoder_fp16io32, rnnt.decoder_fp16, rnnt.joint_fp16, rnnt.encoder_fp32, rnnt.decoder_fp32, rnnt.joint_fp32, rnnt.out_dim, rnnt.out_layout, rnnt.input_names, rnnt.output_names, rnnt.decoder_inputs, rnnt.decoder_outputs, rnnt.joint_inputs, rnnt.joint_outputs |
| VAD (1) | vad.model |

### Optional opaque retained keys

The following eight keys may be absent. If present, their values must be nonempty, but
they are retained only as metadata or extensions: they do not select an artifact, do not
make an artifact required, and do not configure runtime behavior.

- win_length
- subsampling_factor
- pos_emb_max_len
- ctc.encoder_fp16
- rnnt.pred_layers
- rnnt.encoder_fp16
- source
- exported

A new key, a changed key meaning, or a new selectable artifact role requires an explicitly
supported schema version and a migration rule. Version 1 never expands silently. Package
hashes, provenance verification, runtime compatibility ranges, offline verification, and
schema retirement are not current package guarantees.

## Typed definitions and compatibility

The required frontend values define the model rate and feature contract. sample_rate,
n_mels, hop_length, and n_fft are nonzero; n_fft is at least two; center is exactly true
or false; log clamp values are finite, positive, and ordered; frames_per_sec is finite and
positive. Service and CLI bind their time-based transcription settings to the validated
model sample rate before runtime construction.

CTC and RNN-T blank/output dimensions, RNN-T prediction width, and the RNN-T
max_symbols_per_step are checked before use. ctc.out_layout and rnnt.out_layout are
spelled exactly t_d or d_t.

Tensor-name values are comma-separated, nonempty, and unique. Their V1 arities are fixed:

| Contract | Required names |
| --- | ---: |
| CTC encoder inputs / outputs | 2 / 2 |
| RNN-T encoder inputs / outputs | 2 / 2 |
| RNN-T decoder inputs / outputs | 3 / 3 |
| RNN-T joint inputs / outputs | 2 / 1 |

The array order gives the typed data/length and recurrent/joint roles; callers do not
choose these roles through positional command-line configuration.

A CTC encoder returns the number of valid time rows through the named length output.
For a single input, this is one signed 32-bit or 64-bit integer in a scalar or a
one-element vector. The value may range from zero to the size of the score tensor's
time axis. An empty feature input can only have zero valid rows. The runtime
validates the full tensor and gives only the valid prefix to the decoder.

## Artifacts

The frontend tables have fixed roles and names:

- stft_window.f32
- mel_fbank.f32

Each table is a little-endian binary sequence of a u32 dimension count, that many u32
dimensions, and exactly the resulting number of f32 values. The package selects CTC
fp32 or fp16io32 encoder artifacts through the corresponding required CTC keys. It
selects RNN-T encoder, decoder, joint, and vocabulary artifacts through the corresponding
required RNN-T keys when RNN-T is enabled. vad.model is selected only when VAD endpointing
is requested.

Every configured artifact path must be a nonempty relative path without a backslash,
absolute prefix, current-directory component, or parent traversal. Immediately before a
selected artifact is opened, its canonical target must remain within the package directory
and be a regular file. An unused RNN-T, precision, or VAD artifact is not opened merely
because its configuration key exists.

## Operating a pack

Pass the package directory with the Service or CLI model option. The package must contain
config.kv and the selected runtime artifacts. An image intentionally starts without a
bundled package; mount one at the configured model path before starting the service.

The schema establishes configuration and selected-asset safety, not redistribution rights
or model quality. Obtain authorization for the exact GigaAM, vocabulary, and VAD artifacts
you deploy, and validate a real package with the selected CPU, CUDA, or TensorRT runtime
before treating an image as a release artifact.

## Version 2 GPU artifacts

Version 2 retains the version 1 keys and requires `artifact_format=onnx` or
`artifact_format=trt_ep_context`, plus `ctc.encoder_fp16` and
`rnnt.encoder_fp16` paths for native FP16 encoder I/O. The FP16Io32 paths retain
their existing FP32 I/O meaning. Service and CTC CLI commands select these assets with
`--ctc-precision fp32|fp16io32|fp16` or `ASR_CTC_PRECISION`; native fp16
requires the V2 asset and does not silently substitute another precision. CPU native FP16
execution is unverified. Version 1 remains ONNX and its optional FP16
encoder fields remain opaque. Decoder and joint FP16 paths use the existing keys.
The format applies to the neural model artifacts; frontend, vocabulary and VAD
retain their existing meanings. Selected paths are checked as package assets;
actual tensor and engine compatibility is determined when sessions load.

`scripts/prepare_gpu_model.py` is an offline tool. Its `export` command loads a
fresh upstream model and exports the selected `--dtype`; use separate invocations
for each precision. Its `build` command invokes `trtexec` with supplied profile
and precision options, and `wrap` creates a file-backed EPContext ONNX wrapper
beside the engine using the original ONNX interface. Existing official ONNX
exports can be passed directly to `build` and `wrap`. Install the upstream GigaAM,
PyTorch, ONNX and TensorRT tools in the preparation environment as needed.
Engine portability and model quality require validation on the target runtime.

As an explicit alternative when `trtexec` is unavailable, `build-python` uses
TensorRT's Python builder and ONNX parser. It uses a strongly typed network so
the ONNX graph defines tensor precision, and disables TF32 unless `--tf32` is
specified. Supply each dynamic input profile using its actual ONNX name, with
minimum, optimum and maximum dimensions separated by colons and dimensions by
`x`. For example (replace the names and dimensions with the model's contract):

```sh
python scripts/prepare_gpu_model.py build-python encoder.onnx encoder.plan \
  --shape features:1x64x16:1x64x512:1x64x3000 \
  --shape feature_lengths:1:1:1
```

Fixed-shape models do not need a profile. Parser and engine build errors stop
preparation; this command does not fall back to another builder.


## Version 3 single-variant metadata

### Choosing a word-timing checkpoint

The [fitted Word Timing v0.1.0 checkpoint](https://huggingface.co/YuriyKrasilnikov/GigaAM-v3-E2E-CTC-Word-Timing/tree/f65d47d57634ecf665dc2a70d8cd8dc002c9e27a)
and the [original checkpoint](https://huggingface.co/YuriyKrasilnikov/GigaAM-v3-E2E-CTC-Word-Timing/tree/66affbf151dffe30731883e5540e170ab5af96af)
both identify the model as `v3_e2e_ctc`. The variant selects the model family
and tokenizer contract. It cannot distinguish these two sets of weights.
Record the full source commit and keep each exported package in a separate
directory. Check the selected package before changing the read-only mount.
Retain the previous directory and its matching provider settings for recovery.

The checkpoints contain PyTorch parameters. Service needs a V3 package with
frontend tables, the matching vocabulary and tokenizer, and an ONNX graph
that returns both CTC scores and the number of valid rows. A scores-only
export loses the encoder length for a padded window. A successful load or a
matching transcript alone cannot verify that the word times survived export.
The fitted model card reports recognition regressions and timing limitations.
Validate the package on representative audio before relying on its intervals.

Use `scripts/prepare_gpu_model.py export-hf` in an offline preparation
environment with the pinned upstream `gigaam` two-output CTC exporter, PyTorch,
ONNX, SentencePiece, `safetensors`, `omegaconf`, and `huggingface-hub` to
assemble each checkpoint into its own new directory:

```sh
# Fitted Word Timing v0.1.0 (or --revision latest for the highest stable vMAJOR.MINOR.PATCH tag)
python3 scripts/prepare_gpu_model.py export-hf packs/word-timing-v0.1.0 \
  --revision v0.1.0

# Original E2E CTC snapshot for comparison or rollback
python3 scripts/prepare_gpu_model.py export-hf packs/word-timing-original \
  --revision 66affbf151dffe30731883e5540e170ab5af96af
```

`export-hf` resolves `latest`, an exact stable `vMAJOR.MINOR.PATCH` tag
(excluding prereleases and draft refs), or a full 40-character lowercase commit
once before download, verifies all four source files against their recorded
SHA-256 digests without importing Hub model code, checks full FP32 tensor
correspondence and the two-output CTC ONNX interface (`features,feature_lengths`
to `log_probs,encoded_lengths`), and stages into a temporary directory before
atomically creating the destination so a failed run never overwrites or corrupts
an existing package. It writes `preparation.json` alongside the closed V3 assets
and prints its receipt SHA-256. Before mounting or switching a directory, verify
both the resolved commit and every package file:

```sh
python3 scripts/prepare_gpu_model.py verify-hf packs/word-timing-v0.1.0 \
  --commit f65d47d57634ecf665dc2a70d8cd8dc002c9e27a \
  --receipt-sha256 <trusted-receipt-sha256>
```

A valid package prepared from another revision, a modified asset, an altered
receipt, symlinks, or unexpected files fail `verify-hf` explicitly. To roll back,
point the read-only service mount back to the verified `packs/word-timing-original`
directory and restart the process; neither the runtime image nor either prepared
directory needs to be rebuilt.

### Declaring the variant

`VariantPackage` accepts V3 metadata for one explicit variant. Service requires V3 and a
matching explicit selection; CLI supports that selection while retaining legacy V1/V2 operation
when none is specified. `variant` is exactly `v3_ctc`, `v3_rnnt`,
`v3_e2e_ctc`, or `v3_e2e_rnnt`. Base variants declare `tokenizer.kind=characters`;
end-to-end variants declare `tokenizer.kind=sentencepiece` and require `tokenizer.model`.

All V3 keys are closed. Common required keys are `format_version=3`, `variant`,
`artifact_format`, `sample_rate`, `n_mels`, `hop_length`, `n_fft`, `win_length`, `center`,
`log_clamp_min`, `log_clamp_max`, `frames_per_sec`, `subsampling_factor`,
`frontend.window`, `frontend.filterbank`, `tokenizer.kind`, `tokenizer.vocab`,
`tokenizer.vocab_size`, and `tokenizer.blank_id`. Optional keys are `vad.model`, `source`,
and `exported`; the latter two are informational.

CTC requires `ctc.encoder_fp32`, `ctc.input_names`, `ctc.output_names`, `ctc.out_dim`,
and `ctc.out_layout`; `ctc.encoder_fp16io32` and `ctc.encoder_fp16` are optional. RNN-T
requires `rnnt.encoder_fp32`, `rnnt.decoder_fp32`, `rnnt.joint_fp32`, `rnnt.input_names`,
`rnnt.output_names`, `rnnt.out_dim`, `rnnt.out_layout`, `rnnt.pred_hidden`,
`rnnt.pred_layers`, `rnnt.max_symbols_per_step`, `rnnt.decoder_inputs`,
`rnnt.decoder_outputs`, `rnnt.joint_inputs`, and `rnnt.joint_outputs`. Its optional keys
are `rnnt.encoder_fp16io32`, `rnnt.encoder_fp16`, `rnnt.decoder_fp16`, and
`rnnt.joint_fp16`; the FP16 heads must be declared together. Opposite-family keys and a
character tokenizer model are forbidden. Required paths need not exist until selected.

The vocabulary contains exactly the declared number of nonempty, nonblank rows in token-ID
order, including any literal-space row. Blank is external at that count; CTC output dimension
is count plus one. Positive dimensions, ordered positive clamps, a window no longer than FFT,
and the frame-rate relation are validated from declarations. The declared f64 rate and
`sample_rate / (hop_length * subsampling_factor)` must map to the same finite positive f32.
Native construction checks the selected family, encoder format and tokenizer capability; RNN-T requires one prediction layer in the current adapter. Actual graph compatibility and source/tokenizer consistency need separate evidence. To migrate a
legacy pack, export a sibling V3 package from the actual selected source and preserve all
nonblank token indices; do not infer identity from filenames or vocabulary size.

### V3 tokenizer decoding

The selected V3 tokenizer model is parsed as SentencePiece metadata and checked against
the nonblank vocabulary in token-ID order. Character variants concatenate their declared
entries exactly. SentencePiece decoding retains exact text and token-occurrence UTF-8
byte ranges, including whitespace and empty control surfaces. The current word projection
rejects byte pieces, active denormalization, and surfaces that can contribute to multiple
words. Public transcript assembly continues to join recognized words with single spaces.
This capability does not by itself enable V3 native recognition or establish model accuracy.
