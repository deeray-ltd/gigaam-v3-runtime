# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Yuriy Krasilnikov
# Copyright (C) 2026 Deeray Ltd.

"""Prepare a GigaAM E2E CTC V3 package outside the serving process."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import tempfile


REPOSITORY = "YuriyKrasilnikov/GigaAM-v3-E2E-CTC-Word-Timing"
VARIANT = "v3_e2e_ctc"
STABLE = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
# The data-only loader supports this exact model and tokenizer contract. Changes
# to either or to the Hub implementation require a new compatibility check.
CONTRACT = {
    "config.json": "3dbcd2ebe1a572cb9a9945eeb3faf8b59180d408e61a61ecda44db30421e7251",
    "modeling_gigaam.py": "269be43b635b1e510115baa2a843c5cbaa052e8adf0be30dc133a2ba5b5f2d86",
    "tokenizer.model": "0b9a1960898fbfdf5424ab852ea17445eb3da960fba23e977ff100eb0054fbc8",
}
ORIGINAL = "9801f83ef3979779982c4f83ec1c234d7571e8c1a5aa2bfc0b09ceb97a16cd75"
RECEIPT = "preparation.json"
GRAPH = VARIANT + ".onnx"
ASSETS = {"config.kv", "stft_window.f32", "mel_fbank.f32", "vocab.txt", "tokenizer.model", GRAPH}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_revision(request, tags):
    if not isinstance(request, str):
        raise ValueError("expected latest, a stable version tag or a full lowercase commit")
    if COMMIT.fullmatch(request):
        return None, request
    if request != "latest" and not STABLE.fullmatch(request):
        raise ValueError("expected latest, a stable version tag or a full lowercase commit")
    choices = []
    seen = set()
    for tag in tags:
        if not isinstance(tag.name, str):
            raise ValueError("invalid tag name")
        match = STABLE.fullmatch(tag.name)
        if match:
            if tag.name in seen:
                raise ValueError(f"ambiguous release tag: {tag.name}")
            seen.add(tag.name)
            if request in ("latest", tag.name):
                choices.append((tuple(map(int, match.groups())), tag.name, tag.target_commit))
    if not choices:
        raise ValueError(f"no matching stable release for {request!r}")
    _, tag, commit = max(choices)
    if not isinstance(commit, str) or not COMMIT.fullmatch(commit):
        raise ValueError("tag does not identify a full commit")
    return tag, commit


def acquire(request, cache):
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=False)
    needs_tags = request == "latest" or (isinstance(request, str) and bool(STABLE.fullmatch(request)))
    tags = api.list_repo_refs(REPOSITORY).tags if needs_tags else ()
    tag, commit = select_revision(request, tags)
    info = api.model_info(REPOSITORY, revision=commit, files_metadata=True)
    if info.id != REPOSITORY or info.sha != commit:
        raise ValueError("unexpected source repository or revision")
    weights = [item for item in (info.siblings or ()) if item.rfilename in ("pytorch_model.bin", "model.safetensors")]
    if len(weights) != 1 or not weights[0].lfs:
        raise ValueError("expected exactly one checkpoint with a content digest")
    name = weights[0].rfilename
    lfs = weights[0].lfs
    fingerprint = getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)
    if not isinstance(fingerprint, str) or not SHA256.fullmatch(fingerprint):
        raise ValueError("expected exactly one checkpoint with a content digest")
    if name == "pytorch_model.bin" and fingerprint != ORIGINAL:
        raise ValueError("only the original binary checkpoint is supported")
    identities = {**CONTRACT, name: fingerprint}
    files = {}
    for filename, expected in identities.items():
        path = Path(hf_hub_download(REPOSITORY, filename, revision=commit, cache_dir=cache, token=False))
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"incompatible or damaged source file: {filename}")
        files[filename] = path
    return files, {"repository": REPOSITORY, "selection": request, "tag": tag,
                   "commit": commit, "files": identities}


def load_model(files):
    import torch
    from gigaam.model import GigaAMASR
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    # The verified config names the Hub implementation. Use the installed
    # upstream classes with the two-output exporter. Never import Hub code.
    cfg = json.loads(files["config.json"].read_bytes())["cfg"]["model"]["cfg"]
    cfg["preprocessor"]["_target_"] = "gigaam.preprocess.FeatureExtractor"
    cfg["encoder"]["_target_"] = "gigaam.encoder.ConformerEncoder"
    cfg["head"]["_target_"] = "gigaam.decoder.CTCHead"
    cfg["decoding"]["_target_"] = "gigaam.decoding.CTCGreedyDecoding"
    cfg["decoding"]["model_path"] = str(files["tokenizer.model"].resolve())
    model = GigaAMASR(OmegaConf.create(cfg)).eval()
    if "model.safetensors" in files:
        raw = load_file(str(files["model.safetensors"]), device="cpu")
        allowed = (torch.float32,)
    else:
        raw = torch.load(files["pytorch_model.bin"], map_location="cpu", weights_only=True)
        allowed = (torch.float16, torch.float32)
    if any(not key.startswith("model.") or value.dtype not in allowed for key, value in raw.items()):
        raise ValueError("unexpected checkpoint namespace or dtype")
    state = {key.removeprefix("model."): value for key, value in raw.items()}
    model.load_state_dict(state, strict=True)
    for key, value in model.state_dict().items():
        expected = state[key].float()
        if value.dtype != torch.float32 or not torch.equal(value.view(torch.uint8), expected.view(torch.uint8)):
            raise ValueError(f"loaded value differs from checkpoint: {key}")
    return model, cfg


def write_table(path, tensor):
    array = tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
    with path.open("xb") as stream:
        stream.write(struct.pack(f"<{array.ndim + 1}I", array.ndim, *array.shape))
        stream.write(array.tobytes())


def _graph_tensors(graph):
    yield from graph.initializer
    for sparse in getattr(graph, "sparse_initializer", ()):
        yield sparse.values
        yield sparse.indices
    for node in getattr(graph, "node", ()):
        for attr in getattr(node, "attribute", ()):
            has_field = getattr(attr, "HasField", lambda _: False)
            if has_field("t"):
                yield attr.t
            yield from getattr(attr, "tensors", ())
            if has_field("g"):
                yield from _graph_tensors(attr.g)
            for subgraph in getattr(attr, "graphs", ()):
                yield from _graph_tensors(subgraph)


def check_graph(path, bins, classes):
    import onnx

    graph = onnx.load(str(path), load_external_data=False).graph
    float32, int64, int32 = onnx.TensorProto.FLOAT, onnx.TensorProto.INT64, onnx.TensorProto.INT32
    if len(graph.input) != 2 or len(graph.output) != 2:
        raise ValueError("CTC export needs both scores and valid lengths")
    for value, name, types, rank in [
        (graph.input[0], "features", (float32,), 3),
        (graph.input[1], "feature_lengths", (int64,), 1),
        (graph.output[0], "log_probs", (float32,), 3),
        (graph.output[1], "encoded_lengths", (int32, int64), 1),
    ]:
        if value.name != name or not value.type.HasField("tensor_type"):
            raise ValueError(f"incompatible CTC tensor: {name}")
        tensor = value.type.tensor_type
        if tensor.elem_type not in types or not tensor.HasField("shape") or len(tensor.shape.dim) != rank:
            raise ValueError(f"incompatible CTC tensor: {name}")
        batch = tensor.shape.dim[0]
        if batch.HasField("dim_value") and batch.dim_value != 1:
            raise ValueError(f"unexpected dimension for {value.name}")
    for value, axis, size in [(graph.input[0], 1, bins), (graph.output[0], 2, classes)]:
        dim = value.type.tensor_type.shape.dim[axis]
        if not dim.HasField("dim_value") or dim.dim_value != size:
            raise ValueError(f"unexpected dimension for {value.name}")
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in _graph_tensors(graph)):
        raise ValueError("a self-contained ONNX graph is required")
    validation_error = getattr(getattr(onnx, "checker", None), "ValidationError", ())
    try:
        onnx.checker.check_model(str(path))
    except validation_error as error:
        raise ValueError(f"invalid ONNX graph: {error}") from error


def export(model, cfg, tokenizer, stage, package):
    import sentencepiece
    import torch

    processor = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))
    count = processor.get_piece_size()
    tokens = [processor.id_to_piece(i) for i in range(count)]
    if (count != model.decoding.blank_id or count + 1 != cfg["head"]["num_classes"]
            or any(not token or "\n" in token or "\r" in token for token in tokens)):
        raise ValueError("inconsistent tokenizer or external blank")
    with torch.no_grad():
        model.to_onnx(str(stage), dtype=torch.float32)
    pre = cfg["preprocessor"]
    stride = cfg["encoder"]["subsampling_factor"]
    check_graph(stage / GRAPH, pre["features"], count + 1)
    (stage / GRAPH).rename(package / GRAPH)
    shutil.copyfile(tokenizer, package / "tokenizer.model")
    (package / "vocab.txt").write_bytes("".join(t + "\n" for t in tokens).encode())
    mel = model.preprocessor.featurizer[0]
    write_table(package / "stft_window.f32", mel.spectrogram.window)
    write_table(package / "mel_fbank.f32", mel.mel_scale.fb)
    metadata = {
        "format_version": 3, "variant": VARIANT, "artifact_format": "onnx",
        "sample_rate": pre["sample_rate"], "n_mels": pre["features"],
        "hop_length": pre["hop_length"], "n_fft": pre["n_fft"], "win_length": pre["win_length"],
        "center": str(pre["center"]).lower(), "log_clamp_min": "1e-9", "log_clamp_max": "1e9",
        "frames_per_sec": pre["sample_rate"] / (pre["hop_length"] * stride),
        "subsampling_factor": stride, "frontend.window": "stft_window.f32",
        "frontend.filterbank": "mel_fbank.f32", "tokenizer.kind": "sentencepiece",
        "tokenizer.model": "tokenizer.model", "tokenizer.vocab": "vocab.txt",
        "tokenizer.vocab_size": count, "tokenizer.blank_id": count,
        "ctc.encoder_fp32": GRAPH, "ctc.out_dim": count + 1, "ctc.out_layout": "t_d",
        "ctc.input_names": "features,feature_lengths", "ctc.output_names": "log_probs,encoded_lengths",
    }
    (package / "config.kv").write_text("".join(f"{k}={v}\n" for k, v in metadata.items()), encoding="utf-8")


def verify_package(package, commit, expected):
    package = Path(package)
    if package.is_symlink() or not package.is_dir():
        raise ValueError("unexpected package directory")
    receipt = package / RECEIPT
    if (not isinstance(commit, str) or not COMMIT.fullmatch(commit)
            or not isinstance(expected, str) or not SHA256.fullmatch(expected)
            or receipt.is_symlink() or not receipt.is_file() or digest(receipt) != expected):
        raise ValueError("wrong revision format or unexpected package receipt")
    manifest = json.loads(receipt.read_bytes())
    if not isinstance(manifest, dict):
        raise ValueError("unexpected package receipt")
    source = manifest.get("source")
    assets = manifest.get("assets")
    if not isinstance(source, dict) or source.get("repository") != REPOSITORY or source.get("commit") != commit:
        raise ValueError("package was prepared from another revision")
    if not isinstance(assets, dict) or set(assets) != ASSETS or {p.name for p in package.iterdir()} != ASSETS | {RECEIPT}:
        raise ValueError("unexpected package contents")
    for name, checksum in assets.items():
        asset = package / name
        if (not isinstance(checksum, str) or not SHA256.fullmatch(checksum)
                or asset.is_symlink() or not asset.is_file() or digest(asset) != checksum):
            raise ValueError(f"asset verification failed: {name}")


def prepare(output, request, cache):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new package directory: {output}")
    if output.name in ("", ".", ".."):
        raise ValueError(f"invalid package directory: {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"parent directory does not exist: {output.parent}")
    stage_root = output.parent.resolve(strict=True)
    target = stage_root / output.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"choose a new package directory: {output}")
    files, source = acquire(request, cache)
    print(f"Preparing {source['commit']} from {REPOSITORY}", flush=True)
    model, cfg = load_model(files)
    from importlib.metadata import version
    import gigaam.model

    exporter = Path(gigaam.model.__file__).parent
    tools = {name: version(name) for name in (
        "torch", "torchaudio", "onnx", "sentencepiece", "huggingface-hub", "safetensors", "omegaconf",
    )}
    with tempfile.TemporaryDirectory(dir=stage_root) as temp:
        stage = Path(temp)
        package = stage / "package"
        package.mkdir()
        export(model, cfg, files["tokenizer.model"], stage, package)
        manifest = {
            "source": source, "versions": tools,
            "exporter": {name.name: digest(name) for name in sorted(exporter.glob("*.py"))},
            "assets": {name: digest(package / name) for name in sorted(ASSETS)},
        }
        receipt = package / RECEIPT
        receipt.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        expected = digest(receipt)
        verify_package(package, source["commit"], expected)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"choose a new package directory: {output}")
        package.rename(target)
    print(f"Receipt SHA-256: {expected}")
