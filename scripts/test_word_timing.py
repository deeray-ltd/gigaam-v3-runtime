# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Yuriy Krasilnikov
# Copyright (C) 2026 Deeray Ltd.

"""Offline checks for external Word Timing package selection and recovery."""

from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import word_timing
from word_timing import (
    ASSETS,
    CONTRACT,
    GRAPH,
    ORIGINAL,
    RECEIPT,
    REPOSITORY,
    acquire,
    check_graph,
    digest,
    prepare,
    select_revision,
    verify_package,
)

try:
    import onnx as _REAL_ONNX
except ModuleNotFoundError:
    _REAL_ONNX = None


def tag(name, commit):
    return SimpleNamespace(name=name, target_commit=commit)


def populate_valid_package(root, commit="a" * 40):
    root.mkdir(parents=True, exist_ok=True)
    for name in sorted(ASSETS):
        (root / name).write_bytes(f"{commit}:{name}".encode())
    receipt = root / RECEIPT
    receipt.write_text(json.dumps({
        "source": {"repository": REPOSITORY, "commit": commit},
        "assets": {name: digest(root / name) for name in sorted(ASSETS)},
    }, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return digest(receipt)


class _ProtoFields:
    _FIELDS = ()

    def HasField(self, name):
        if name not in self._FIELDS:
            raise ValueError(f"Protocol message has no singular {name!r} field")
        return getattr(self, f"_has_{name}", False)


class _FakeDimension(_ProtoFields):
    _FIELDS = ("dim_value", "dim_param")

    def __init__(self, item):
        self.dim_value = item if isinstance(item, int) else 0
        self.dim_param = item if isinstance(item, str) else ""
        self._has_dim_value = isinstance(item, int)
        self._has_dim_param = isinstance(item, str)


class _FakeTensorType(_ProtoFields):
    _FIELDS = ("shape",)

    def __init__(self, elem_type, shape):
        self.elem_type = elem_type
        self._has_shape = shape is not None
        self.shape = SimpleNamespace(dim=[_FakeDimension(d) for d in (shape or ())])


class _FakeTypeProto(_ProtoFields):
    _FIELDS = ("tensor_type",)

    def __init__(self, elem_type, shape, is_tensor=True):
        self._has_tensor_type = is_tensor
        self.tensor_type = _FakeTensorType(elem_type, shape) if is_tensor else _FakeTensorType(0, None)


class _FakeAttribute(_ProtoFields):
    _FIELDS = ("t", "g")

    def __init__(self, tensor=None, graph=None):
        self.t = tensor
        self.g = graph
        self._has_t = tensor is not None
        self._has_g = graph is not None
        self.tensors = ()
        self.graphs = ()


def _build_fake_onnx_module():
    mod = ModuleType("onnx")

    class TensorProto:
        UNDEFINED = 0
        FLOAT = 1
        FLOAT16 = 10
        INT32 = 6
        INT64 = 7
        DEFAULT = 0
        EXTERNAL = 1

    def check_model(path):
        if not isinstance(path, str) or not Path(path).is_file():
            raise ValueError("expected an existing ONNX file path")
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        if spec.get("invalid"):
            raise ValueError("invalid ONNX model")

    def load(path, load_external_data=True):
        if load_external_data:
            raise AssertionError("check_graph must call onnx.load with load_external_data=False")
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        inputs = [
            SimpleNamespace(
                name=item["name"],
                type=_FakeTypeProto(item["elem_type"], item["shape"], item.get("is_tensor", True)),
            )
            for item in spec["inputs"]
        ]
        outputs = [
            SimpleNamespace(
                name=item["name"],
                type=_FakeTypeProto(item["elem_type"], item["shape"], item.get("is_tensor", True)),
            )
            for item in spec["outputs"]
        ]
        initializers = [
            SimpleNamespace(name=item["name"], data_location=item["data_location"])
            for item in spec.get("initializers", ())
        ]
        nodes = [
            SimpleNamespace(attribute=[
                _FakeAttribute(tensor=SimpleNamespace(data_location=loc))
                for loc in node.get("attr_tensor_locations", ())
            ])
            for node in spec.get("nodes", ())
        ]
        graph = SimpleNamespace(
            input=inputs,
            output=outputs,
            initializer=initializers,
            sparse_initializer=(),
            node=nodes,
        )
        return SimpleNamespace(graph=graph)

    mod.TensorProto = TensorProto
    mod.checker = SimpleNamespace(check_model=check_model)
    mod.load = load
    return mod


class Selection(unittest.TestCase):
    def test_latest_is_stable_and_numeric(self):
        tags = [tag("v1.10.0", "a" * 40), tag("v1.9.0", "b" * 40),
                tag("v2.0.0-alpha.1", "c" * 40), tag("v10.0.0-rc", "d" * 40),
                tag("v3.0.0-draft", "f" * 40), tag("v2.0.0+build.1", "0" * 40)]
        self.assertEqual(select_revision("latest", tags), ("v1.10.0", "a" * 40))
        self.assertEqual(select_revision("v1.9.0", tags), ("v1.9.0", "b" * 40))
        recorded = select_revision("latest", tags)[1]
        tags.append(tag("v2.0.0", "e" * 40))
        self.assertEqual(select_revision("latest", tags), ("v2.0.0", "e" * 40))
        self.assertEqual(select_revision(recorded, tags), (None, "a" * 40))
        self.assertEqual(select_revision(recorded, ()), (None, "a" * 40))

    def test_no_fallback_on_absent_or_ambiguous_selection(self):
        bad_requests = (
            "", "main", "HEAD", "1.2.3", "V1.2.3", "v1.2", "v1.2.3.4",
            "v01.2.3", "v1.02.3", "v1.2.03", "v1.2.3-rc.1", "v1.2.3-draft",
            "v2.0.0", "refs/pr/2", "a" * 7, "a" * 39, "a" * 41, "A" * 40, "g" * 40,
        )
        for value in bad_requests:
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_revision(value, [tag("v1.2.3", "a" * 40)])
        with self.assertRaises(ValueError):
            select_revision("latest", ())
        with self.assertRaises(ValueError):
            select_revision("latest", [tag("v0.2.0-beta.1", "a" * 40)])
        for bad_commit in ("short", "A" * 40, None):
            with self.subTest(bad_commit=bad_commit), self.assertRaises(ValueError):
                select_revision("latest", [tag("v0.1.0", bad_commit)])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            select_revision("latest", [tag("v0.1.0", "a" * 40), tag("v0.1.0", "b" * 40)])

    def test_acquire_verifies_all_four_source_digests(self):
        with TemporaryDirectory() as temp:
            store = Path(temp)
            commit = "f" * 40
            blobs = {}
            contract_payloads = {}
            for index, name in enumerate(sorted(CONTRACT)):
                payload = f"payload-{index}-{name}".encode()
                path = store / name
                path.write_bytes(payload)
                contract_payloads[name] = hashlib.sha256(payload).hexdigest()
                blobs[name] = path
            weights_payload = b"safetensors-weights"
            weights_sha = hashlib.sha256(weights_payload).hexdigest()
            weights_path = store / "model.safetensors"
            weights_path.write_bytes(weights_payload)
            blobs["model.safetensors"] = weights_path

            siblings = [SimpleNamespace(rfilename="model.safetensors", lfs=SimpleNamespace(sha256=weights_sha))]

            class FakeApi:
                def __init__(self, token):
                    if token is not False:
                        raise AssertionError("expected anonymous HfApi(token=False)")

                def list_repo_refs(self, repo):
                    return SimpleNamespace(tags=[tag("v0.1.0", commit)])

                def model_info(self, repo, revision, files_metadata):
                    if repo != REPOSITORY or revision != commit or not files_metadata:
                        raise AssertionError("unexpected model_info arguments")
                    return SimpleNamespace(id=REPOSITORY, sha=commit, siblings=list(siblings))

            def fake_download(repo, filename, revision, cache_dir, token):
                if repo != REPOSITORY or revision != commit or token is not False:
                    raise AssertionError("unexpected hf_hub_download arguments")
                return str(blobs[filename])

            fake_hf = ModuleType("huggingface_hub")
            fake_hf.HfApi = FakeApi
            fake_hf.hf_hub_download = fake_download

            with patch.dict(sys.modules, {"huggingface_hub": fake_hf}), patch.object(
                word_timing, "CONTRACT", contract_payloads
            ):
                files, source = acquire("latest", store)
                self.assertEqual(set(files), {*CONTRACT, "model.safetensors"})
                self.assertEqual(source["tag"], "v0.1.0")
                self.assertEqual(source["commit"], commit)
                self.assertEqual(len(source["files"]), 4)

                # Tampering with any of the 4 source files must fail SHA-256 verification.
                for filename in list(files):
                    original_bytes = blobs[filename].read_bytes()
                    blobs[filename].write_bytes(b"corrupted")
                    try:
                        with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, filename):
                            acquire(commit, store)
                    finally:
                        blobs[filename].write_bytes(original_bytes)

                # Only the exact ORIGINAL digest is accepted for pytorch_model.bin.
                bin_payload = b"non-original-binary"
                bin_sha = hashlib.sha256(bin_payload).hexdigest()
                bin_path = store / "pytorch_model.bin"
                bin_path.write_bytes(bin_payload)
                blobs["pytorch_model.bin"] = bin_path
                siblings[:] = [SimpleNamespace(rfilename="pytorch_model.bin", lfs=SimpleNamespace(sha256=bin_sha))]
                with self.assertRaisesRegex(ValueError, "original binary"):
                    acquire(commit, store)

                with patch.object(word_timing, "ORIGINAL", bin_sha):
                    _, bin_source = acquire(commit, store)
                    self.assertEqual(bin_source["files"]["pytorch_model.bin"], bin_sha)

                # Ambiguous dual checkpoints or missing LFS digest must be rejected.
                siblings[:] = [
                    SimpleNamespace(rfilename="pytorch_model.bin", lfs=SimpleNamespace(sha256=ORIGINAL)),
                    SimpleNamespace(rfilename="model.safetensors", lfs=SimpleNamespace(sha256=weights_sha)),
                ]
                with self.assertRaisesRegex(ValueError, "exactly one checkpoint"):
                    acquire(commit, store)


class Package(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "pack"
        self.root.mkdir()
        for name in ASSETS:
            (self.root / name).write_bytes(name.encode())
        self.commit = "a" * 40
        self.receipt = self.root / RECEIPT
        self.record()

    def record(self, repository=REPOSITORY):
        self.receipt.write_text(json.dumps({
            "source": {"repository": repository, "commit": self.commit},
            "assets": {name: digest(self.root / name) for name in ASSETS},
        }), encoding="utf-8")
        return digest(self.receipt)

    def test_valid_package_cannot_impersonate_another_revision(self):
        expected = digest(self.receipt)
        verify_package(self.root, self.commit, expected)
        with self.assertRaisesRegex(ValueError, "another revision"):
            verify_package(self.root, "b" * 40, expected)
        for bad_commit in ("short", "A" * 40):
            with self.subTest(bad_commit=bad_commit), self.assertRaisesRegex(ValueError, "revision format"):
                verify_package(self.root, bad_commit, expected)
        for bad_digest in ("short", "A" * 64, "0" * 64):
            with self.subTest(bad_digest=bad_digest), self.assertRaisesRegex(ValueError, "receipt"):
                verify_package(self.root, self.commit, bad_digest)
        wrong_repo_digest = self.record(repository="other/GigaAM-v3-E2E-CTC-Word-Timing")
        with self.assertRaisesRegex(ValueError, "another revision"):
            verify_package(self.root, self.commit, wrong_repo_digest)
        expected = self.record()
        (self.root / "tokenizer.model").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "tokenizer.model"):
            verify_package(self.root, self.commit, expected)
        self.record()
        with self.assertRaisesRegex(ValueError, "receipt"):
            verify_package(self.root, self.commit, expected)

    def test_incomplete_or_mixed_directory_is_refused(self):
        expected = digest(self.receipt)
        for extra_name in ("pytorch_model.bin", "vad.model"):
            extra = self.root / extra_name
            extra.touch()
            with self.subTest(extra=extra_name), self.assertRaisesRegex(ValueError, "contents"):
                verify_package(self.root, self.commit, expected)
            extra.unlink()
        (self.root / "mel_fbank.f32").unlink()
        with self.assertRaisesRegex(ValueError, "contents"):
            verify_package(self.root, self.commit, expected)
        (self.root / "mel_fbank.f32").write_bytes(b"mel_fbank.f32")
        (self.root / "vocab.txt").unlink()
        (self.root / "vocab.txt").mkdir()
        with self.assertRaisesRegex(ValueError, "vocab.txt"):
            verify_package(self.root, self.commit, expected)
        (self.root / "vocab.txt").rmdir()
        (self.root / "vocab.txt").write_bytes(b"vocab.txt")
        self.receipt.unlink()
        with self.assertRaisesRegex(ValueError, "receipt"):
            verify_package(self.root, self.commit, expected)
        with self.assertRaisesRegex(ValueError, "directory"):
            verify_package(self.root.parent / "missing", self.commit, expected)

    def test_symlinks_are_refused(self):
        expected = digest(self.receipt)
        outside = self.root.parent / "outside"
        outside.mkdir()

        # Package directory itself cannot be a symlink even to a valid package.
        package_link = self.root.parent / "pack_link"
        package_link.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "directory"):
            verify_package(package_link, self.commit, expected)

        # Asset cannot be a symlink even when target bytes match the recorded SHA-256.
        graph_copy = outside / GRAPH
        graph_copy.write_bytes((self.root / GRAPH).read_bytes())
        (self.root / GRAPH).unlink()
        (self.root / GRAPH).symlink_to(graph_copy)
        with self.assertRaisesRegex(ValueError, GRAPH):
            verify_package(self.root, self.commit, expected)
        (self.root / GRAPH).unlink()
        (self.root / GRAPH).write_bytes(graph_copy.read_bytes())

        # Receipt cannot be a symlink even when target bytes match expected SHA-256.
        receipt_copy = outside / RECEIPT
        receipt_copy.write_bytes(self.receipt.read_bytes())
        self.receipt.unlink()
        self.receipt.symlink_to(receipt_copy)
        with self.assertRaisesRegex(ValueError, "receipt"):
            verify_package(self.root, self.commit, expected)
        self.receipt.unlink()
        self.receipt.write_bytes(receipt_copy.read_bytes())

        # Extra symlink (including a broken symlink) inside the package is refused.
        broken = self.root / "dangling.onnx"
        broken.symlink_to(outside / "nonexistent")
        with self.assertRaisesRegex(ValueError, "contents"):
            verify_package(self.root, self.commit, expected)


class Graph(unittest.TestCase):
    BINS = 64
    CLASSES = 1025

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        if _REAL_ONNX is None:
            self._fake_onnx = _build_fake_onnx_module()
            patcher = patch.dict(sys.modules, {"onnx": self._fake_onnx})
            patcher.start()
            self.addCleanup(patcher.stop)
            self._onnx = self._fake_onnx
        else:
            self._onnx = _REAL_ONNX

    def _write_model(
        self,
        name="model.onnx",
        inputs=None,
        outputs=None,
        external_initializer=False,
        external_constant=False,
    ):
        tp = self._onnx.TensorProto
        if inputs is None:
            inputs = [
                ("features", tp.FLOAT, ["batch", self.BINS, "time"]),
                ("feature_lengths", tp.INT64, ["batch"]),
            ]
        if outputs is None:
            outputs = [
                ("log_probs", tp.FLOAT, ["batch", "time", self.CLASSES]),
                ("encoded_lengths", tp.INT64, ["batch"]),
            ]
        path = self.root / name
        if _REAL_ONNX is not None:
            helper = _REAL_ONNX.helper
            in_infos = [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs]
            out_infos = [helper.make_tensor_value_info(n, t, s) for n, t, s in outputs]
            proj = helper.make_tensor("proj", tp.FLOAT, [1], [0.0])
            if external_initializer:
                weights_file = self.root / "weights.bin"
                weights_file.write_bytes(b"\0" * 4)
                proj.ClearField("float_data")
                proj.data_location = tp.EXTERNAL
                entry = proj.external_data.add()
                entry.key, entry.value = "location", weights_file.name
            initializers = [
                proj,
                helper.make_tensor("_one", tp.INT64, [1], [1]),
                helper.make_tensor("_flat", tp.INT64, [1], [-1]),
            ]
            nodes = [
                helper.make_node("NonZero", ["_one"], ["_nz"]),
                helper.make_node("Reshape", ["_nz", "_flat"], ["_dyn_shape"]),
            ]
            if external_constant:
                const_file = self.root / "const.bin"
                const_file.write_bytes(b"\0" * 4)
                ct = helper.make_tensor("c", tp.FLOAT, [1], [0.0])
                ct.ClearField("float_data")
                ct.data_location = tp.EXTERNAL
                entry = ct.external_data.add()
                entry.key, entry.value = "location", const_file.name
                nodes.append(helper.make_node("Constant", [], ["_ext_const"], value=ct))
            for idx, (out_name, out_type, _) in enumerate(outputs):
                fill = helper.make_tensor(f"_fill_{idx}", out_type, [1], [0])
                nodes.append(helper.make_node("ConstantOfShape", ["_dyn_shape"], [out_name], value=fill))
            graph = helper.make_graph(nodes, "ctc", in_infos, out_infos, initializer=initializers)
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
            _REAL_ONNX.save(model, str(path))
        else:
            spec = {
                "inputs": [{"name": n, "elem_type": t, "shape": s} for n, t, s in inputs],
                "outputs": [{"name": n, "elem_type": t, "shape": s} for n, t, s in outputs],
                "initializers": [{
                    "name": "proj",
                    "data_location": tp.EXTERNAL if external_initializer else tp.DEFAULT,
                }],
                "nodes": (
                    [{"attr_tensor_locations": [tp.EXTERNAL]}] if external_constant else []
                ),
            }
            path.write_text(json.dumps(spec), encoding="utf-8")
        return path

    def test_valid_two_output_ctc_graphs_pass(self):
        tp = self._onnx.TensorProto
        for length_type, batch_dim in ((tp.INT64, "batch"), (tp.INT32, "batch"), (tp.INT64, 1)):
            with self.subTest(length_type=length_type, batch_dim=batch_dim):
                path = self._write_model(
                    name=f"valid_{length_type}_{batch_dim}.onnx",
                    inputs=[
                        ("features", tp.FLOAT, [batch_dim, self.BINS, "time"]),
                        ("feature_lengths", tp.INT64, [batch_dim]),
                    ],
                    outputs=[
                        ("log_probs", tp.FLOAT, [batch_dim, "time", self.CLASSES]),
                        ("encoded_lengths", length_type, [batch_dim]),
                    ],
                )
                check_graph(path, self.BINS, self.CLASSES)

    def test_scores_only_and_wrong_arity_graphs_are_refused(self):
        tp = self._onnx.TensorProto
        scores_only = self._write_model(
            name="scores_only.onnx",
            outputs=[("log_probs", tp.FLOAT, ["batch", "time", self.CLASSES])],
        )
        with self.assertRaisesRegex(ValueError, "both scores and valid lengths"):
            check_graph(scores_only, self.BINS, self.CLASSES)

        one_input = self._write_model(
            name="one_input.onnx",
            inputs=[("features", tp.FLOAT, ["batch", self.BINS, "time"])],
        )
        with self.assertRaisesRegex(ValueError, "both scores and valid lengths"):
            check_graph(one_input, self.BINS, self.CLASSES)

        three_outputs = self._write_model(
            name="three_outputs.onnx",
            outputs=[
                ("log_probs", tp.FLOAT, ["batch", "time", self.CLASSES]),
                ("encoded_lengths", tp.INT64, ["batch"]),
                ("extra", tp.FLOAT, ["batch", "time", self.CLASSES]),
            ],
        )
        with self.assertRaisesRegex(ValueError, "both scores and valid lengths"):
            check_graph(three_outputs, self.BINS, self.CLASSES)

    def test_incompatible_names_types_ranks_and_dimensions_are_refused(self):
        tp = self._onnx.TensorProto
        tensor_cases = [
            ("wrong_in0_name", [("audio_signal", tp.FLOAT, ["batch", self.BINS, "time"]), ("feature_lengths", tp.INT64, ["batch"])], None, "features"),
            ("wrong_in1_name", [("features", tp.FLOAT, ["batch", self.BINS, "time"]), ("lengths", tp.INT64, ["batch"])], None, "feature_lengths"),
            ("swapped_outputs", None, [("encoded_lengths", tp.INT64, ["batch"]), ("log_probs", tp.FLOAT, ["batch", "time", self.CLASSES])], "log_probs"),
            ("wrong_out1_name", None, [("log_probs", tp.FLOAT, ["batch", "time", self.CLASSES]), ("lengths", tp.INT64, ["batch"])], "encoded_lengths"),
            ("fp16_features", [("features", tp.FLOAT16, ["batch", self.BINS, "time"]), ("feature_lengths", tp.INT64, ["batch"])], None, "features"),
            ("i32_feature_lengths", [("features", tp.FLOAT, ["batch", self.BINS, "time"]), ("feature_lengths", tp.INT32, ["batch"])], None, "feature_lengths"),
            ("fp16_log_probs", None, [("log_probs", tp.FLOAT16, ["batch", "time", self.CLASSES]), ("encoded_lengths", tp.INT64, ["batch"])], "log_probs"),
            ("f32_encoded_lengths", None, [("log_probs", tp.FLOAT, ["batch", "time", self.CLASSES]), ("encoded_lengths", tp.FLOAT, ["batch"])], "encoded_lengths"),
            ("rank2_features", [("features", tp.FLOAT, [self.BINS, "time"]), ("feature_lengths", tp.INT64, ["batch"])], None, "features"),
            ("scalar_encoded_lengths", None, [("log_probs", tp.FLOAT, ["batch", "time", self.CLASSES]), ("encoded_lengths", tp.INT64, [])], "encoded_lengths"),
            ("unranked_log_probs", None, [("log_probs", tp.FLOAT, None), ("encoded_lengths", tp.INT64, ["batch"])], "log_probs"),
        ]
        for label, inputs, outputs, expected_msg in tensor_cases:
            with self.subTest(case=label):
                path = self._write_model(name=f"{label}.onnx", inputs=inputs, outputs=outputs)
                with self.assertRaisesRegex(ValueError, expected_msg):
                    check_graph(path, self.BINS, self.CLASSES)

        dim_cases = [
            ("wrong_mel_bins", [("features", tp.FLOAT, ["batch", 80, "time"]), ("feature_lengths", tp.INT64, ["batch"])], None, "features"),
            ("dynamic_mel_axis", [("features", tp.FLOAT, ["batch", "time", self.BINS]), ("feature_lengths", tp.INT64, ["batch"])], None, "features"),
            ("wrong_num_classes", None, [("log_probs", tp.FLOAT, ["batch", "time", 1024]), ("encoded_lengths", tp.INT64, ["batch"])], "log_probs"),
            ("transposed_d_t_output", None, [("log_probs", tp.FLOAT, ["batch", self.CLASSES, "time"]), ("encoded_lengths", tp.INT64, ["batch"])], "log_probs"),
            ("static_batch_two", [("features", tp.FLOAT, [2, self.BINS, "time"]), ("feature_lengths", tp.INT64, [2])], None, "features"),
        ]
        for label, inputs, outputs, expected_msg in dim_cases:
            with self.subTest(case=label):
                path = self._write_model(name=f"{label}.onnx", inputs=inputs, outputs=outputs)
                with self.assertRaisesRegex(ValueError, f"unexpected dimension for {expected_msg}"):
                    check_graph(path, self.BINS, self.CLASSES)

    def test_external_data_is_refused(self):
        ext_init = self._write_model(name="ext_init.onnx", external_initializer=True)
        with self.assertRaisesRegex(ValueError, "self-contained ONNX graph"):
            check_graph(ext_init, self.BINS, self.CLASSES)

        ext_const = self._write_model(name="ext_const.onnx", external_constant=True)
        with self.assertRaisesRegex(ValueError, "self-contained ONNX graph"):
            check_graph(ext_const, self.BINS, self.CLASSES)


class Recovery(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name)
        self.sibling_commit = "66affbf151dffe30731883e5540e170ab5af96af"
        self.fitted_commit = "f65d47d57634ecf665dc2a70d8cd8dc002c9e27a"
        self.sibling = self.workspace / "original"
        self.sibling_receipt = populate_valid_package(self.sibling, self.sibling_commit)

    @contextmanager
    def _mock_prepare_env(self, acquire_fn=None, load_fn=None, export_fn=None):
        exporter_dir = self.workspace / "_exporter"
        exporter_dir.mkdir(exist_ok=True)
        (exporter_dir / "model.py").write_bytes(b"# fake gigaam exporter\n")
        tokenizer_src = exporter_dir / "tokenizer.model"
        tokenizer_src.write_bytes(b"tokenizer-bytes")

        fake_gigaam = ModuleType("gigaam")
        fake_gigaam_model = ModuleType("gigaam.model")
        fake_gigaam_model.__file__ = str(exporter_dir / "model.py")
        fake_gigaam.model = fake_gigaam_model

        default_source = {
            "repository": REPOSITORY,
            "selection": "v0.1.0",
            "tag": "v0.1.0",
            "commit": self.fitted_commit,
            "files": {**CONTRACT, "model.safetensors": "1" * 64},
        }
        default_files = {"tokenizer.model": tokenizer_src}

        if acquire_fn is None:
            def acquire_fn(request, cache):
                return default_files, default_source
        if load_fn is None:
            def load_fn(files):
                return object(), {}
        if export_fn is None:
            def export_fn(model, cfg, tokenizer, stage, package):
                for name in sorted(ASSETS):
                    (package / name).write_bytes(f"exported:{name}".encode())

        with (
            patch.dict(sys.modules, {"gigaam": fake_gigaam, "gigaam.model": fake_gigaam_model}),
            patch("importlib.metadata.version", side_effect=lambda dist: "1.0.0"),
            patch.object(word_timing, "acquire", side_effect=acquire_fn) as acquire_mock,
            patch.object(word_timing, "load_model", side_effect=load_fn) as load_mock,
            patch.object(word_timing, "export", side_effect=export_fn) as export_mock,
        ):
            yield acquire_mock, load_mock, export_mock

    def test_existing_or_symlink_output_is_refused_untouched(self):
        with self._mock_prepare_env() as (acquire_mock, _, _):
            # Existing working package directory must be refused without touching any file.
            before = {p.name: p.read_bytes() for p in self.sibling.iterdir()}
            with self.assertRaises(FileExistsError):
                prepare(self.sibling, "latest", None)
            self.assertEqual({p.name: p.read_bytes() for p in self.sibling.iterdir()}, before)
            verify_package(self.sibling, self.sibling_commit, self.sibling_receipt)

            # Existing regular file must be refused untouched.
            existing_file = self.workspace / "occupied"
            existing_file.write_bytes(b"keep-me")
            with self.assertRaises(FileExistsError):
                prepare(existing_file, "latest", None)
            self.assertEqual(existing_file.read_bytes(), b"keep-me")

            # Valid symlink and broken symlink outputs must both be refused untouched.
            valid_link = self.workspace / "valid_link"
            valid_link.symlink_to(self.sibling)
            with self.assertRaises(FileExistsError):
                prepare(valid_link, "latest", None)
            self.assertTrue(valid_link.is_symlink())
            verify_package(self.sibling, self.sibling_commit, self.sibling_receipt)

            broken_link = self.workspace / "broken_link"
            broken_link.symlink_to(self.workspace / "does_not_exist")
            with self.assertRaises(FileExistsError):
                prepare(broken_link, "latest", None)
            self.assertTrue(broken_link.is_symlink())

            # Missing parent directory must fail fast before calling acquire.
            missing_parent_out = self.workspace / "missing_dir" / "fitted"
            with self.assertRaises(FileNotFoundError):
                prepare(missing_parent_out, "latest", None)
            self.assertFalse(missing_parent_out.parent.exists())
            acquire_mock.assert_not_called()

    def test_failed_prepare_leaves_output_absent_and_preserves_sibling_package(self):
        output = self.workspace / "fitted"

        # 1. Failure in acquire
        def failing_acquire(request, cache):
            raise ValueError("no matching stable release")

        with self._mock_prepare_env(acquire_fn=failing_acquire):
            with self.assertRaisesRegex(ValueError, "no matching stable release"):
                prepare(output, "v9.9.9", None)
        self.assertFalse(output.exists() or output.is_symlink())
        verify_package(self.sibling, self.sibling_commit, self.sibling_receipt)

        # 2. Failure in load_model
        def failing_load(files):
            raise ValueError("unexpected checkpoint namespace or dtype")

        with self._mock_prepare_env(load_fn=failing_load), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                prepare(output, "latest", None)
        self.assertFalse(output.exists() or output.is_symlink())
        verify_package(self.sibling, self.sibling_commit, self.sibling_receipt)

        # 3. Failure mid-way through export after writing partial staged files
        def partial_failing_export(model, cfg, tokenizer, stage, package):
            (stage / GRAPH).write_bytes(b"scores-only-graph")
            (package / "config.kv").write_text("format_version=3\n", encoding="utf-8")
            raise ValueError("CTC export needs both scores and valid lengths")

        with self._mock_prepare_env(export_fn=partial_failing_export), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "both scores and valid lengths"):
                prepare(output, "latest", None)
        self.assertFalse(output.exists() or output.is_symlink())
        entries = {p.name for p in self.workspace.iterdir() if not p.name.startswith("_")}
        self.assertEqual(entries, {"original"})
        verify_package(self.sibling, self.sibling_commit, self.sibling_receipt)

    def test_relative_output_prepare_succeeds_and_preserves_sibling(self):
        previous_cwd = Path.cwd()
        os.chdir(self.workspace)
        self.addCleanup(os.chdir, previous_cwd)

        stdout = io.StringIO()
        with self._mock_prepare_env(), redirect_stdout(stdout):
            prepare(Path("fitted"), "v0.1.0", None)

        lines = stdout.getvalue().strip().splitlines()
        self.assertTrue(lines[-1].startswith("Receipt SHA-256: "))
        receipt_sha = lines[-1].split(": ", 1)[1]
        verify_package(Path("fitted"), self.fitted_commit, receipt_sha)
        verify_package(Path("original"), self.sibling_commit, self.sibling_receipt)
        entries = {p.name for p in Path(".").iterdir() if not p.name.startswith("_")}
        self.assertEqual(entries, {"original", "fitted"})

    def test_cli_export_hf_and_verify_hf_wiring(self):
        import prepare_gpu_model

        output = self.workspace / "fitted"
        cache = self.workspace / "_cache"
        export_out = io.StringIO()
        with (
            self._mock_prepare_env() as (acquire_mock, _, _),
            patch.object(
                sys,
                "argv",
                ["prepare_gpu_model.py", "export-hf", str(output), "--revision", "v0.1.0", "--download-root", str(cache)],
            ),
            redirect_stdout(export_out),
        ):
            prepare_gpu_model.main()
        acquire_mock.assert_called_once_with("v0.1.0", cache)
        receipt_sha = export_out.getvalue().strip().splitlines()[-1].split(": ", 1)[1]

        verify_out = io.StringIO()
        with (
            patch.object(
                sys,
                "argv",
                ["prepare_gpu_model.py", "verify-hf", str(output), "--commit", self.fitted_commit, "--receipt-sha256", receipt_sha],
            ),
            redirect_stdout(verify_out),
        ):
            prepare_gpu_model.main()
        self.assertIn("Verified the selected FP32 package and source revision.", verify_out.getvalue())


if __name__ == "__main__":
    unittest.main()
