# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: inference-cookbook

"""GLM-5.3-Flash export emits canonical HF names and serving checkpoint dtypes."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from cwtrain.integrations.launch import apply_patches

GLM5_NEXT_SOURCE = '''"""Upstream GLM-5.3-Flash exporter snippet.

can be emitted as one `hc_*_scale` tensor. Names are the checkpoint's: the text stack under `model.language_model.`.
"""

import re

import torch

from .deepseekv3 import convert_deepseekv3_to_hf

_KDA_SUFFIX_MAPPING = {
    f"self_attention.kda.{weight_name}": f"self_attn.{weight_name}"
    for weight_name in [
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "b_proj.weight",
        "f_a_proj.weight",
        "f_b_proj.weight",
        "g_a_proj.weight",
        "g_b_proj.weight",
        "A_log",
        "dt_bias",
        "o_norm.weight",
        "o_proj.weight",
    ]
}

_INDEXER_SUFFIX_MAPPING = {
    "self_attention.wq_b.weight": "self_attn.indexer.wq_b.weight",
    "self_attention.wk.weight": "self_attn.indexer.wk.weight",
    "self_attention.weights_proj.weight": "self_attn.indexer.weights_proj.weight",
    "self_attention.k_norm.weight": "self_attn.indexer.k_norm.weight",
    "self_attention.k_norm.bias": "self_attn.indexer.k_norm.bias",
    "self_attention.index_kpool_compress_gate": "self_attn.indexer.index_kpool_compress_gate",
    "self_attention.index_kpool_compress_ape": "self_attn.indexer.index_kpool_compress_ape",
}

_HC_SUFFIX_MAPPING = {
    "self_attention_hyper_connection.mapping_proj.weight": "hc_attn_fn",
    "self_attention_hyper_connection.bias": "hc_attn_base",
    "mlp_hyper_connection.mapping_proj.weight": "hc_ffn_fn",
    "mlp_hyper_connection.bias": "hc_ffn_base",
}

_HC_ALPHA_ORDER = ("alpha_pre", "alpha_post", "alpha_res")
_HC_SITE_TO_SCALE = {
    "self_attention_hyper_connection": "hc_attn_scale",
    "mlp_hyper_connection": "hc_ffn_scale",
}

_LAYER_PATTERN = re.compile(r"module\\.module\\.decoder\\.layers\\.(\\d+)\\.(.+)")
_HC_ALPHA_PATTERN = re.compile(
    r"(self_attention_hyper_connection|mlp_hyper_connection)\\.(alpha_pre|alpha_post|alpha_res)$"
)

_hc_scale_buffers: dict[tuple[str, str], dict[str, torch.Tensor]] = {}


def _convert_hc_scale(layer_idx: str, site: str, alpha_name: str, param: torch.Tensor):
    buffer = _hc_scale_buffers.setdefault((layer_idx, site), {})
    buffer[alpha_name] = param
    if len(buffer) < len(_HC_ALPHA_ORDER):
        return []
    _hc_scale_buffers.pop((layer_idx, site))
    scale = torch.cat([buffer[name].reshape(1) for name in _HC_ALPHA_ORDER])
    return [(f"model.layers.{layer_idx}.{_HC_SITE_TO_SCALE[site]}", scale)]


def convert_glm5_next_to_hf(args, name, param):
    return [
        (hf_name.replace("model.", "model.language_model.", 1) if hf_name.startswith("model.") else hf_name, tensor)
        for hf_name, tensor in _convert_text_stack(args, name, param)
    ]


def _convert_text_stack(args, name, param):
    match = _LAYER_PATTERN.match(name)
    if match:
        layer_idx, rest = match.groups()

        hf_suffix = _KDA_SUFFIX_MAPPING.get(rest) or _INDEXER_SUFFIX_MAPPING.get(rest) \
or _HC_SUFFIX_MAPPING.get(rest)
        if hf_suffix is not None:
            return [(f"model.layers.{layer_idx}.{hf_suffix}", param)]

        if rest == "self_attention.kda.conv1d.weight":
            q_conv, k_conv, v_conv = param.chunk(3, dim=0)
            return [
                (f"model.layers.{layer_idx}.self_attn.q_conv1d.weight", q_conv),
                (f"model.layers.{layer_idx}.self_attn.k_conv1d.weight", k_conv),
                (f"model.layers.{layer_idx}.self_attn.v_conv1d.weight", v_conv),
            ]

        alpha_match = _HC_ALPHA_PATTERN.match(rest)
        if alpha_match:
            site, alpha_name = alpha_match.groups()
            return _convert_hc_scale(layer_idx, site, alpha_name, param)

    return convert_deepseekv3_to_hf(args, name, param)
'''

INIT_SOURCE = """from .glm5_next import convert_glm5_next_to_hf


def convert_to_hf_names(args, model_name, name, param) -> list[str]:
    return [hf_name for hf_name, _ in _convert_to_hf_core(args, model_name, name, param)]


def _convert_to_hf_core(args, model_name, name, param):
    model_name = model_name.lower()
    if model_name in {"musesparkconfig", "muse_spark"}:
        converted_named_tensors = convert_muse_spark_1x_to_hf(args, name, param)
    elif "glm5_next" in model_name or "glm5next" in model_name:
        converted_named_tensors = convert_glm5_next_to_hf(args.backend, name, param)
    elif (
        "glm4moelite" in model_name
        or "deepseekv3" in model_name
    ):
        converted_named_tensors = convert_deepseekv3_to_hf(args.backend, name, param)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return converted_named_tensors
"""


class FakeTensor:
    """Minimal tensor stand-in supporting dtype conversion, chunk, and reshape."""

    def __init__(self, data, dtype: str = "float32", *, is_meta: bool = False):
        self.data = data
        self.dtype = dtype
        self.is_meta = is_meta

    def to(self, *, dtype: str) -> FakeTensor:
        return FakeTensor(self.data, dtype=dtype, is_meta=self.is_meta)

    def chunk(self, count: int, dim: int = 0) -> tuple[FakeTensor, ...]:
        assert dim == 0
        step = len(self.data) // count
        return tuple(
            FakeTensor(self.data[i * step : (i + 1) * step], dtype=self.dtype, is_meta=self.is_meta)
            for i in range(count)
        )

    def reshape(self, *shape: int) -> FakeTensor:
        assert shape == (1,)
        return FakeTensor([self.data], dtype=self.dtype, is_meta=self.is_meta)


def _install_fake_runtime(
    monkeypatch: pytest.MonkeyPatch, shard_dtypes: dict[Path, dict[str, str]]
):
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = FakeTensor
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.float32 = "float32"
    fake_torch.float64 = "float64"
    fake_torch.cat = lambda items: FakeTensor(
        [value for item in items for value in item.data], dtype=items[0].dtype
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeSafeOpen:
        def __init__(self, path: Path, framework: str, device: str):
            assert framework == "pt" and device == "cpu"
            self._dtypes = shard_dtypes[Path(path)]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_slice(self, name: str):
            dtype = self._dtypes[name]
            return SimpleNamespace(get_dtype=lambda: dtype)

    fake_safetensors = types.ModuleType("safetensors")
    fake_safetensors.safe_open = _FakeSafeOpen
    monkeypatch.setitem(sys.modules, "safetensors", fake_safetensors)


@pytest.fixture
def patched_exporter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pkg_dir = tmp_path / "miles/backends/megatron_utils/megatron_to_hf"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "glm5_next.py").write_text(GLM5_NEXT_SOURCE)
    (pkg_dir / "__init__.py").write_text(INIT_SOURCE)

    patch = Path(__file__).resolve().parents[1] / "patches/0005-glm5-next-serving-export.patch"
    apply_patches(tmp_path, [patch], tested="miles v0.2.1")

    shard_dtypes: dict[Path, dict[str, str]] = {}
    _install_fake_runtime(monkeypatch, shard_dtypes)

    delegated: dict[str, list[tuple[str, FakeTensor]]] = {}
    pkg_name = f"_test_megatron_to_hf_{id(tmp_path)}"
    deepseek_mod = types.ModuleType(f"{pkg_name}.deepseekv3")
    deepseek_mod.convert_deepseekv3_to_hf = lambda args, name, param: delegated[name]
    monkeypatch.setitem(sys.modules, deepseek_mod.__name__, deepseek_mod)

    init_spec = importlib.util.spec_from_file_location(
        pkg_name,
        pkg_dir / "__init__.py",
        submodule_search_locations=[str(pkg_dir)],
    )
    assert init_spec and init_spec.loader
    pkg_mod = importlib.util.module_from_spec(init_spec)
    monkeypatch.setitem(sys.modules, pkg_name, pkg_mod)

    glm_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.glm5_next", pkg_dir / "glm5_next.py"
    )
    assert glm_spec and glm_spec.loader
    glm_mod = importlib.util.module_from_spec(glm_spec)
    monkeypatch.setitem(sys.modules, glm_mod.__name__, glm_mod)
    glm_spec.loader.exec_module(glm_mod)
    init_spec.loader.exec_module(pkg_mod)

    return SimpleNamespace(
        glm5_next=glm_mod,
        init=pkg_mod,
        delegated=delegated,
        shard_dtypes=shard_dtypes,
    )


def test_canonical_hf_names_for_glm_specific_and_shared_weights(patched_exporter):
    convert = patched_exporter.glm5_next.convert_glm5_next_to_hf

    # KDA direct mapping
    [(name, tensor)] = convert(
        None,
        "module.module.decoder.layers.0.self_attention.kda.A_log",
        FakeTensor([1.0]),
    )
    assert name == "model.language_model.layers.0.self_attn.A_log"
    assert tensor.dtype == "float32"

    # KDA conv1d split
    conv_items = convert(
        None,
        "module.module.decoder.layers.2.self_attention.kda.conv1d.weight",
        FakeTensor([1, 2, 3]),
    )
    assert [n for n, _ in conv_items] == [
        "model.language_model.layers.2.self_attn.q_conv1d.weight",
        "model.language_model.layers.2.self_attn.k_conv1d.weight",
        "model.language_model.layers.2.self_attn.v_conv1d.weight",
    ]

    # mHC buffered scale concatenation
    assert (
        convert(
            None,
            "module.module.decoder.layers.4.self_attention_hyper_connection.alpha_pre",
            FakeTensor(1.0),
        )
        == []
    )
    assert (
        convert(
            None,
            "module.module.decoder.layers.4.self_attention_hyper_connection.alpha_post",
            FakeTensor(2.0),
        )
        == []
    )
    [(scale_name, scale_tensor)] = convert(
        None,
        "module.module.decoder.layers.4.self_attention_hyper_connection.alpha_res",
        FakeTensor(3.0),
    )
    assert scale_name == "model.language_model.layers.4.hc_attn_scale"
    assert scale_tensor.data == [1.0, 2.0, 3.0]

    # Delegated shared-converter weights: lm_head stays top-level; text weights nest under
    # model.language_model.
    cases = {
        "module.module.output_layer.weight": ("lm_head.weight", "lm_head.weight"),
        "module.module.embedding.word_embeddings.weight": (
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ),
        "module.module.decoder.final_layernorm.weight": (
            "model.norm.weight",
            "model.language_model.norm.weight",
        ),
        "module.module.decoder.layers.7.mlp.router.weight": (
            "model.layers.7.mlp.gate.weight",
            "model.language_model.layers.7.mlp.gate.weight",
        ),
    }
    for megatron_name, (deepseek_name, expected_name) in cases.items():
        patched_exporter.delegated[megatron_name] = [(deepseek_name, FakeTensor([0.5]))]
        [(actual_name, _)] = convert(None, megatron_name, FakeTensor([0.5]))
        assert actual_name == expected_name


def test_convert_to_hf_names_skips_checkpoint_io_for_meta_tensors(patched_exporter):
    args = SimpleNamespace(backend=SimpleNamespace(), hf_checkpoint="org/hub-model-id")
    names = patched_exporter.init.convert_to_hf_names(
        args,
        "glm5_next",
        "module.module.decoder.layers.0.self_attention_hyper_connection.mapping_proj.weight",
        FakeTensor([], dtype="float32", is_meta=True),
    )
    assert names == ["model.language_model.layers.0.hc_attn_fn"]


@pytest.mark.parametrize(
    ("megatron_suffix", "hf_suffix"),
    [
        ("self_attention_hyper_connection.mapping_proj.weight", "hc_attn_fn"),
        ("mlp_hyper_connection.mapping_proj.weight", "hc_ffn_fn"),
        ("self_attention.index_kpool_compress_ape", "self_attn.indexer.index_kpool_compress_ape"),
    ],
)
def test_serving_projection_dtypes_match_sharded_checkpoint(
    patched_exporter, tmp_path: Path, megatron_suffix: str, hf_suffix: str
):
    ckpt = tmp_path / "hf-sharded"
    ckpt.mkdir()
    hf_name = f"model.language_model.layers.0.{hf_suffix}"
    shard = ckpt / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"")
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {hf_name: shard.name}})
    )
    patched_exporter.shard_dtypes[shard] = {hf_name: "BF16"}

    training_param = FakeTensor([1.0, 2.0], dtype="float32")
    args = SimpleNamespace(backend=SimpleNamespace(), hf_checkpoint=str(ckpt))
    [(exported_name, exported_tensor)] = patched_exporter.init._convert_to_hf_core(
        args,
        "glm5_next",
        f"module.module.decoder.layers.0.{megatron_suffix}",
        training_param,
    )
    assert exported_name == hf_name
    assert exported_tensor.dtype == "bfloat16"
    # FP32 training parameter itself is not mutated
    assert training_param.dtype == "float32"


def test_single_file_checkpoint_non_projections_and_error_handling(
    patched_exporter, tmp_path: Path
):
    ckpt = tmp_path / "hf-single"
    ckpt.mkdir()
    shard = ckpt / "model.safetensors"
    shard.write_bytes(b"")
    attn_fn = "model.language_model.layers.1.hc_attn_fn"
    ffn_fn = "model.language_model.layers.1.hc_ffn_fn"
    patched_exporter.shard_dtypes[shard] = {attn_fn: "F16", ffn_fn: "I32"}

    convert = patched_exporter.glm5_next.convert_glm5_next_to_hf

    # Single-file checkpoint casts FP32 projection to stored F16
    [(name, tensor)] = convert(
        None,
        "module.module.decoder.layers.1.self_attention_hyper_connection.mapping_proj.weight",
        FakeTensor([1.0], dtype="float32"),
        hf_checkpoint=str(ckpt),
    )
    assert name == attn_fn
    assert tensor.dtype == "float16"

    # Unsupported storage dtype raises rather than silently skipping
    with pytest.raises(ValueError, match="Unsupported GLM projection storage dtype I32"):
        convert(
            None,
            "module.module.decoder.layers.1.mlp_hyper_connection.mapping_proj.weight",
            FakeTensor([1.0], dtype="float32"),
            hf_checkpoint=str(ckpt),
        )

    # Non-projection tensors stay FP32 without consulting the serving checkpoint
    [(base_name, base_tensor)] = convert(
        None,
        "module.module.decoder.layers.1.self_attention_hyper_connection.bias",
        FakeTensor([1.0], dtype="float32"),
        hf_checkpoint=str(ckpt),
    )
    assert base_name == "model.language_model.layers.1.hc_attn_base"
    assert base_tensor.dtype == "float32"

    # Omitting hf_checkpoint leaves training tensor dtype unchanged
    [(no_ckpt_name, no_ckpt_tensor)] = convert(
        None,
        "module.module.decoder.layers.1.self_attention_hyper_connection.mapping_proj.weight",
        FakeTensor([1.0], dtype="float32"),
    )
    assert no_ckpt_name == attn_fn
    assert no_ckpt_tensor.dtype == "float32"

    # Passing an hf_checkpoint with no safetensors files raises rather than silently skipping cast
    empty_dir = tmp_path / "empty-ckpt"
    empty_dir.mkdir()
    for bad_location in (str(empty_dir), str(tmp_path / "missing-ckpt"), "org/hub-model-id"):
        with pytest.raises(FileNotFoundError, match="has neither model.safetensors.index.json"):
            convert(
                None,
                "module.module.decoder.layers.1.self_attention_hyper_connection.mapping_proj.weight",
                FakeTensor([1.0], dtype="float32"),
                hf_checkpoint=bad_location,
            )
