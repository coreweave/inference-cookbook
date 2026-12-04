# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: inference-cookbook

"""Replicated GLM KDA parameters opt into TP-domain gradient averaging."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
from cwtrain.integrations.launch import apply_patches

KDA_SOURCE = """import torch
import torch.nn as nn
from megatron.core.transformer.module import mark_keep_in_fp32

try:
    from fla.modules import FusedRMSNormGated, ShortConvolution
    from fla.ops.kda import chunk_kda
    from fla.ops.kda.gate import fused_kda_gate
except ImportError:
    FusedRMSNormGated = None
    ShortConvolution = None
    chunk_kda = None
    fused_kda_gate = None

from miles_plugins.models.cp_utils import build_gdn_cp_context


class Glm5NextKDA(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        conv_kernel_size: int,
        gate_lower_bound: float,
        rms_norm_eps: float,
    ):
        super().__init__()
        if ShortConvolution is None or chunk_kda is None:
            raise ImportError("GLM-5.3 KDA requires flash-linear-attention >= 0.4.2.")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.projection_size = num_heads * head_dim
        self.conv_kernel_size = conv_kernel_size
        self.gate_lower_bound = gate_lower_bound

        self.q_proj = nn.Linear(hidden_size, self.projection_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.projection_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.projection_size, bias=False)
        self.conv1d = ShortConvolution(
            hidden_size=3 * self.projection_size,
            kernel_size=conv_kernel_size,
            bias=False,
            activation="silu",
        )
        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.f_a_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.f_b_proj = nn.Linear(head_dim, self.projection_size, bias=False)
        self.g_a_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.g_b_proj = nn.Linear(head_dim, self.projection_size, bias=False)
        self.A_log = mark_keep_in_fp32(nn.Parameter(torch.zeros(num_heads, dtype=torch.float32)))
        self.dt_bias = mark_keep_in_fp32(\
nn.Parameter(torch.zeros(self.projection_size, dtype=torch.float32)))
        self.o_norm = FusedRMSNormGated(head_dim, eps=rms_norm_eps, activation="sigmoid")
        self.o_proj = nn.Linear(self.projection_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor):
        cp_context = build_gdn_cp_context(self, cu_seqlens, hidden_states.device)
        return cp_context
"""


class _FakeParam:
    def __init__(self, value: float = 0.0):
        self.value = value


class _FakeModule:
    def named_parameters(self, prefix: str = ""):
        for attr, value in self.__dict__.items():
            full = f"{prefix}{attr}"
            if isinstance(value, _FakeParam):
                yield full, value
            elif isinstance(value, _FakeModule):
                yield from value.named_parameters(prefix=f"{full}.")

    def parameters(self):
        return [param for _, param in self.named_parameters()]


class _FakeLinear(_FakeModule):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        self.weight = _FakeParam()
        if bias:
            self.bias = _FakeParam()


class _FakeShortConvolution(_FakeModule):
    def __init__(self, **kwargs):
        self.weight = _FakeParam()


class _FakeRMSNormGated(_FakeModule):
    def __init__(self, *args, **kwargs):
        self.weight = _FakeParam()


def _install_fake_kda_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Module = _FakeModule
    fake_nn.Parameter = lambda data: _FakeParam(data)
    fake_nn.Linear = _FakeLinear

    fake_torch = types.ModuleType("torch")
    fake_torch.nn = fake_nn
    fake_torch.Tensor = object
    fake_torch.float32 = "float32"
    fake_torch.zeros = lambda *shape, dtype=None: 0.0

    fake_megatron_module = types.ModuleType("megatron.core.transformer.module")
    fake_megatron_module.mark_keep_in_fp32 = lambda param: param

    fake_fla_modules = types.ModuleType("fla.modules")
    fake_fla_modules.FusedRMSNormGated = _FakeRMSNormGated
    fake_fla_modules.ShortConvolution = _FakeShortConvolution

    fake_fla_kda = types.ModuleType("fla.ops.kda")
    fake_fla_kda.chunk_kda = lambda *args, **kwargs: None
    fake_fla_gate = types.ModuleType("fla.ops.kda.gate")
    fake_fla_gate.fused_kda_gate = lambda *args, **kwargs: None

    fake_cp = types.ModuleType("miles_plugins.models.cp_utils")
    fake_cp.build_gdn_cp_context = lambda *args, **kwargs: None

    modules = {
        "torch": fake_torch,
        "torch.nn": fake_nn,
        "megatron": types.ModuleType("megatron"),
        "megatron.core": types.ModuleType("megatron.core"),
        "megatron.core.transformer": types.ModuleType("megatron.core.transformer"),
        "megatron.core.transformer.module": fake_megatron_module,
        "fla": types.ModuleType("fla"),
        "fla.modules": fake_fla_modules,
        "fla.ops": types.ModuleType("fla.ops"),
        "fla.ops.kda": fake_fla_kda,
        "fla.ops.kda.gate": fake_fla_gate,
        "miles_plugins": types.ModuleType("miles_plugins"),
        "miles_plugins.models": types.ModuleType("miles_plugins.models"),
        "miles_plugins.models.cp_utils": fake_cp,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def _load_kda_class(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Glm5NextKDA


def test_kda_parameters_opt_into_tp_gradient_averaging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_fake_kda_deps(monkeypatch)
    target = tmp_path / "miles_plugins/models/glm5_next/kda.py"
    target.parent.mkdir(parents=True)
    target.write_text(KDA_SOURCE)

    unpatched_cls = _load_kda_class(target, f"_test_unpatched_kda_{id(tmp_path)}")
    unpatched = unpatched_cls(16, 2, 8, 4, -5.0, 1e-6)
    assert all(
        not getattr(p, "average_gradients_across_tp_domain", False) for p in unpatched.parameters()
    )

    patch = (
        Path(__file__).resolve().parents[1]
        / "patches/0007-synchronize-replicated-kda-gradients.patch"
    )
    apply_patches(tmp_path, [patch], tested="miles v0.2.0")

    patched_cls = _load_kda_class(target, f"_test_patched_kda_{id(tmp_path)}")
    patched = patched_cls(16, 2, 8, 4, -5.0, 1e-6)
    named = dict(patched.named_parameters())
    assert set(named) == {
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "conv1d.weight",
        "b_proj.weight",
        "f_a_proj.weight",
        "f_b_proj.weight",
        "g_a_proj.weight",
        "g_b_proj.weight",
        "A_log",
        "dt_bias",
        "o_norm.weight",
        "o_proj.weight",
    }
    assert all(
        getattr(p, "average_gradients_across_tp_domain", False) is True for p in named.values()
    )
