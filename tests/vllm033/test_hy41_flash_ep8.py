# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the opt-in Hy4.1 mixed-precision EP8 path."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash.deepep1536_phase import mask_graph_inputs
from hcu_vllm_das.models.hy_v4_flash.engram_ep8 import ep8_options
from hcu_vllm_das.models.hy_v4_flash.quantization import validate_flash_quant_config


def recipe():
    def group(bits, strategy):
        activation = dict(
            type="float", num_bits=8, dynamic=True, symmetric=True, strategy=strategy
        )
        if strategy == "group":
            activation["group_size"] = 128
        return dict(
            targets=["Linear"],
            format="pack-quantized" if bits == 4 else "float-quantized",
            weights=dict(
                type="int" if bits == 4 else "float",
                num_bits=bits,
                dynamic=False,
                symmetric=True,
                strategy="channel",
            ),
            input_activations=activation,
        )

    draft = group(8, "tensor")
    draft.update(dfly_lc_proj=group(4, "token"), dfly_private_lm_head=group(8, "group"))
    return dict(
        quant_method="compressed-tensors",
        format="mixed-precision",
        quantization_status="compressed",
        config_groups=dict(
            linear_fp8=group(8, "group"), moe_int4=group(4, "token"), draft_fp8_block_dfly=draft
        ),
    )


def test_serialized_recipe_is_opt_in_and_immutable(monkeypatch):
    cfg = recipe()
    original = deepcopy(cfg)
    monkeypatch.delenv("HCU_HY41_MIXED_CHANNEL", raising=False)
    with pytest.raises(ValueError):
        validate_flash_quant_config(cfg)
    monkeypatch.setenv("HCU_HY41_MIXED_CHANNEL", "1")
    assert validate_flash_quant_config(cfg) == "mixed_channel"
    assert cfg == original
    for key in cfg["config_groups"]:
        broken = deepcopy(cfg)
        broken["config_groups"][key]["weights"]["strategy"] = "group"
        with pytest.raises(ValueError):
            validate_flash_quant_config(broken)
    del cfg["config_groups"]["draft_fp8_block_dfly"]["dfly_lc_proj"]
    with pytest.raises(ValueError):
        validate_flash_quant_config(cfg)


@pytest.mark.parametrize(
    ("length", "live"), [(66, 52), (384, 276), (384, 384), (6, 0), (6, 1), (96, 72)]
)
def test_mask_excludes_padding_only(length, live):
    mask = torch.ones(384, 1, dtype=torch.bool)
    mask[live:] = False
    x = torch.randn(length, 1536, dtype=torch.bfloat16)
    weights = torch.rand(length, 16)
    ids = torch.randint(0, 512, (length, 16))
    x[live:] = float("nan")
    weights[live:] = float("inf")
    out = mask_graph_inputs(mask, x, weights, ids)
    for src, dst in zip((x, weights, ids), out):
        assert torch.equal(src[:live], dst[:live])
        assert torch.isfinite(dst).all()
    assert (out[2][live:] == -1).all()
    if live:
        x[0] = float("nan")
        assert torch.isnan(mask_graph_inputs(mask, x, weights, ids)[0][0]).all()


def test_ep8_storage_is_exclusive():
    cfg = NS(
        additional_config={"hyv4_flash_engram_ep8": True},
        parallel_config=NS(
            data_parallel_size_local=8,
            enable_expert_parallel=True,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=8,
        ),
        load_config=NS(load_format="safetensors"),
        scheduler_config=NS(max_num_batched_tokens=384),
        compilation_config=NS(cudagraph_capture_sizes=[6, 12, 66]),
    )
    assert ep8_options(cfg) == 384
    for key in (
        "hyv4_flash_engram_cpu_offload",
        "hyv4_flash_engram_ep16",
        "hyv4_flash_engram_shared",
    ):
        cfg.additional_config[key] = True
        with pytest.raises(ValueError):
            ep8_options(cfg)
        del cfg.additional_config[key]


@pytest.mark.parametrize(("profile", "acceptance"), [("256k", 4.4575), ("1m", 4.042)])
def test_standalone_role_options(profile, acceptance):
    make = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "experiments/hy41_flash_ep8/serve.py")
    )["make_command"]
    cmd, env = make("model", "config", profile)
    assert env["HY41_LL_LIVE_ROWS"] == "1" and env["VLLM_USE_AOT_COMPILE"] == "0"
    assert cmd[cmd.index("--data-parallel-size") + 1] == "8"
    assert json.loads(cmd[cmd.index("--speculative-config") + 1]) == dict(
        method="dfly",
        num_speculative_tokens=5,
        rejection_sample_method="synthetic",
        synthetic_acceptance_length=acceptance,
    )
    cmd, env = make("model", "config", profile, {"socket": "owner.sock", "run_id": "test"})
    assert env["HY41_STANDALONE_P"] == "1"
    assert "--speculative-config" not in cmd
    assert cmd[cmd.index("--prefill-context-parallel-size") + 1] == "8"
