# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the opt-in Hy4.1 mixed-precision EP8 path."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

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
