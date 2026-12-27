# SPDX-License-Identifier: Apache-2.0
# Hy4.1 DFly 2.1 reference path for vLLM 0.33; no adaptive verification.
# See upstream vllm-project/vllm d9162342dbdaec8fca5f6dba70ec01c506fc1d9d
# vllm/models/hy_v4/nvidia/dfly.py and common/dfly_speculator.py.
import torch
from torch import nn
from torch.nn import functional as F
from .mixed_channel import qdq, FP8Channel


class DraftFP8(FP8Channel):
    def apply(self, layer, x, bias=None):
        # draft_fp8_block_dfly has dynamic per-tensor activations.
        return F.linear(qdq(x.reshape(1, -1)).view_as(x), layer.weight, bias)


class DraftOutput(nn.Module):
    def __init__(self, cfg, weights):
        super().__init__()
        self.eps = cfg.rms_norm_eps
        d, r, m, v = (
            cfg.hidden_size,
            cfg.logit_correction_rank,
            cfg.logit_correction_intermediate_size,
            cfg.vocab_size,
        )

        def take(n, shape, dtype):
            if n not in weights:
                raise ValueError(f"Missing DFly tensor: {n}")
            t = weights.pop(n)
            if tuple(t.shape) != shape or t.dtype != dtype:
                raise ValueError((n, t.shape, t.dtype))
            return t

        def save(n, t):
            self.register_buffer(n, t.contiguous(), persistent=False)

        sw = take("lm_head.weight_scale", (v, 1), torch.float32)
        w = take("lm_head.weight", (v, d), torch.float8_e4m3fn)
        save("weight", (w.float() * sw).to(torch.bfloat16))
        for name in ("hidden_norm", "embed_norm"):
            save(name, take("logit_correction." + name + ".weight", (d,), torch.bfloat16))
        save(
            "slots",
            take(
                "logit_correction.slot_scale", (cfg.logit_correction_num_slots,), torch.bfloat16
            ),
        )
        for key, out, inp in [
            ("gate", m, 2 * d),
            ("up", m, 2 * d),
            ("down", r, m),
            ("out", v, r),
        ]:
            name = "logit_correction." + key + "_proj.weight"
            words = take(name + "_packed", (out, inp // 8), torch.int32)
            scale = take(name + "_scale", (out, 1), torch.bfloat16)
            shape = take(name + "_shape", (2,), torch.int64)
            if shape.tolist() != [out, inp]:
                raise ValueError((name, shape))
            shifts = torch.arange(0, 32, 4, device=words.device, dtype=torch.int32)
            codes = ((words.unsqueeze(-1) >> shifts) & 15).reshape(out, inp) - 8
            save(key, (codes.float() * scale.float()).bfloat16())
        if weights:
            raise ValueError(list(weights))

    def forward(self, h, prev, slot):
        logits = F.linear(qdq(h, 128), self.weight)

        def norm(a, w):
            return F.rms_norm(a, (a.shape[-1],), w, self.eps)

        u = qdq(torch.cat((norm(h, self.hidden_norm), norm(prev, self.embed_norm)), dim=-1))
        act = F.silu(F.linear(u, self.gate)) * F.linear(u, self.up)
        low = F.linear(qdq(act), self.down) * self.slots[slot]
        return (logits + F.linear(qdq(low), self.out)).float()
