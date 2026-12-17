#!/usr/bin/env python3
"""
Sensitivity- and architecture-guided mixed-precision bit-width allocator for GGUF models
(supports both MoE and Dense architectures, from extreme IQ2/IQ3 to Q4_0/Q4_K).

Inspired by lookatmyquant's KL/Fisher budget allocation, this script pairs imatrix
activation energy (and MoE routing skew) with architectural sensitivity priors
(e.g., MLA / KDA linear attention > early/late dense FFN > ffn_down > ffn_up/gate)
while preserving llama.cpp CUDA fusion invariants.

Outputs a --tensor-type-file consumable by llama-quantize.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

BPW = {
    "iq1_s": 1.5625,
    "iq1_m": 1.75,
    "iq2_xxs": 2.0625,
    "iq2_xs": 2.3125,
    "iq2_s": 2.50,
    "iq3_xxs": 3.0625,
    "iq3_xs": 3.30,
    "iq4_xs": 4.25,
    "iq4_nl": 4.50,
    "q4_0": 4.50,
    "q4_K": 4.50,
    "q5_0": 5.50,
    "q5_K": 5.50,
    "q6_K": 6.5625,
    "q8_0": 8.50,
}


def _find_gguf_py() -> Path | None:
    candidates = [
        Path(__file__).resolve().parents[2] / "llama.cpp" / "gguf-py",
        Path(r"g:\GitHub\llama.cpp\gguf-py"),
    ]
    for p in candidates:
        if (p / "gguf").is_dir():
            return p
    return None


def load_imatrix_scores(imatrix_path: Path | None) -> dict[str, tuple[float, float]]:
    """Returns {tensor_name: (mean_energy, routing_cv)} from a GGUF imatrix file."""
    if imatrix_path is None:
        return {}
    from gguf import GGUFReader

    reader = GGUFReader(str(imatrix_path), "r")
    values: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    for t in reader.tensors:
        if t.name.endswith(".values"):
            values[t.name[:-7]] = np.array(t.data, dtype=np.float64).ravel()
        elif t.name.endswith(".counts"):
            counts[t.name[:-7]] = np.array(t.data, dtype=np.float64).ravel()

    out: dict[str, tuple[float, float]] = {}
    for name, val in values.items():
        cnt = counts.get(name)
        mean_e = float(np.mean(np.abs(val))) if val.size else 1.0
        cv = 0.0
        if cnt is not None and cnt.size > 1:
            mean_c = max(float(np.mean(cnt)), 1.0)
            cv = float(np.std(cnt) / mean_c)
        out[name] = (math.log1p(mean_e), cv)
    return out


def _layer_index(name: str) -> int | None:
    if name.startswith("blk."):
        parts = name.split(".", 2)
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1])
    return None


def arch_prior(name: str, is_moe: bool, max_layer: int) -> tuple[float, bool]:
    """
    Returns (sensitivity_weight, fusion_locked).
    Handles both MoE (KDA/MLA + routed/shared experts) and Dense models.
    fusion_locked=True prevents upgrading up/gate projections independently of MoE experts,
    preserving llama.cpp's 6-node shared+routed CUDA fusion.
    """
    if name in ("token_embd.weight", "output.weight", "output_norm.weight") or "norm" in name:
        return 0.0, True
    if not name.endswith(".weight"):
        return 0.0, True
    if any(k in name for k in ("ffn_gate_inp", "exp_probs_b", "ssm_", "rope_freqs")):
        return 0.0, True

    idx = _layer_index(name)
    is_edge_layer = (idx == 0) or (max_layer > 0 and idx == max_layer)

    if is_moe:
        if any(k in name for k in ("ffn_up_exps", "ffn_gate_exps", "ffn_up_shexp", "ffn_gate_shexp")):
            return 0.35, True
        if any(k in name for k in ("attn_q_a.", "attn_q_b.", "attn_kv_a_mqa.", "attn_kv_b.")):
            return 4.5, False
        if any(k in name for k in ("attn_q.", "attn_k.", "attn_v.", "attn_output.", "attn_qkv.")):
            return 3.5, False
        if idx == 0 and "ffn_" in name:
            return 3.8, False
        if "ffn_down_shexp" in name:
            return 3.2, False
        if "ffn_down_exps" in name:
            return 1.2, False
        return 1.0, False

    # Dense model priors: attention + first/last layer + down_proj > up/gate_proj
    if any(k in name for k in ("attn_q_a.", "attn_q_b.", "attn_kv_a_mqa.", "attn_kv_b.")):
        return 4.2, False
    if any(k in name for k in ("attn_q.", "attn_k.", "attn_v.", "attn_output.", "attn_qkv.")):
        return 3.6 if is_edge_layer else 3.0, False
    if "ffn_down" in name:
        return 3.2 if is_edge_layer else 2.2, False
    if "ffn_up" in name or "ffn_gate" in name:
        return 2.4 if is_edge_layer else 1.2, False
    return 1.0, False


def build_plan(
    model_path: Path,
    imatrix_path: Path | None,
    base_type: str,
    target_bpw: float,
    upgrade_tiers: Iterable[str] | None = None,
) -> tuple[list[str], float, float, str]:
    from gguf import GGUFReader

    im_scores = load_imatrix_scores(imatrix_path)
    reader = GGUFReader(str(model_path), "r")

    is_moe = any("exps" in t.name for t in reader.tensors)
    layer_ids = [idx for t in reader.tensors if (idx := _layer_index(t.name)) is not None]
    max_layer = max(layer_ids) if layer_ids else 0

    base_bpw = BPW[base_type]
    if upgrade_tiers is None:
        if base_bpw < 3.5:
            upgrade_tiers = ("q4_K", "q6_K", "q8_0")
        else:
            upgrade_tiers = ("q6_K", "q8_0")

    items = []
    total_params = 0
    for t in reader.tensors:
        n_params = int(np.prod(t.shape)) if len(t.shape) else 0
        if n_params <= 0:
            continue
        total_params += n_params
        prior, locked = arch_prior(t.name, is_moe=is_moe, max_layer=max_layer)
        energy, cv = im_scores.get(t.name, (1.0, 0.0))
        score = prior * max(0.25, energy) * (1.0 + 0.35 * cv)
        items.append({
            "name": t.name,
            "n_params": n_params,
            "locked": locked,
            "score": score,
            "dtype": base_type,
        })

    current_bits = sum(it["n_params"] * BPW[it["dtype"]] for it in items)
    budget_bits = total_params * target_bpw

    for tier in upgrade_tiers:
        tier_bpw = BPW[tier]
        if tier_bpw <= base_bpw:
            continue
        candidates = [
            it for it in items
            if not it["locked"] and it["score"] > 0 and BPW[it["dtype"]] < tier_bpw
        ]
        candidates.sort(key=lambda it: it["score"] / (tier_bpw - BPW[it["dtype"]]), reverse=True)
        for it in candidates:
            delta_bits = it["n_params"] * (tier_bpw - BPW[it["dtype"]])
            if current_bits + delta_bits <= budget_bits:
                it["dtype"] = tier
                current_bits += delta_bits

    rules = [f"{it['name']}={it['dtype']}" for it in items if it["dtype"] != base_type]
    arch_kind = "MoE" if is_moe else "Dense"
    return rules, base_bpw, current_bits / max(1, total_params), arch_kind


def main() -> int:
    gguf_py = _find_gguf_py()
    if gguf_py is not None and str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))

    ap = argparse.ArgumentParser(description="Auto mixed-precision planner for llama-quantize (MoE & Dense)")
    ap.add_argument("--model", type=Path, required=True, help="Source GGUF model (BF16/F16/Q8_0)")
    ap.add_argument("--imatrix", type=Path, default=None, help="Optional GGUF imatrix file")
    ap.add_argument("--base-type", default="q4_0", choices=sorted(BPW.keys()))
    ap.add_argument("--target-bpw", type=float, default=4.70, help="Target bits per weight")
    ap.add_argument("--output", type=Path, required=True, help="Output --tensor-type-file path")
    args = ap.parse_args()

    rules, base_bpw, final_bpw, arch_kind = build_plan(
        args.model, args.imatrix, args.base_type, args.target_bpw
    )
    args.output.write_text("\n".join(rules) + ("\n" if rules else ""), encoding="utf-8")
    print(f"[{arch_kind}] Base BPW: {base_bpw:.4f} -> Planned BPW: {final_bpw:.4f} ({len(rules)} tensor overrides)")
    print(f"Wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
