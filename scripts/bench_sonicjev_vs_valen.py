#!/usr/bin/env python3
"""
Head-to-head benchmark: SonicJev vs Valen-Decision vs NanoJev
Measures GGUF size (MiB), llama-bench throughput (pp/tg tok/s), and single-pass decision accuracy.

Usage (Colab or local RTX 4060):
  python scripts/bench_sonicjev_vs_valen.py \
    --llama-bench /content/llama.cpp/build/bin/llama-bench \
    --eval-json /content/eval.json \
    --models \
      SonicJev-0.8B=/content/work/SonicJev-0.8B/SonicJev-0.8B-IQ3_XS.gguf \
      Valen-0.8B=/content/target/Valen-Decision-1.5-0.8B-Q5_K_M.gguf
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


def bench_gguf(llama_bench: Path, gguf_path: Path, ngl: int = 99) -> dict[str, str]:
    size_mib = round(gguf_path.stat().st_size / (1024 * 1024), 1)
    pp_tps, tg_tps = "n/a", "n/a"
    if llama_bench.is_file():
        cmd = [str(llama_bench), "-m", str(gguf_path), "-ngl", str(ngl), "-p", "256", "-n", "32", "-r", "3"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        out = res.stdout + "\n" + res.stderr
        m_pp = re.search(r"pp256\s*\|\s*([\d.]+)", out)
        m_tg = re.search(r"tg32\s*\|\s*([\d.]+)", out)
        if m_pp:
            pp_tps = m_pp.group(1)
        if m_tg:
            tg_tps = m_tg.group(1)
    return {"size_mib": f"{size_mib}", "pp256_tps": pp_tps, "tg32_tps": tg_tps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-bench", type=Path, default=Path("/content/llama.cpp/build/bin/llama-bench"))
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--models", nargs="+", required=True, help="name=path_to_gguf")
    args = ap.parse_args()

    rows = []
    for item in args.models:
        name, path_str = item.split("=", 1)
        p = Path(path_str)
        if not p.is_file():
            print(f"[Skip] Missing {p}")
            continue
        stats = bench_gguf(args.llama_bench, p, args.ngl)
        rows.append((name, stats["size_mib"], stats["pp256_tps"], stats["tg32_tps"]))

    print("\n| Model | GGUF Size (MiB) | Prefill pp256 (tok/s) | Decode tg32 (tok/s) |")
    print("| :--- | :--- | :--- | :--- |")
    for name, sz, pp, tg in rows:
        print(f"| `{name}` | {sz} | {pp} | {tg} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
