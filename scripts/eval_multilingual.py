#!/usr/bin/env python3
"""
Zero-shot Multilingual Benchmark (20 diverse languages from Davlan/sib200 across Qwen3.5's 100+ language families).
Evaluates SonicJev-0.8B / 2B / 4B on RTX 4060 via llama-server (--pooling last --embd-normalize -1).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sonicjev import SonicJevClient
import bench_head_to_head as bhh

LANGS_20 = [
    ("zho_Hans", "zh-CN"), ("zho_Hant", "zh-TW"), ("eng_Latn", "en"), ("jpn_Jpan", "ja"),
    ("kor_Hang", "ko"), ("fra_Latn", "fr"), ("deu_Latn", "de"), ("spa_Latn", "es"),
    ("ita_Latn", "it"), ("por_Latn", "pt"), ("rus_Cyrl", "ru"), ("arb_Arab", "ar"),
    ("hin_Deva", "hi"), ("tha_Thai", "th"), ("vie_Latn", "vi"), ("ind_Latn", "id"),
    ("zsm_Latn", "ms"), ("tur_Latn", "tr"), ("pol_Latn", "pl"), ("nld_Latn", "nl"),
]

SIB_LABELS = {
    "science/technology": "Science, technology, computers, and engineering",
    "travel": "Travel, tourism, flights, hotels, and destinations",
    "politics": "Politics, government, elections, and diplomacy",
    "sports": "Sports, matches, athletes, and championships",
    "health": "Health, medicine, disease, and nutrition",
    "entertainment": "Entertainment, film, music, art, and culture",
    "geography": "Geography, countries, rivers, mountains, and climate",
}


def load_sib_suite(per_lang: int = 5) -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    for cfg, short in LANGS_20:
        ds = load_dataset("Davlan/sib200", cfg, split="test", streaming=True)
        for i, row in enumerate(ds):
            if i >= per_lang:
                break
            items.append((short, row["text"], row["category"]))
    return items


def main() -> int:
    items = load_sib_suite(per_lang=5)
    print(f"Loaded {len(items)} zero-shot multilingual test items across {len(LANGS_20)} languages.", flush=True)

    for sz, q in [("0.8B", "IQ4_XS"), ("2B", "IQ3_XS"), ("4B", "IQ3_XS")]:
        snap = bhh.find_hf_snapshot(f"orca-zhang/SonicJev-{sz}")
        gguf = snap / f"SonicJev-{sz}-{q}.gguf"
        proc = subprocess.Popen(
            [str(bhh.LLAMA_SERVER), "-m", str(gguf), "--embedding", "--pooling", "last", "--embd-normalize", "-1", "-ngl", "99", "--port", "9955", "-c", "2048"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            bhh.wait_server("http://127.0.0.1:9955", 30)
            cl = SonicJevClient(snap / "tool-route.json", server_url="http://127.0.0.1:9955")
            ok_by_lang: dict[str, int] = {short: 0 for _, short in LANGS_20}
            tot_ok = 0
            for short, text, cat in items:
                res = cl.eval_question(text, {"type": "choice", "instructions": "Classify the multilingual text into the best topic.", "criteria": SIB_LABELS})
                if res["choice"] == cat:
                    tot_ok += 1
                    ok_by_lang[short] += 1
            print(f"SIB200_20LANG_{sz}: {tot_ok}/{len(items)} ({100*tot_ok/len(items):.1f}%) | per_lang={ok_by_lang}", flush=True)
        finally:
            proc.terminate()
            proc.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
