#!/usr/bin/env python3
"""
Local RTX 4060 Head-to-Head Benchmark: SonicJev (0.8B / 2B / 4B) vs NanoJev (Qwen3-0.6B)
Measures:
  - Footprint (Disk MiB)
  - End-to-end single-pass latency (ms / req, warmed up) on RTX 4060
  - Tool-Route accuracy (eval/eval.json, 11 zh/en cases)
  - General Decision accuracy (20 held-out ag_news/sst2-style cases)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python"))
from sonicjev import SonicJevClient

LLAMA_SERVER = Path(os.environ.get("LLAMA_SERVER", "llama-server"))
EVAL_JSON = ROOT / "eval" / "eval.json"

GENERAL_CASES = [
    ("Stocks rally as tech earnings beat Wall Street expectations.", ["World", "Sports", "Business", "Sci/Tech"], "Business"),
    ("The striker scored a hat-trick in the final ten minutes of the championship match.", ["World", "Sports", "Business", "Sci/Tech"], "Sports"),
    ("Astronomers discovered an Earth-sized exoplanet orbiting a nearby red dwarf star.", ["World", "Sports", "Business", "Sci/Tech"], "Sci/Tech"),
    ("Diplomats met in Geneva to negotiate a new ceasefire agreement.", ["World", "Sports", "Business", "Sci/Tech"], "World"),
    ("Central bank holds interest rates steady amid cooling inflation data.", ["World", "Sports", "Business", "Sci/Tech"], "Business"),
    ("Olympic swimmer breaks the 200-meter butterfly world record.", ["World", "Sports", "Business", "Sci/Tech"], "Sports"),
    ("New open-source compiler cuts neural network inference latency in half.", ["World", "Sports", "Business", "Sci/Tech"], "Sci/Tech"),
    ("Parliament passed an emergency budget bill after overnight debate.", ["World", "Sports", "Business", "Sci/Tech"], "World"),
    ("Quarterly revenue surged 42% driven by cloud infrastructure demand.", ["World", "Sports", "Business", "Sci/Tech"], "Business"),
    ("Tennis seed advances to Wimbledon semifinals after straight-sets win.", ["World", "Sports", "Business", "Sci/Tech"], "Sports"),
    ("An utterly captivating film with brilliant performances from start to finish.", ["negative", "positive"], "positive"),
    ("A tedious, poorly paced mess that wastes a talented cast.", ["negative", "positive"], "negative"),
    ("Heartwarming, witty, and surprisingly moving.", ["negative", "positive"], "positive"),
    ("Predictable plot and wooden dialogue make it hard to sit through.", ["negative", "positive"], "negative"),
    ("One of the finest documentaries of the decade.", ["negative", "positive"], "positive"),
    ("Overlong and emotionally hollow despite flashy visual effects.", ["negative", "positive"], "negative"),
    ("Sharp humor and genuine charm carry every scene.", ["negative", "positive"], "positive"),
    ("Boring, disjointed, and completely forgettable.", ["negative", "positive"], "negative"),
    ("A triumphant return to form for the director.", ["negative", "positive"], "positive"),
    ("Painfully unfunny jokes fall flat throughout the runtime.", ["negative", "positive"], "negative"),
]


DEFAULT_TOOL_LABELS = {
    "workflow:compare-quotes": "Compare quotes or prices by item/part number",
    "workflow:table-analysis": "Analyze, group, or summarize CSV/table data",
    "workflow:local-search": "Search existing local library/archive documents",
    "workflow:multi-source-research": "Cross-check web sources and attachments",
    "workflow:research": "Deeply read, extract, or analyze an attached document",
    "workflow:draft": "Draft, rewrite, or polish a document, email, or reply",
    "needs_attachments": "Required file or attachment is missing",
    "clarify": "Request is ambiguous and needs user clarification",
    "generic": "General conversation or standalone knowledge question",
}


def case_to_state_and_labels(c: dict) -> tuple[dict, dict[str, str]]:
    conv = [] if not c.get("previous") else [{"role": "user", "content": c["previous"]}]
    if c.get("attachments"):
        conv.append({"role": "attachments", "items": c["attachments"]})
    state = {"prompt": c["prompt"], "app": "mocon", "today": "2026-12-15", "tools": "default", "conversation": conv}
    labels = dict(c["labels"]) if c.get("labels") else dict(DEFAULT_TOOL_LABELS)
    return state, labels
def find_hf_snapshot(org_repo: str) -> Path:
    cache = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{org_repo.replace('/', '--')}" / "snapshots"
    snaps = sorted(cache.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    return snaps[0]


def wait_server(url: str, timeout: float = 30.0) -> None:
    import urllib.request
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"Server at {url} did not become ready")


def eval_sonicjev(name: str, gguf: Path, readout: Path, eval_cases: list[dict]) -> dict:
    port = 9941
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [str(LLAMA_SERVER), "-m", str(gguf), "--embedding", "--pooling", "last", "--embd-normalize", "-1", "-ngl", "99", "--port", str(port), "-c", "2048"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_server(url, 40.0)
        client = SonicJevClient(readout, server_url=url)
        # Warmup
        client.eval_question("warmup", {"type": "noul", "instructions": "Is this a test?"})

        t_tool = []
        tool_ok = 0
        for c in eval_cases:
            state, labels = case_to_state_and_labels(c)
            t0 = time.perf_counter()
            res = client.eval_question(state, {"type": "choice", "instructions": "Select the best route.", "criteria": labels})
            t_tool.append((time.perf_counter() - t0) * 1000.0)
            if res["choice"] == c["expected"]:
                tool_ok += 1

        t_gen = []
        gen_ok = 0
        for text, labels, expected in GENERAL_CASES:
            t0 = time.perf_counter()
            res = client.eval_question(text, {"type": "choice", "instructions": "Classify the text into the best category.", "criteria": labels})
            t_gen.append((time.perf_counter() - t0) * 1000.0)
            if res["choice"] == expected:
                gen_ok += 1

        all_ms = sorted(t_tool + t_gen)
        p50 = all_ms[len(all_ms) // 2]
        return {
            "model": name,
            "size_mib": round(gguf.stat().st_size / (1024 * 1024), 1),
            "tool_route": f"{tool_ok}/{len(eval_cases)} ({100*tool_ok/len(eval_cases):.1f}%)",
            "general": f"{gen_ok}/{len(GENERAL_CASES)} ({100*gen_ok/len(GENERAL_CASES):.1f}%)",
            "p50_ms": round(p50, 2),
        }
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def eval_nanojev(snap: Path, eval_cases: list[dict]) -> dict:
    sys.path.insert(0, str(snap / "source" / "scripts"))
    from predict_toy_decisions import DecisionPredictor

    ckpt_mib = round((snap / "best.safetensors").stat().st_size / (1024 * 1024), 1)
    engine = DecisionPredictor(str(snap), precision="bf16", disable_native_triton=False)

    # Warmup
    engine.predict({"states": [{"id": "w", "state": "warmup", "questions": {"q": {"type": "boolean", "instructions": "test?"}}}]})

    t_all = []
    tool_ok = 0
    for i, c in enumerate(eval_cases):
        state, crit = case_to_state_and_labels(c)
        payload = {"states": [{"id": f"t{i}", "state": state, "questions": {"q": {"type": "choice", "instructions": "Select the best route.", "criteria": crit}}}]}
        t0 = time.perf_counter()
        out = engine.predict(payload)
        t_all.append((time.perf_counter() - t0) * 1000.0)
        pred = out["states"][0]["answers"]["q"]["choice"]
        if pred == c["expected"]:
            tool_ok += 1

    gen_ok = 0
    for i, (text, labels, expected) in enumerate(GENERAL_CASES):
        crit = {k: k for k in labels}
        payload = {"states": [{"id": f"g{i}", "state": text, "questions": {"q": {"type": "choice", "instructions": "Classify the text into the best category.", "criteria": crit}}}]}
        t0 = time.perf_counter()
        out = engine.predict(payload)
        t_all.append((time.perf_counter() - t0) * 1000.0)
        pred = out["states"][0]["answers"]["q"]["choice"]
        if pred == expected:
            gen_ok += 1

    t_all.sort()
    return {
        "model": "NanoJev (Qwen3-0.6B BF16)",
        "size_mib": ckpt_mib,
        "tool_route": f"{tool_ok}/{len(eval_cases)} ({100*tool_ok/len(eval_cases):.1f}%)",
        "general": f"{gen_ok}/{len(GENERAL_CASES)} ({100*gen_ok/len(GENERAL_CASES):.1f}%)",
        "p50_ms": round(t_all[len(t_all) // 2], 2),
    }


def main() -> int:
    eval_raw = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    eval_cases = eval_raw["cases"] if isinstance(eval_raw, dict) and "cases" in eval_raw else eval_raw

    results = []
    for sz, q in [("0.8B", "IQ4_XS"), ("2B", "IQ3_XS"), ("4B", "IQ3_XS")]:
        snap = find_hf_snapshot(f"orca-zhang/SonicJev-{sz}")
        r = eval_sonicjev(f"SonicJev-{sz} ({q})", snap / f"SonicJev-{sz}-{q}.gguf", snap / "tool-route.json", eval_cases)
        print("RESULT:", r, flush=True)
        results.append(r)

    try:
        rn = eval_nanojev(find_hf_snapshot("C-Tianyu/NanoJev"), eval_cases)
        print("RESULT:", rn, flush=True)
        results.append(rn)
    except Exception as e:
        print(f"[Skip NanoJev GPU: {e}]", flush=True)

    print("\n| Model | Disk Size (MiB) | RTX 4060 p50 (ms/req) | Tool-Route (11) | General (20) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for r in results:
        print(f"| `{r['model']}` | {r['size_mib']} | {r['p50_ms']} ms | {r['tool_route']} | {r['general']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
