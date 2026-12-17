#!/usr/bin/env python3
"""
Run the major decision benchmarks on SonicJev (0.8B / 2B / 4B / 9B / 27B) via llama-server:
  Core 6:
    1. BBH (lukaemon/bbh: boolean_expressions + navigate + causal_judgement)
    2. Financial PhraseBank (nickmuchi/financial-classification)
    3. JudgeBench (ScalerLab/JudgeBench)
    4. RAGTruth (wandb/RAGTruth-processed)
    5. WinoGrande (allenai/winogrande)
    6. JevBench Hard Tier (datasets/public/hard.jsonl)
  JevBench / jev-benchmarks additions:
    7. Banking77 (mteb/banking77)
    8. MASSIVE 1.1 en/zh-CN (mteb/amazon_massive_intent)
    9. AG News (fancyzhx/ag_news)
   10. DAIR Emotion (dair-ai/emotion)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download, list_repo_files

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk" / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from sonicjev import SonicJevClient
except ImportError:
    _sj_p = Path(hf_hub_download("orca-zhang/SonicJev-0.8B", "scripts/sonicjev.py"))
    sys.path.insert(0, str(_sj_p.parent))
    from sonicjev import SonicJevClient

try:
    import bench_head_to_head as bhh
    LLAMA_SERVER = bhh.LLAMA_SERVER
    wait_server = bhh.wait_server
except ImportError:
    LLAMA_SERVER = Path("/content/llama.cpp/build/bin/llama-server")
    def wait_server(url: str, timeout: int = 60) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                urllib.request.urlopen(f"{url}/health", timeout=2)
                return
            except Exception:
                time.sleep(0.5)
        raise RuntimeError(f"llama-server did not start within {timeout}s")

JEVBENCH_HARD = Path(tempfile.gettempdir()) / "jevbench_hard.jsonl"
if not JEVBENCH_HARD.is_file():
    urllib.request.urlretrieve("https://raw.githubusercontent.com/fstandhartinger/jevbench/main/datasets/public/hard.jsonl", JEVBENCH_HARD)

ORIGINAL_JEV = {
    "BBH": "94.3%",
    "Financial PhraseBank": "77.0%",
    "JudgeBench": "78.6%",
    "RAGTruth": "77.3%",
    "WinoGrande": "90.7%",
    "JevBench (hard tier)": "74.1%",
    "Banking77": "80.3%",
    "MASSIVE 1.1": "81.7%",
    "AG News": "91.0%",
    "DAIR Emotion": "48.0%",
}

CORE_6_SUITES = ("BBH", "Financial PhraseBank", "JudgeBench", "RAGTruth", "WinoGrande", "JevBench (hard tier)")
JEV_EXTRA_SUITES = ("Banking77", "MASSIVE 1.1", "AG News", "DAIR Emotion")


def load_6_suites(n_per_suite: int = 50) -> dict[str, list[dict]]:
    suites: dict[str, list[dict]] = {}

    # 1. BBH
    bbh_items = []
    for sub in ("boolean_expressions", "navigate", "causal_judgement"):
        ds = load_dataset("lukaemon/bbh", sub, split="test", streaming=True)
        for i, row in enumerate(ds):
            if i >= max(1, n_per_suite // 3):
                break
            tgt = row["target"].strip().lower()
            yes_no = tgt in ("true", "yes")
            bbh_items.append({
                "state": row["input"],
                "q": {"type": "noul", "instructions": f"Evaluate this reasoning problem ({sub}). Answer yes/True or no/False."},
                "expected": yes_no,
            })
    suites["BBH"] = bbh_items

    # 2. Financial PhraseBank
    fpb_map = {0: "negative", 1: "neutral", 2: "positive"}
    fpb_crit = {
        "negative": "Negative financial sentiment, loss, decline, or risk",
        "neutral": "Neutral factual financial statement",
        "positive": "Positive financial sentiment, growth, profit, or gain",
    }
    fpb_items = []
    for i, row in enumerate(load_dataset("nickmuchi/financial-classification", split="test", streaming=True)):
        if i >= n_per_suite:
            break
        fpb_items.append({
            "state": row["text"],
            "q": {"type": "choice", "instructions": "Classify the financial news sentiment.", "criteria": fpb_crit},
            "expected": fpb_map[int(row["labels"])],
        })
    suites["Financial PhraseBank"] = bpb = fpb_items

    # 3. JudgeBench
    jb_items = []
    for i, row in enumerate(load_dataset("ScalerLab/JudgeBench", split="gpt", streaming=True)):
        if i >= n_per_suite:
            break
        lbl = row["label"].strip()
        exp = "A" if lbl.startswith("A") else "B"
        st = f"Question: {row['question']}\n\nResponse A:\n{row['response_A'][:1200]}\n\nResponse B:\n{row['response_B'][:1200]}"
        jb_items.append({
            "state": st,
            "q": {"type": "choice", "instructions": "Which response is more accurate and helpful?", "criteria": {"A": "Response A is better", "B": "Response B is better"}},
            "expected": exp,
        })
    suites["JudgeBench"] = jb_items

    # 4. RAGTruth
    rt_items = []
    for i, row in enumerate(load_dataset("wandb/RAGTruth-processed", split="test", streaming=True)):
        if i >= n_per_suite:
            break
        hl = row.get("hallucination_labels_processed") or {}
        has_halluc = any(bool(v) for v in hl.values()) if isinstance(hl, dict) else bool(hl)
        st = f"Context:\n{str(row['context'])[:1200]}\n\nQuery: {row['query']}\n\nOutput:\n{str(row['output'])[:800]}"
        rt_items.append({
            "state": st,
            "q": {"type": "noul", "instructions": "Does the output contain hallucination or unsupported claims relative to the context?"},
            "expected": bool(has_halluc),
        })
    suites["RAGTruth"] = rt_items

    # 5. WinoGrande
    wg_items = []
    for i, row in enumerate(load_dataset("allenai/winogrande", "winogrande_xl", split="validation", streaming=True)):
        if i >= n_per_suite:
            break
        exp = "1" if str(row["answer"]).strip() == "1" else "2"
        wg_items.append({
            "state": row["sentence"],
            "q": {"type": "choice", "instructions": "Fill in the blank '_' with the better option.", "criteria": {"1": row["option1"], "2": row["option2"]}},
            "expected": exp,
        })
    suites["WinoGrande"] = wg_items

    # 6. JevBench Hard Tier
    jb_hard = []
    if JEVBENCH_HARD.is_file():
        for line in JEVBENCH_HARD.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            qspec = item.get("question")
            gold = item.get("expected")
            if not qspec or gold is None:
                continue
            qtype = qspec["type"]
            if qtype == "noul":
                q_payload = {"type": "noul", "instructions": qspec["instructions"]}
                exp_val = bool(gold) if isinstance(gold, bool) else str(gold).lower() in ("true", "yes", "1")
            elif qtype == "choice":
                crit = qspec["criteria"]
                if isinstance(crit, list):
                    crit = {str(x): str(x) for x in crit}
                if len(crit) > 255 or len(crit) < 2:
                    continue
                q_payload = {"type": "choice", "instructions": qspec["instructions"], "criteria": crit}
                exp_val = str(gold)
            elif qtype == "score":
                crit = qspec["criteria"]
                if not (2 <= len(crit) <= 10):
                    continue
                q_payload = {"type": "score", "instructions": qspec["instructions"], "criteria": [str(x) for x in crit]}
                exp_val = str(gold)
            else:
                continue
            jb_hard.append({"state": str(item["state"])[:14000], "q": q_payload, "expected": exp_val})
            if len(jb_hard) >= n_per_suite:
                break
    suites["JevBench (hard tier)"] = jb_hard
    return suites


def _load_label_text_suite(
    dataset_id: str,
    configs: tuple[str | None, ...],
    split: str,
    instructions: str,
    n_per_suite: int,
) -> list[dict]:
    per_cfg = max(1, n_per_suite // len(configs))
    samples: list[tuple[str, str]] = []
    all_labels: set[str] = set()
    for cfg in configs:
        ds = load_dataset(dataset_id, cfg, split=split, streaming=True) if cfg else load_dataset(dataset_id, split=split, streaming=True)
        taken = 0
        for row in ds:
            lbl = str(row["label_text"]).strip()
            all_labels.add(lbl)
            if taken < per_cfg:
                samples.append((str(row["text"]), lbl))
                taken += 1
    crit = {lbl: lbl.replace("_", " ") for lbl in sorted(all_labels)}
    return [
        {"state": text, "q": {"type": "choice", "instructions": instructions, "criteria": crit}, "expected": lbl}
        for text, lbl in samples
    ]


def _load_int_label_suite(
    dataset_id: str,
    split: str,
    instructions: str,
    label_map: dict[int, str],
    crit: dict[str, str],
    n_per_suite: int,
) -> list[dict]:
    items = []
    for i, row in enumerate(load_dataset(dataset_id, split=split, streaming=True)):
        if i >= n_per_suite:
            break
        items.append({
            "state": str(row["text"]),
            "q": {"type": "choice", "instructions": instructions, "criteria": crit},
            "expected": label_map[int(row["label"])],
        })
    return items


def load_all_suites(n_per_suite: int = 50, suite_group: str = "all") -> dict[str, list[dict]]:
    suites: dict[str, list[dict]] = {}
    if suite_group in ("all", "core6"):
        suites.update(load_6_suites(n_per_suite=n_per_suite))
    if suite_group in ("all", "jev"):
        suites["Banking77"] = _load_label_text_suite(
            "mteb/banking77",
            (None,),
            "test",
            "Classify the customer banking query into the exact intent.",
            n_per_suite,
        )
        suites["MASSIVE 1.1"] = _load_label_text_suite(
            "mteb/amazon_massive_intent",
            ("en", "zh-CN"),
            "test",
            "Classify the virtual-assistant utterance into the exact user intent.",
            n_per_suite,
        )
        suites["AG News"] = _load_int_label_suite(
            "fancyzhx/ag_news",
            "test",
            "Classify the news article into the best topic category.",
            {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"},
            {
                "World": "World news, politics, diplomacy, or international affairs",
                "Sports": "Sports news, matches, athletes, or tournaments",
                "Business": "Business, finance, markets, economy, or companies",
                "Sci/Tech": "Science, technology, software, gadgets, or research",
            },
            n_per_suite,
        )
        suites["DAIR Emotion"] = _load_int_label_suite(
            "dair-ai/emotion",
            "test",
            "Classify the primary emotion expressed in the text.",
            {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"},
            {
                "sadness": "Sadness, grief, disappointment, or sorrow",
                "joy": "Joy, happiness, excitement, or satisfaction",
                "love": "Love, affection, tenderness, or caring",
                "anger": "Anger, frustration, outrage, or irritation",
                "fear": "Fear, anxiety, worry, or nervousness",
                "surprise": "Surprise, shock, amazement, or astonishment",
            },
            n_per_suite,
        )
    return suites


PRIMARY_QUANT = {"0.8B": "IQ3_XS", "2B": "IQ4_XS", "4B": "IQ4_XS", "9B": "IQ3_XS", "27B": "IQ2_XS"}


def eval_repo(repo_id: str, suites: dict[str, list[dict]], port: int = 9960, gguf_path: Path | None = None, ro_path: Path | None = None) -> dict[str, str]:
    if gguf_path is not None and ro_path is not None:
        gguf, ro = gguf_path, ro_path
        print(f"  Using local GGUF: {gguf}", flush=True)
    else:
        files = list_repo_files(repo_id)
        ggufs = [f for f in files if f.endswith(".gguf") and "mmproj" not in f.lower()]
        sz = repo_id.split("-")[-1]
        pref = PRIMARY_QUANT.get(sz, "")
        gguf_name = next((f for f in ggufs if pref and pref in f), ggufs[-1])
        print(f"  Using GGUF: {gguf_name}", flush=True)
        gguf = Path(hf_hub_download(repo_id, gguf_name))
        ro = Path(hf_hub_download(repo_id, "tool-route.json"))
    proc = subprocess.Popen(
        [str(LLAMA_SERVER), "-m", str(gguf), "--embedding", "--pooling", "last", "--embd-normalize", "-1", "-ngl", "99", "--port", str(port), "-c", "8192"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    scores: dict[str, str] = {}
    try:
        wait_server(f"http://127.0.0.1:{port}", 60)
        cl = SonicJevClient(ro, server_url=f"http://127.0.0.1:{port}")
        for sname, items in suites.items():
            ok = 0
            for it in items:
                res = cl.eval_question(it["state"], it["q"])
                pred = res["answer"] if it["q"]["type"] == "noul" else res["choice"]
                if pred == it["expected"]:
                    ok += 1
            scores[sname] = f"{100 * ok / max(1, len(items)):.1f}% ({ok}/{len(items)})"
    finally:
        proc.terminate()
        proc.wait()
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["0.8B", "2B", "4B"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--suite-group", choices=["all", "core6", "jev"], default="all")
    ap.add_argument("--gguf", nargs="+", type=Path, default=None)
    ap.add_argument("--ro", type=Path, default=None)
    args = ap.parse_args()

    suites = load_all_suites(n_per_suite=args.n, suite_group=args.suite_group)
    print(f"Loaded {len(suites)} suites:", {k: len(v) for k, v in suites.items()}, flush=True)

    all_res = {"Original Jev (Published)": ORIGINAL_JEV}
    if args.gguf and args.ro:
        for gp in args.gguf:
            print(f"Evaluating {gp.name} ...", flush=True)
            all_res[gp.name] = eval_repo(gp.name, suites, gguf_path=gp, ro_path=args.ro)
            print(f"DONE {gp.name}:", all_res[gp.name], flush=True)
    else:
        for sz in args.sizes:
            repo = f"orca-zhang/SonicJev-{sz}"
            print(f"Evaluating {repo} ...", flush=True)
            all_res[f"SonicJev-{sz}"] = eval_repo(repo, suites)
            print(f"DONE {repo}:", all_res[f"SonicJev-{sz}"], flush=True)

    cols = list(suites.keys())
    print("\n| Model | " + " | ".join(cols) + " |")
    print("| :--- | " + " | ".join([":---:"] * len(cols)) + " |")
    for m, sc in all_res.items():
        print(f"| `{m}` | " + " | ".join(sc.get(c, "—") for c in cols) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
