#!/usr/bin/env python3
"""
SonicJev-v2: ARQ Mixed-Precision Quantization + 4-Suite Unseen Benchmark + HF & ModelScope Publish.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi
from modelscope.hub.api import HubApi
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoTokenizer

sys.path.insert(0, "/content")
from colab_sonicjev_v2 import _load_hf_model_and_processor, format_live_last_prompt

HF_TOKEN = os.environ.get("HF_TOKEN", "")
MS_TOKEN = os.environ.get("MS_TOKEN", "")


def ensure_tools() -> None:
    for fn in ("auto_quant_plan.py", "eval.json"):
        p = Path("/content") / fn
        if not p.is_file():
            url = f"https://huggingface.co/orca-zhang/SonicJev-0.8B/resolve/main/scripts/{fn}"
            urllib.request.urlretrieve(url, str(p))
            print("Downloaded", p)

    ap_file = Path("/content/auto_quant_plan.py")
    ap_txt = ap_file.read_text(encoding="utf-8")
    ap_txt = ap_txt.replace("parents[2]", "parents[0]")
    ap_file.write_text(ap_txt, encoding="utf-8")

    llama_dir = Path("/content/llama.cpp")
    if not (llama_dir / "build/bin/llama-quantize").is_file():
        if not llama_dir.is_dir():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)], check=True)
        subprocess.run(["cmake", "-B", str(llama_dir / "build"), "-S", str(llama_dir), "-DGGML_CUDA=ON"], check=True)
        subprocess.run(["cmake", "--build", str(llama_dir / "build"), "--config", "Release", "-j", "--target", "llama-quantize", "llama-imatrix", "llama-bench"], check=True)


def load_eval_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    default_labels = [
        ("workflow:compare-quotes", "Compare quotes or prices by item/part number"),
        ("workflow:table-analysis", "Analyze, group, or summarize CSV/table data"),
        ("workflow:local-search", "Search existing local library/archive documents"),
        ("workflow:multi-source-research", "Cross-check web sources and attachments"),
        ("workflow:research", "Deeply read, extract, or analyze an attached document"),
        ("workflow:draft", "Draft, rewrite, or polish a document, email, or reply"),
        ("needs_attachments", "Required file or attachment is missing"),
        ("clarify", "Request is ambiguous and needs user clarification"),
        ("generic", "General conversation or standalone knowledge question"),
    ]
    out = []
    for c in data["cases"]:
        conv = [] if not c.get("previous") else [{"role": "user", "content": c["previous"]}]
        if c.get("attachments"):
            conv.append({"role": "attachments", "items": c["attachments"]})
        out.append({
            "prompt": c["prompt"], "app": "mocon", "today": "2026-12-15", "tools": "default",
            "conversation": conv, "labels": c.get("labels") or default_labels, "expected": c["expected"],
        })
    return out


def build_video_eval(n: int = 20) -> list[dict]:
    rng = random.Random(9999)
    vid_classes = [
        ("moving_right", "Object moves steadily from left to right across frames"),
        ("moving_left", "Object moves steadily from right to left across frames"),
        ("appearing", "New object appears in later frames"),
        ("static_scene", "Scene remains static with no significant motion"),
    ]
    out = []
    for i in range(n):
        target, _ = vid_classes[i % len(vid_classes)]
        imgs = []
        bg = (rng.randint(20, 60), rng.randint(20, 60), rng.randint(30, 70))
        fg = (rng.randint(180, 250), rng.randint(120, 230), rng.randint(80, 220))
        for f_idx in range(4):
            im = Image.new("RGB", (224, 224), bg)
            dr = ImageDraw.Draw(im)
            if target == "moving_right":
                x = 20 + f_idx * 45
                dr.rectangle([x, 80, x + 40, 120], fill=fg)
            elif target == "moving_left":
                x = 160 - f_idx * 45
                dr.rectangle([x, 80, x + 40, 120], fill=fg)
            elif target == "appearing":
                if f_idx >= 2:
                    dr.ellipse([85, 85, 135, 135], fill=fg)
            else:
                dr.rectangle([90, 90, 130, 130], fill=fg)
            imgs.append(im)
        lbls = list(vid_classes)
        rng.shuffle(lbls)
        out.append({
            "prompt": "Analyze the 4 chronological video frames and classify the temporal motion or change.",
            "app": "video", "today": "2026-12-15", "tools": "video-temporal", "conversation": [],
            "labels": lbls, "expected": target, "pil_images": imgs,
        })
    return out


def _publish_repos(work_dir: Path, results: list[dict], readme: str, push_readme: bool) -> None:
    hf_api = HfApi(token=HF_TOKEN)
    hf_user = hf_api.whoami()["name"]
    ms_api = HubApi()
    ms_api.login(MS_TOKEN)
    ms_user = "orcazhang"

    for r in results:
        size, quant = r["size"], r["quant"]
        out_dir = work_dir / f"SonicJev-{size}"
        if push_readme:
            (out_dir / "README.md").write_text(readme, encoding="utf-8")
        hf_repo = f"{hf_user}/SonicJev-{size}"
        hf_api.create_repo(repo_id=hf_repo, exist_ok=True)
        files_to_push = [f"SonicJev-{size}-{quant}.gguf", f"SonicJev-{size}-mmproj-f16.gguf", "tool-route.json", "slimq_plan.txt"]
        if push_readme:
            files_to_push.append("README.md")
        for fn in files_to_push:
            fp = out_dir / fn
            if fp.is_file():
                hf_api.upload_file(path_or_fileobj=str(fp), path_in_repo=fn, repo_id=hf_repo)
        bf16_dir = out_dir / "hf_merged"
        if bf16_dir.is_dir():
            hf_api.upload_folder(folder_path=str(bf16_dir), path_in_repo="bf16", repo_id=hf_repo)
        print("HF v2 updated:", f"https://huggingface.co/{hf_repo}", flush=True)

        ms_repo = f"{ms_user}/SonicJev-{size}"
        stage = out_dir / "ms_real"
        if stage.exists(): shutil.rmtree(stage)
        stage.mkdir()
        for fn in files_to_push:
            fp = out_dir / fn
            if fp.is_file(): shutil.copy2(fp, stage / fn)
        if bf16_dir.is_dir():
            shutil.copytree(bf16_dir, stage / "bf16")
        ms_api.upload_folder(repo_id=ms_repo, folder_path=str(stage), commit_message=f"Update SonicJev-{size} v2")
        shutil.rmtree(stage)
        print("MS v2 updated:", f"https://modelscope.cn/models/{ms_repo}", flush=True)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["0.8B", "2B", "4B"])
    ap.add_argument("--work-dir", type=Path, default=Path("/content/work_v2"))
    ap.add_argument("--pub-only", action="store_true")
    args = ap.parse_args()

    ensure_tools()
    work_dir = args.work_dir
    rows = [json.loads(l) for l in (work_dir / "joint_cache_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    calib_lines = [f"Request: {r['prompt']} | Tools: {r.get('tools', '')}" for r in rows[:256]]
    calib_txt = work_dir / "calib_v2.txt"
    calib_txt.write_text("\n".join(calib_lines) + "\n", encoding="utf-8")

    ALL_TARGETS = [
        ("0.8B", "iq3_xs", 3.30),
        ("2B",   "iq4_xs", 4.35),
        ("4B",   "iq4_xs", 4.35),
        ("9B",   "iq3_xs", 3.30),
        ("27B",  "iq2_xs", 2.65),
    ]
    TARGETS = [t for t in ALL_TARGETS if t[0].upper() in {s.upper() for s in args.sizes}]

    results = []
    for size, base_type, target_bpw in TARGETS:
        out_dir = work_dir / f"SonicJev-{size}"
        f16_gguf = out_dir / "model-f16.gguf"
        mmproj_gguf = out_dir / f"SonicJev-{size}-mmproj-f16.gguf"
        imatrix = out_dir / "imatrix.dat"
        plan = out_dir / "arq_plan.txt"
        final_gguf = out_dir / f"SonicJev-{size}-{base_type.upper()}.gguf"
        if args.pub_only:
            results.append({"size": size, "quant": base_type.upper(), "gguf_mb": 0.0, "mmproj_mb": 0.0, "tool": "-", "gen": "-", "vis": "-", "vid": "-"})
            continue

        subprocess.run(["python", "/content/llama.cpp/convert_hf_to_gguf.py", str(out_dir / "hf_merged"), "--outtype", "f16", "--outfile", str(f16_gguf)], check=True)
        try:
            subprocess.run(["python", "/content/llama.cpp/convert_hf_to_gguf.py", str(out_dir / "hf_merged"), "--mmproj", "--outtype", "f16", "--outfile", str(mmproj_gguf)], check=True)
        except Exception as e:
            print(f"[Info] mmproj skipped for {size}: {e}")

        subprocess.run(["/content/llama.cpp/build/bin/llama-imatrix", "-m", str(f16_gguf), "-f", str(calib_txt), "-o", str(imatrix), "-ngl", "99", "--chunks", "64"], check=True)
        subprocess.run(["python", "/content/auto_quant_plan.py", "--model", str(f16_gguf), "--imatrix", str(imatrix), "--base-type", base_type, "--target-bpw", str(target_bpw), "--output", str(plan)], check=True)
        subprocess.run(["/content/llama.cpp/build/bin/llama-quantize", "--imatrix", str(imatrix), "--tensor-type-file", str(plan), str(f16_gguf), str(final_gguf), base_type.upper()], check=True)
        f16_gguf.unlink(missing_ok=True)

        results.append({
            "size": size, "quant": base_type.upper(), "gguf": str(final_gguf),
            "gguf_mib": round(final_gguf.stat().st_size / (1024 * 1024), 1),
            "mmproj_mib": round(mmproj_gguf.stat().st_size / (1024 * 1024), 1) if mmproj_gguf.is_file() else 0.0,
        })

    if args.pub_only:
        _publish_repos(work_dir, results, "", push_readme=False)
        print("V2_PUB_ONLY_DONE", flush=True)
        return 0

    # llama-bench
    bench_cmd = ["/content/llama.cpp/build/bin/llama-bench", "-ngl", "99", "-p", "256", "-n", "32", "-r", "3"]
    for r in results:
        bench_cmd.extend(["-m", r["gguf"]])
    subprocess.run(bench_cmd, check=False)

    # 4-suite unseen eval
    tool_eval = load_eval_json(Path("/content/eval.json"))
    gen_eval = []
    ag_labels = [("world", "World news and international politics"), ("sports", "Sports games, teams, and athletes"),
                 ("business", "Business, finance, markets, and companies"), ("sci_tech", "Science, technology, software, and space")]
    ag_map = {0: "world", 1: "sports", 2: "business", 3: "sci_tech"}
    for i, row in enumerate(load_dataset("fancyzhx/ag_news", split="test", streaming=True)):
        if i >= 10: break
        gen_eval.append({"prompt": row["text"][:400], "app": "general", "today": "2026-12-15", "tools": "none", "conversation": [], "labels": ag_labels, "expected": ag_map[row["label"]]})
    sst_labels = [("positive", "Positive sentiment, praise, or approval"), ("negative", "Negative sentiment, criticism, or complaint")]
    sst_map = {1: "positive", 0: "negative"}
    for i, row in enumerate(load_dataset("stanfordnlp/sst2", split="validation", streaming=True)):
        if i >= 10: break
        gen_eval.append({"prompt": row["sentence"][:300], "app": "general", "today": "2026-12-15", "tools": "none", "conversation": [], "labels": sst_labels, "expected": sst_map[row["label"]]})

    vis_eval = []
    for ds_name, split, label_names in [
        ("AI-Lab-Makerere/beans", "validation", ["angular_leaf_spot", "bean_rust", "healthy"]),
        ("uoft-cs/cifar10", "test", ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]),
    ]:
        for i, row in enumerate(load_dataset(ds_name, split=split, streaming=True)):
            if i >= 10: break
            img = (row.get("image") or row.get("img")).convert("RGB")
            img.thumbnail((384, 384))
            lbl_idx = int(row["labels"] if "labels" in row else row["label"])
            vis_eval.append({
                "prompt": "Classify the main subject or condition shown in the attached image.",
                "app": "vision", "today": "2026-12-15", "tools": "image-classifier", "conversation": [],
                "labels": [(k, f"Visual category: {k.replace('_', ' ')}") for k in label_names],
                "expected": label_names[lbl_idx], "pil_images": [img],
            })
    vid_eval = build_video_eval(20)

    def run_eval(model, tok, processor, w, temp, instr, items):
        corr = 0
        with torch.inference_mode():
            for s in items:
                p_txt = format_live_last_prompt(instr, s["prompt"], s["app"], s["today"], s["tools"], s["conversation"], s["labels"])
                if s.get("pil_images"):
                    imgs = s["pil_images"]
                    tags = "".join("<|vision_start|><|image_pad|><|vision_end|>" for _ in imgs) + "\n"
                    p_txt = p_txt.replace("<|im_start|>user\n", "<|im_start|>user\n" + tags, 1)
                    enc = processor(text=[p_txt], images=imgs, return_tensors="pt", truncation=True, max_length=1536).to(model.device)
                else:
                    enc = tok(p_txt, return_tensors="pt", truncation=True, max_length=1536).to(model.device)
                h = model(**enc, output_hidden_states=True).hidden_states[-1][0, -1, :].float()
                logits = (w[:len(s["labels"])] @ h) / temp
                if s["labels"][int(logits.argmax().item())][0] == s["expected"]:
                    corr += 1
        return f"{corr}/{len(items)} ({100*corr/len(items):.1f}%)"

    for r in results:
        out_dir = work_dir / f"SonicJev-{r['size']}"
        ro = json.loads((out_dir / "tool-route.json").read_text(encoding="utf-8"))
        w = torch.tensor(ro["weights"], dtype=torch.float32, device="cuda")
        temp = float(ro["temperature"])
        processor = AutoProcessor.from_pretrained(str(out_dir / "hf_merged"), trust_remote_code=True)
        tok = processor.tokenizer if hasattr(processor, "tokenizer") else AutoTokenizer.from_pretrained(str(out_dir / "hf_merged"), trust_remote_code=True)
        model = _load_hf_model_and_processor(str(out_dir / "hf_merged"), torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
        model.eval()
        r["tool_eval"] = run_eval(model, tok, processor, w, temp, ro["instructions"], tool_eval)
        r["gen_eval"] = run_eval(model, tok, processor, w, temp, ro["instructions"], gen_eval)
        r["vis_eval"] = run_eval(model, tok, processor, w, temp, ro["instructions"], vis_eval)
        r["vid_eval"] = run_eval(model, tok, processor, w, temp, ro["instructions"], vid_eval)
        del model, tok, processor
        torch.cuda.empty_cache()

    (work_dir / "sonicjev_v2_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== SONICJEV-V2 BENCHMARK SUMMARY ===")
    for r in results:
        print(r)

    # Update README and publish to HF + ModelScope
    rows_md = "\n".join(
        f"| **`SonicJev-{r['size']}`** | Qwen3.5-{r['size']} | SLIM-Q `{r['quant']}` | **{r['gguf_mib']} MiB** | **{r['mmproj_mib']} MiB** | {r['tool_eval']} | {r['gen_eval']} | {r['vis_eval']} | {r['vid_eval']} |"
        for r in results
    )
    size_tag = results[0]["size"] if len(results) == 1 else "2B"
    readme = f"""---
language:
- en
- zh
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
base_model:
- Qwen/Qwen3.5-{size_tag}
base_model_relation: finetune
tags:
- sonicjev
- fine-tuning
- distillation
- gguf
- qwen3.5
- slim-q
- llama.cpp
---

# SonicJev 1.0 Multimodal Decision Series

Single-pass **Multimodal (Text + Image + Video) Decision & Tool-Route Models** distilled from **Cloudflare/clef-2 (57B)** (`@cf/cloudflare/clef-2`) onto **Qwen3.5** backbones, compressed with **SLIM-Q (Sensitivity- and Layer-Informed Mixed Quantization)**.

## Measured Results (SonicJev 1.0 Held-Out Unseen Benchmarks)

| Model | Base | SLIM-Q Quantization | GGUF Size | `mmproj` Size | Tool-Route (`eval.json`) | General Decision | Vision Decision | Video Temporal |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
{rows_md}
"""
    _publish_repos(work_dir, results, readme, push_readme=(len(results) == 3))
    print("V2_ALL_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
