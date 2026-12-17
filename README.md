<div align="center">
  <img src="assets/logo.png" alt="SonicJev Logo" width="420" />
  <h1>SonicJev</h1>
  <p><strong>English</strong> · <a href="README_zh.md">中文</a></p>
</div>

**Ultra-fast, single-pass multimodal (Text + Image + Video) decision & tool-routing models distilled from `Cloudflare/clef-2` (57B) onto `Qwen3.5` (0.8B / 2B / 4B / 9B / 27B), compressed with SLIM-Q (Sensitivity- and Layer-Informed Mixed Quantization).**

[![Hugging Face](https://img.shields.io/badge/HuggingFace-SonicJev-yellow)](https://huggingface.co/orca-zhang/SonicJev-2B)
[![ModelScope](https://img.shields.io/badge/ModelScope-SonicJev-blue)](https://modelscope.cn/models/orcazhang/SonicJev-2B)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## Why SonicJev?

Traditional LLMs waste hundreds of milliseconds generating JSON or prose tokens just to pick a tool, classify an image, or run a guardrail. **SonicJev** replaces slow token-by-token decoding with a **single-pass 24-way linear readout head (`tool-route.json`)**:

- **Zero Output-Token Latency**: Evaluates text, structured state, images, and multi-frame video in **one forward pass** and outputs calibrated probabilities.
- **57B → 0.8B / 2B / 4B / 9B / 27B Distillation**: Supervised by `Cloudflare/clef-2` (`@cf/cloudflare/clef-2`) soft probability distributions across tool routing, general classification/guardrails, vision classification, and 4-frame video temporal reasoning.
- **SLIM-Q (Sensitivity- and Layer-Informed Mixed Quantization)**: Uses `imatrix` activation energy + architectural sensitivity priors (`scripts/auto_quant_plan.py`) to compress weights into `IQ4_XS` / `IQ3_XS` / `IQ2_XS` GGUFs without breaking readout calibration.
- **Standard Upstream `qwen35` GGUF**: Runs natively on upstream `llama.cpp` and `llama-server` with zero custom runtime patches.

---

## Measured Benchmarks (Latest Published Checkpoints — Held-Out Multimodal & 10-Suite Decision Benchmarks)

### 1. Core Multimodal & Tool-Routing Benchmarks

| Model | Base | SLIM-Q Quant | GGUF Size | `mmproj` | Throughput (`llama-bench`) | Tool-Route (`eval.json`) | General (`ag_news`+`sst2`) | Vision (`beans`+`cifar10`) | Video Temporal (4-frame) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`SonicJev-0.8B`** | Qwen3.5-0.8B | `IQ3_XS` | **427.5 MiB** | 195.5 MiB | L4 `pp256/tg32`: **18,107.5 / 297.9** tok/s | 7/11 (63.6%) | 16/20 (80.0%) | **20/20 (100.0%)** | **20/20 (100.0%)** |
| **`SonicJev-2B`** | Qwen3.5-2B | `IQ4_XS` | **1,173.4 MiB** | 637.3 MiB | L4 `pp256/tg32`: **10,579.4 / 168.7** tok/s | 9/11 (81.8%) | 18/20 (90.0%) | **19/20 (95.0%)** | **20/20 (100.0%)** |
| **`SonicJev-4B`** | Qwen3.5-4B | `IQ4_XS` | **2,483.2 MiB** | 641.3 MiB | L4 `pp256/tg32`: **4,930.1 / 83.3** tok/s | **10/11 (90.9%)** | **19/20 (95.0%)** | **19/20 (95.0%)** | **20/20 (100.0%)** |
| **`SonicJev-9B`** | Qwen3.5-9B | `IQ3_XS` | **4,097.8 MiB** | 875.6 MiB | A100 `pp512`: **4,020.6** tok/s | **11/11 (100.0%)** | **20/20 (100.0%)** | **20/20 (100.0%)** | **20/20 (100.0%)** |
| **`SonicJev-27B`** | Qwen3.5-27B | `IQ2_XS` | **10,123.1 MiB** | 884.6 MiB | A100 CUDA | **11/11 (100.0%)** | **19/20 (95.0%)** | **20/20 (100.0%)** | **20/20 (100.0%)** |

*(Zero-shot 20-language `sib200` accuracy on `0.8B / 2B / 4B`: **93.0% / 100.0% / 100.0%**.)*

### 2. 10-Suite Decision Benchmarks (`scripts/eval_10_benchmarks.py`, `n=50` per suite)

| Model | BBH | Financial PhraseBank | JudgeBench | RAGTruth | WinoGrande | JevBench (hard) | Banking77 | MASSIVE 1.1 | AG News | DAIR Emotion |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Original Jev (Published)` | 94.3% | 77.0% | 78.6% | 77.3% | 90.7% | 74.1% | 80.3% | 81.7% | 91.0% | 48.0% |
| **`SonicJev-0.8B`** (`IQ3_XS`) | 45.8% | 32.0% | 44.0% | 38.0% | 50.0% | 26.0% | 32.0% | 56.0% | 90.0% | **82.0%** |
| **`SonicJev-2B`** (`IQ4_XS`) | 60.4% | 48.0% | 70.0% | 44.0% | 52.0% | 22.0% | 42.0% | 54.0% | **98.0%** | 46.0% |
| **`SonicJev-4B`** (`IQ4_XS`) | 54.2% | 62.0% | 74.0% | 38.0% | 62.0% | 24.0% | 22.0% | 72.0% | **94.0%** | **60.0%** |
| **`SonicJev-9B`** (`IQ3_XS`) | 64.6% | 62.0% | **80.0%** | 40.0% | 66.0% | 24.0% | 22.0% | **84.0%** | **98.0%** | **62.0%** |
| **`SonicJev-27B`** (`IQ2_XS`) | 72.9% | 74.0% | 72.0% | 68.0% | 82.0% | 34.0% | 34.0% | **88.0%** | **98.0%** | **68.0%** |

### 3. Head-to-Head Latency Comparison (Same Machine: 8-Thread CPU & RTX 4060 GPU)

| Model | Disk Size | 8-Thread CPU `p50` | RTX 4060 CUDA `p50` | Latency vs. SonicJev-0.8B (CPU / GPU) | Tool-Route (`eval.json`) | General (20) | Compatibility & Modalities |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SonicJev-0.8B`** (`IQ4_XS`) | **495.0 MiB** | **169.9 ms/req** | **17.19 ms/req** | **1.00× / 1.00×** | 8/11 (72.7%) | 18/20 (90.0%) | Upstream `qwen35` GGUF; Text + Image + Video *(A100 `llama-bench`: `pp256=12,635.3`, `tg32=475.0` tok/s)* |
| **`SonicJev-2B`** (`IQ3_XS`) | **1020.6 MiB** | **245.1 ms/req** | **33.11 ms/req** | 1.44× / 1.93× slower | **10/11 (90.9%)** *(GGUF)* | 16/20 (80.0%) | Upstream `qwen35` GGUF; Text + Image + Video |
| **`SonicJev-4B`** (`IQ3_XS`) | **2063.4 MiB** | 562.4 ms/req | **62.42 ms/req** | 3.31× / 3.63× slower | **10/11 (90.9%)** *(GGUF)* | **19/20 (95.0%)** | Upstream `qwen35` GGUF; Text + Image + Video |
| `Valen-Decision-1.5-0.8B` (`Q5_K_M`) | 568.3 MiB | 378.0 ms/req | 35.35 ms/req | **2.22× / 2.06×** slower | **10/11 (90.9%)** | **19/20 (95.0%)** | Native `/v1/decisions` head; requires patched `valen` runtime (upstream `llama-bench` fails) |
| `jaredpalmer/Kev-0.8B` (`Qwen3.5-0.8B` + LoRA) | 1740.8 MiB | 1,503.0 ms/req *(PyTorch)* | 240.12 ms/req | **8.85× / 13.97×** slower | 9/11 (81.8%) | **19/20 (95.0%)** | Text-only PyTorch/PEFT (`noul`/`choice`/`score`), no vision/video encoder |
| `NandhaKishorM/Laya` (default encoder) | 807.0 MiB | 857.1 ms/req *(PyTorch)* | 89.82 ms/req | **5.04× / 5.23×** slower | 3/11 (27.3%) | 18/20 (90.0%) | Default encoder is English-only and lacks structured attachment-aware routing (`1/11` even when translated to English); multimodal requires heavier `vegaml=True` |

---

## Model Downloads

| Size | Base | SLIM-Q GGUF | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- | :--- |
| **0.8B** | Qwen3.5-0.8B | `IQ3_XS` (427.5 MiB) | [orca-zhang/SonicJev-0.8B](https://huggingface.co/orca-zhang/SonicJev-0.8B) | [orcazhang/SonicJev-0.8B](https://modelscope.cn/models/orcazhang/SonicJev-0.8B) |
| **2B** | Qwen3.5-2B | `IQ4_XS` (1,173.4 MiB) | [orca-zhang/SonicJev-2B](https://huggingface.co/orca-zhang/SonicJev-2B) | [orcazhang/SonicJev-2B](https://modelscope.cn/models/orcazhang/SonicJev-2B) |
| **4B** | Qwen3.5-4B | `IQ4_XS` (2,483.2 MiB) | [orca-zhang/SonicJev-4B](https://huggingface.co/orca-zhang/SonicJev-4B) | [orcazhang/SonicJev-4B](https://modelscope.cn/models/orcazhang/SonicJev-4B) |
| **9B** | Qwen3.5-9B | `IQ3_XS` (4,097.8 MiB) | [orca-zhang/SonicJev-9B](https://huggingface.co/orca-zhang/SonicJev-9B) | [orcazhang/SonicJev-9B](https://modelscope.cn/models/orcazhang/SonicJev-9B) |
| **27B** | Qwen3.5-27B | `IQ2_XS` (10,123.1 MiB) | [orca-zhang/SonicJev-27B](https://huggingface.co/orca-zhang/SonicJev-27B) | [orcazhang/SonicJev-27B](https://modelscope.cn/models/orcazhang/SonicJev-27B) |

---

## Quick Start (`llama.cpp`)

1. Download the `.gguf`, `tool-route.json`, and (for image/video) `mmproj-f16.gguf` from Hugging Face or ModelScope.
2. Start `llama-server` in embedding mode to extract the last-token hidden state:

```bash
llama-server -m SonicJev-2B-IQ4_XS.gguf --mmproj SonicJev-2B-mmproj-f16.gguf --embedding --pooling last --embd-normalize -1 -ngl 99 --port 9931
```

3. Score candidate options `[0..K-1]` using `tool-route.json`:
   $$\text{logits}_i = \frac{W_i \cdot h}{T}, \quad p = \text{softmax}(\text{logits}_{0..K-1})$$

---

## Multi-Language Structured Decision SDKs (`sdk/`)

All 5 SDKs expose a unified structured evaluation client over `llama-server` / OpenAI-compatible endpoints (plus optional custom `tool-route.json` projection), supporting:
- **Boolean (`noul`)**: Yes/No gating with calibrated probability & confidence.
- **Choice (`choice`)**: 2–255 candidate options with `probs` distribution & best index.
- **Ordinal Score (`score`)**: 2–10 discrete rating levels with expected score & distribution.
- **Parallel Batch Evaluation**: Concurrent evaluation of multiple questions against a shared context/image.

| Language | File | Dependencies |
| :--- | :--- | :--- |
| **Python** | [`sdk/python/sonicjev.py`](sdk/python/sonicjev.py) | `urllib` (stdlib only) |
| **TypeScript** | [`sdk/ts/sonicjev.ts`](sdk/ts/sonicjev.ts) | `fetch` (Node 18+ / Deno / Bun / Browser) |
| **Go** | [`sdk/go/sonicjev.go`](sdk/go/sonicjev.go) | `net/http` (stdlib only) |
| **Rust** | [`sdk/rust/sonicjev.rs`](sdk/rust/sonicjev.rs) | `reqwest` + `serde` + `tokio` |
| **C++17** | [`sdk/cpp/sonicjev.hpp`](sdk/cpp/sonicjev.hpp) | Header-only (`libcurl` + `nlohmann/json`) |

---

## Reproduction: Distillation & SLIM-Q Quantization

```bash
pip install -r requirements.txt
```

1. **Single-Stage Joint Distillation** (Tool-Route + General + Vision + 4-Frame Video):
   ```bash
   export CF_ACCOUNT_ID="your_cloudflare_account_id"
   export CF_API_TOKEN="your_cloudflare_api_token"
   python scripts/colab_sonicjev_v2.py --work-dir ./work_v2 --sizes 0.8b 2b 4b
   ```
2. **SLIM-Q Mixed-Precision Quantization + 4-Suite Benchmark + Upload**:
   ```bash
   python scripts/colab_v2_quant_eval_pub.py --sizes 0.8B 2B 4B
   ```
3. **Local RTX 4060 / GPU Speed Benchmark**:
   ```bash
   python scripts/bench_sonicjev_vs_valen.py --llama-bench llama-bench.exe --models SonicJev-2B=SonicJev-2B-IQ3_XS.gguf
   ```

## License

[Apache-2.0](LICENSE) (both model weights and codebase)
