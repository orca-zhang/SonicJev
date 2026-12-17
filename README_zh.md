<div align="center">
  <img src="assets/logo.png" alt="SonicJev Logo" width="420" />
  <h1>SonicJev</h1>
  <p><a href="README.md">English</a> · <strong>中文</strong></p>
</div>

**超快、单次前向传播的多模态（文本 + 图像 + 视频）决策与工具路由模型系列：基于 `Cloudflare/clef-2`（57B）蒸馏至 `Qwen3.5`（0.8B / 2B / 4B / 9B / 27B），并采用 SLIM-Q（敏感度与层级感知混合量化）进行极限压缩。**

[![Hugging Face](https://img.shields.io/badge/HuggingFace-SonicJev-yellow)](https://huggingface.co/orca-zhang/SonicJev-2B)
[![ModelScope](https://img.shields.io/badge/ModelScope-SonicJev-blue)](https://modelscope.cn/models/orcazhang/SonicJev-2B)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## 为什么选择 SonicJev？

传统大语言模型为了选择一个工具、分类一张图片或执行一条安全护栏，往往需要逐 token 生成 JSON 或自然语言，耗费数百毫秒。**SonicJev** 用**单次前向传播的 24 维线性读出头（`tool-route.json`）**取代了缓慢的自回归解码：

- **零输出 Token 延迟**：在**单次前向传播**内同时评估文本、结构化状态、图像及多帧视频，直接输出经过校准的概率分布。
- **57B → 0.8B / 2B / 4B / 9B / 27B 联合蒸馏**：由 `Cloudflare/clef-2`（`@cf/cloudflare/clef-2`）软概率分布全量监督，联合覆盖工具路由、通用分类/安全护栏、视觉分类与 4 帧视频时序推理。
- **SLIM-Q（敏感度与层级感知混合量化）**：结合 `imatrix` 激活能量与架构敏感度先验（`scripts/auto_quant_plan.py`），将权重压缩至 `IQ4_XS` / `IQ3_XS` / `IQ2_XS` GGUF，同时保持读出头概率校准精度。
- **原生上游 `qwen35` GGUF 兼容**：无需任何魔改运行时补丁，原生运行于上游 `llama.cpp` 与 `llama-server`。

---

## 最新实测基准（当前已发布版本 — 多模态保留测试集 & 10 项决策榜单）

### 1. 核心多模态与工具路由基准

| 模型 | 基座 | SLIM-Q 量化 | GGUF 体积 | `mmproj` | 吞吐 (`llama-bench`) | 工具路由 (`eval.json`) | 通用决策 (`ag_news`+`sst2`) | 视觉决策 (`beans`+`cifar10`) | 视频时序 (4 帧) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`SonicJev-0.8B`** | Qwen3.5-0.8B | `IQ3_XS` | **427.5 MiB** | 195.5 MiB | L4 `pp256/tg32`: **18,107.5 / 297.9** tok/s | 7/11 (63.6%) | 16/20 (80.0%) | **20/20 (100.0%)** | **20/20 (100.0%)** |
| **`SonicJev-2B`** | Qwen3.5-2B | `IQ4_XS` | **1,173.4 MiB** | 637.3 MiB | L4 `pp256/tg32`: **10,579.4 / 168.7** tok/s | 9/11 (81.8%) | 18/20 (90.0%) | **19/20 (95.0%)** | **20/20 (100.0%)** |
| **`SonicJev-4B`** | Qwen3.5-4B | `IQ4_XS` | **2,483.2 MiB** | 641.3 MiB | L4 `pp256/tg32`: **4,930.1 / 83.3** tok/s | **10/11 (90.9%)** | **19/20 (95.0%)** | **19/20 (95.0%)** | **20/20 (100.0%)** |
| **`SonicJev-9B`** | Qwen3.5-9B | `IQ3_XS` | **4,097.8 MiB** | 875.6 MiB | A100 `pp512`: **4,020.6** tok/s | **11/11 (100.0%)** | **20/20 (100.0%)** | **20/20 (100.0%)** | **20/20 (100.0%)** |
| **`SonicJev-27B`** | Qwen3.5-27B | `IQ2_XS` | **10,123.1 MiB** | 884.6 MiB | A100 CUDA | **11/11 (100.0%)** | **19/20 (95.0%)** | **20/20 (100.0%)** | **20/20 (100.0%)** |

*(注：`0.8B / 2B / 4B` 在 20 语言零样本 `sib200` 评测中的准确率为 **93.0% / 100.0% / 100.0%**。)*

### 2. 10 项决策基准评测（`scripts/eval_10_benchmarks.py`，每项抽样 `n=50`）

| 模型 | BBH | Financial PhraseBank | JudgeBench | RAGTruth | WinoGrande | JevBench (hard) | Banking77 | MASSIVE 1.1 | AG News | DAIR Emotion |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Original Jev (Published)` | 94.3% | 77.0% | 78.6% | 77.3% | 90.7% | 74.1% | 80.3% | 81.7% | 91.0% | 48.0% |
| **`SonicJev-0.8B`** (`IQ3_XS`) | 45.8% | 32.0% | 44.0% | 38.0% | 50.0% | 26.0% | 32.0% | 56.0% | 90.0% | **82.0%** |
| **`SonicJev-2B`** (`IQ4_XS`) | 60.4% | 48.0% | 70.0% | 44.0% | 52.0% | 22.0% | 42.0% | 54.0% | **98.0%** | 46.0% |
| **`SonicJev-4B`** (`IQ4_XS`) | 54.2% | 62.0% | 74.0% | 38.0% | 62.0% | 24.0% | 22.0% | 72.0% | **94.0%** | **60.0%** |
| **`SonicJev-9B`** (`IQ3_XS`) | 64.6% | 62.0% | **80.0%** | 40.0% | 66.0% | 24.0% | 22.0% | **84.0%** | **98.0%** | **62.0%** |
| **`SonicJev-27B`** (`IQ2_XS`) | 72.9% | 74.0% | 72.0% | 68.0% | 82.0% | 34.0% | 34.0% | **88.0%** | **98.0%** | **68.0%** |

### 3. 同等条件延迟横向实测对比（同机 8 线程 CPU & RTX 4060 GPU）

| 模型 | 磁盘体积 | 8 线程 CPU `p50` | RTX 4060 CUDA `p50` | 相对 `SonicJev-0.8B` 耗时 (CPU / GPU) | 工具路由 (`eval.json`) | 通用决策 (20 题) | 架构兼容性与模态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SonicJev-0.8B`** (`IQ4_XS`) | **495.0 MiB** | **169.9 ms/req** | **17.19 ms/req** | **1.00× / 1.00×** | 8/11 (72.7%) | 18/20 (90.0%) | 原生上游 `qwen35` GGUF；文本 + 图像 + 视频 *(A100 `llama-bench`: `pp256=12,635.3`, `tg32=475.0` tok/s)* |
| **`SonicJev-2B`** (`IQ3_XS`) | **1020.6 MiB** | **245.1 ms/req** | **33.11 ms/req** | 慢 1.44× / 1.93× | **10/11 (90.9%)** *(GGUF)* | 16/20 (80.0%) | 原生上游 `qwen35` GGUF；文本 + 图像 + 视频 |
| **`SonicJev-4B`** (`IQ3_XS`) | **2063.4 MiB** | 562.4 ms/req | **62.42 ms/req** | 慢 3.31× / 3.63× | **10/11 (90.9%)** *(GGUF)* | **19/20 (95.0%)** | 原生上游 `qwen35` GGUF；文本 + 图像 + 视频 |
| `Valen-Decision-1.5-0.8B` (`Q5_K_M`) | 568.3 MiB | 378.0 ms/req | 35.35 ms/req | 慢 **2.22× / 2.06×** | **10/11 (90.9%)** | **19/20 (95.0%)** | 原生 `/v1/decisions` 决策头；需专用 `valen` 运行时（上游 `llama-bench` 无法加载） |
| `jaredpalmer/Kev-0.8B` (`Qwen3.5-0.8B` + LoRA) | 1740.8 MiB | 1,503.0 ms/req *(PyTorch)* | 240.12 ms/req | 慢 **8.85× / 13.97×** | 9/11 (81.8%) | **19/20 (95.0%)** | 纯文本 PyTorch/PEFT（`noul`/`choice`/`score`），无视觉/视频编码器 |
| `NandhaKishorM/Laya`（默认编码器） | 807.0 MiB | 857.1 ms/req *(PyTorch)* | 89.82 ms/req | 慢 **5.04× / 5.23×** | 3/11 (27.3%) | 18/20 (90.0%) | 默认轻量版仅支持英文，且不理解结构化状态/附件有无校验（全翻英文仅 `1/11`）；多模态/多语言需切重型 `vegaml=True` |

---

## 模型下载

| 规格 | 基座 | SLIM-Q GGUF | Hugging Face | ModelScope（魔搭） |
| :--- | :--- | :--- | :--- | :--- |
| **0.8B** | Qwen3.5-0.8B | `IQ3_XS` (427.5 MiB) | [orca-zhang/SonicJev-0.8B](https://huggingface.co/orca-zhang/SonicJev-0.8B) | [orcazhang/SonicJev-0.8B](https://modelscope.cn/models/orcazhang/SonicJev-0.8B) |
| **2B** | Qwen3.5-2B | `IQ4_XS` (1,173.4 MiB) | [orca-zhang/SonicJev-2B](https://huggingface.co/orca-zhang/SonicJev-2B) | [orcazhang/SonicJev-2B](https://modelscope.cn/models/orcazhang/SonicJev-2B) |
| **4B** | Qwen3.5-4B | `IQ4_XS` (2,483.2 MiB) | [orca-zhang/SonicJev-4B](https://huggingface.co/orca-zhang/SonicJev-4B) | [orcazhang/SonicJev-4B](https://modelscope.cn/models/orcazhang/SonicJev-4B) |
| **9B** | Qwen3.5-9B | `IQ3_XS` (4,097.8 MiB) | [orca-zhang/SonicJev-9B](https://huggingface.co/orca-zhang/SonicJev-9B) | [orcazhang/SonicJev-9B](https://modelscope.cn/models/orcazhang/SonicJev-9B) |
| **27B** | Qwen3.5-27B | `IQ2_XS` (10,123.1 MiB) | [orca-zhang/SonicJev-27B](https://huggingface.co/orca-zhang/SonicJev-27B) | [orcazhang/SonicJev-27B](https://modelscope.cn/models/orcazhang/SonicJev-27B) |

---

## 快速开始（`llama.cpp`）

1. 从 Hugging Face 或 ModelScope 下载对应的 `.gguf`、`tool-route.json` 以及（如需图像/视频理解）`mmproj-f16.gguf`。
2. 以 embedding 模式启动 `llama-server`，提取末尾 token 隐状态：

```bash
llama-server -m SonicJev-2B-IQ4_XS.gguf --mmproj SonicJev-2B-mmproj-f16.gguf --embedding --pooling last --embd-normalize -1 -ngl 99 --port 9931
```

3. 使用 `tool-route.json` 对候选选项 `[0..K-1]` 打分：
   $$\text{logits}_i = \frac{W_i \cdot h}{T}, \quad p = \text{softmax}(\text{logits}_{0..K-1})$$

---

## 多语言结构化决策 SDK（`sdk/`）

5 种语言 SDK 均基于 `llama-server` / OpenAI 兼容端点（并可选加载自定义 `tool-route.json` 投影矩阵）提供统一的结构化决策客户端，支持：
- **布尔判断（`noul`）**：True/False 门控与校准概率、置信度输出。
- **多选路由（`choice`）**：支持 2–255 个候选项，返回完整概率分布 `probs` 与最佳索引。
- **有序评分（`score`）**：支持 2–10 级离散评分，输出期望分值与各档位概率。
- **并行批量评估（Parallel Batch）**：针对同一上下文或图像，并发评估多个独立问题。

| 语言 | 文件路径 | 依赖 |
| :--- | :--- | :--- |
| **Python** | [`sdk/python/sonicjev.py`](sdk/python/sonicjev.py) | `urllib`（纯标准库） |
| **TypeScript** | [`sdk/ts/sonicjev.ts`](sdk/ts/sonicjev.ts) | `fetch`（Node 18+ / Deno / Bun / 浏览器） |
| **Go** | [`sdk/go/sonicjev.go`](sdk/go/sonicjev.go) | `net/http`（纯标准库） |
| **Rust** | [`sdk/rust/sonicjev.rs`](sdk/rust/sonicjev.rs) | `reqwest` + `serde` + `tokio` |
| **C++17** | [`sdk/cpp/sonicjev.hpp`](sdk/cpp/sonicjev.hpp) | 单头文件（`libcurl` + `nlohmann/json`） |

---

## 复现：蒸馏与 SLIM-Q 量化

```bash
pip install -r requirements.txt
```

1. **单阶段联合蒸馏**（工具路由 + 通用决策 + 视觉 + 4 帧视频）：
   ```bash
   export CF_ACCOUNT_ID="your_cloudflare_account_id"
   export CF_API_TOKEN="your_cloudflare_api_token"
   python scripts/colab_sonicjev_v2.py --work-dir ./work_v2 --sizes 0.8b 2b 4b
   ```
2. **SLIM-Q 混合精度量化 + 4 项基准评测 + 模型发布**：
   ```bash
   python scripts/colab_v2_quant_eval_pub.py --sizes 0.8B 2B 4B
   ```
3. **本地 RTX 4060 / GPU 推理速度基准测试**：
   ```bash
   python scripts/bench_sonicjev_vs_valen.py --llama-bench llama-bench.exe --models SonicJev-2B=SonicJev-2B-IQ3_XS.gguf
   ```

## 开源协议

[Apache-2.0](LICENSE)（模型权重与代码库均采用 Apache License 2.0 协议）
