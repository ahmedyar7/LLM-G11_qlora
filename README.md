<div align="center">

# MedTune-Bench: QLoRA vs LoRA on Medical Question Answering

**4-bit QLoRA vs 16-bit LoRA fine-tuning of Qwen2.5-1.5B-Instruct on PubMedQA, run on a free Colab T4 GPU**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-5.23-FFD21E)](https://github.com/huggingface/transformers)
[![PEFT](https://img.shields.io/badge/🤗%20PEFT-0.21-FFD21E)](https://github.com/huggingface/peft)
[![bitsandbytes](https://img.shields.io/badge/bitsandbytes-0.50-6E44FF)](https://github.com/bitsandbytes-foundation/bitsandbytes)
[![Colab T4](https://img.shields.io/badge/GPU-Colab%20T4-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Demo](https://img.shields.io/badge/🤗%20Spaces-Live%20Demo-blue)](https://huggingface.co/spaces/Umar-Malik-2006/MedTune-Bench)

**CS417 Large Language Models · Fall 2026 · Group G11**

Implemented paper: **QLoRA** (Dettmers et al., NeurIPS 2023) · Presented paper: **LoRA** (Hu et al., ICLR 2022)

[Live demo](https://huggingface.co/spaces/Umar-Malik-2006/MedTune-Bench) ·
[Results](#6-results) ·
[Quick start](#5-getting-started) ·
[Bug diary](bug_diary.md)

</div>

---

> [!WARNING]
> This is an academic course project. The models are **not** medical tools and must not be used for diagnosis, treatment or any other medical decision.

## Overview

We fine-tune **Qwen2.5-1.5B-Instruct** on the expert-labelled research questions of **PubMedQA** with two parameter-efficient methods. We use the same adapters, data and hyperparameters for both, so the only thing that changes is how the frozen base model is stored:

| | LoRA (16-bit) | QLoRA (4-bit) |
|---|---|---|
| Frozen base weights | fp16 | 4-bit NormalFloat (NF4) + double quantization |
| Trainable parameters | LoRA adapters (r = 16, all linear layers) | The same LoRA adapters |
| Optimizer | AdamW | Paged AdamW |

We report **accuracy and macro-F1**, **peak GPU memory**, **training time**, **adapter size**, **blind human ratings** and an estimate of the **communication cost** of sharing adapters instead of full models.

### Key findings

| | LoRA 16-bit | QLoRA 4-bit |
|---|---:|---:|
| Test accuracy (n = 400) | **73.00%** | 70.25% |
| Gain over original fp16 model | +17.50 pp | +14.75 pp |
| Base-model memory | 2.875 GiB | **1.074 GiB** (−62.6%) |
| Peak allocated training memory | 7.545 GiB | **6.722 GiB** (−10.9%) |
| Training time | **11.49 min** | 14.82 min (+29.0%) |
| Human rating, overall (1–5) | 3.950 | **3.958** |

- **QLoRA cuts base-model memory by about 63%.** The cut in peak training memory is smaller (about 11%) because activations, gradients and optimizer state are still stored at full size.
- **QLoRA scored 2.75 pp below LoRA**, but the paired McNemar test gives p = 0.0708. The difference is not statistically significant at the 5% level. It also does not show that the two methods are equivalent.
- **Sharing only the adapters would send 97.6% fewer bytes** than sharing the full fp16 model. This is an estimate from file sizes, not a privacy guarantee.

---

## Table of contents

1. [Research questions](#1-research-questions)
2. [Dataset](#2-dataset)
3. [Method](#3-method)
4. [Repository structure](#4-repository-structure)
5. [Getting started](#5-getting-started)
6. [Results](#6-results)
7. [Ablations and precision cross-check](#7-ablations-and-precision-cross-check)
8. [Communication-cost study](#8-communication-cost-study)
9. [Trained adapters and live demo](#9-trained-adapters-and-live-demo)
10. [Reproducibility](#10-reproducibility)
11. [Limitations](#11-limitations)
12. [Team and contributions](#12-team-and-contributions)
13. [AI tools usage and disclosure](#13-ai-tools-usage-and-disclosure)
14. [References](#14-references)

---

## 1. Research questions

| ID | Question |
|---|---|
| **RQ1 (memory)** | How much less GPU memory does 4-bit QLoRA need than 16-bit LoRA on a free Colab T4? |
| **RQ2 (quality)** | Does QLoRA reach the same accuracy as LoRA on PubMedQA? |
| **RQ3 (cost)** | How do training time and adapter size compare? |
| **RQ4 (design choices)** | How does training precision interact with inference precision? Rank, placement and quantization ablations are future work. |
| **RQ5 (communication)** | How many bytes per round are saved by sending adapters instead of the full model? |

## 2. Dataset

**PubMedQA** (`qiaojin/PubMedQA`, config `pqa_labeled`) contains 1,000 research questions written from PubMed abstracts. Experts labelled each question **yes / no / maybe**, and each one comes with a `long_answer`, which is the conclusion of the abstract.

**Why we chose it:**
- It is public and needs no access approval.
- It is a real biomedical task.
- It has a clear automatic metric (3-class accuracy and macro-F1).
- The `long_answer` field gives free text for human rating.
- It is small enough to train on a free T4.

**Split.** The split is stratified by label with seed 42 and is created by `src/data.py`.

| Split | yes | no | maybe | Total |
|---|---:|---:|---:|---:|
| train | 276 | 169 | 55 | **500** |
| val | 55 | 34 | 11 | **100** |
| test | 221 | 135 | 44 | **400** |
| rating10 (subset of test) | 5 | 3 | 2 | **10** |

- **Majority-class baseline** (always answer "yes") on test: accuracy **0.5525**, macro-F1 **0.2373**.
- Abstracts are cut to their **last 384 tokens**, keeping the RESULTS section, which matters most. 114 of the 500 training abstracts were cut.
- Training sequence length: mean 445, 95th percentile 545, maximum 613 tokens.

<details>
<summary><b>Prompt format</b> (applied through Qwen's chat template)</summary>

```
SYSTEM:    You are a biomedical research assistant. Read the abstract and answer the research
           question with exactly one word: yes, no, or maybe. Then give a short explanation.
USER:      Question: <question>
           Abstract:
           BACKGROUND: ...  METHODS: ...  RESULTS: ...
           Answer with yes, no, or maybe on the first line, then explain.
ASSISTANT: <yes|no|maybe>
           Explanation: <long_answer>
```

</details>

## 3. Method

**LoRA** keeps each weight matrix *W* frozen and learns a low-rank update:
`Y = XW + s · X · L1 · L2`, with rank *r* ≪ *d*. Only `L1` and `L2` are trained and saved.

**QLoRA** stores the frozen *W* in 4-bit and adds three techniques:
- **NF4.** 16 quantization levels placed at the quantiles of a normal distribution, applied in blocks of 64 weights.
- **Double quantization.** The per-block scaling constants are also quantized, which saves about 0.37 bits per parameter.
- **Paged optimizers.** During memory spikes, optimizer state is moved to CPU RAM so the run does not crash.

During the forward pass, the 4-bit weights are dequantized to fp16. Gradients flow through the frozen base model to the LoRA adapters, and only the adapter parameters are updated.

### Our setup

Choices that differ from the paper are marked with ⚑.

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0, no access approval needed).
- ⚑ **Compute dtype: fp16.** The paper uses bf16, but the T4 does not support bf16 natively.
- **Loss on answer tokens only.** The prompt tokens are masked out.
- ⚑ **Evaluation by label likelihood.** For the first answer token we add up P(yes)+P(Yes), P(no)+P(No) and P(maybe)+P(Maybe), then predict the label with the highest total. Every model is scored the same way, whatever it writes after that token.
- **Metrics:** accuracy, macro-F1, per-class recall, confusion matrices, 95% bootstrap confidence intervals (1,000 resamples) and a paired McNemar test.
- **Fair memory measurement.** Every training and evaluation job runs in its **own Python process**, so an earlier run cannot inflate `torch.cuda.max_memory_allocated()`.
- **Same software stack for both methods.** Both use Hugging Face PEFT with bitsandbytes. We do not use Unsloth, because its custom kernels would mix the effect of 4-bit storage with the effect of Unsloth itself.

### Training configuration (same for both methods)

| Setting | Value |
|---|---|
| Rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Trainable parameters | 18,464,768 (1.182%) |
| Epochs / optimizer steps | 3 / 96 |
| Batch size × gradient accumulation | 4 × 4 (effective batch 16) |
| Learning rate / warmup ratio | 2e-4 / 0.03 |
| Max gradient norm | 0.3 |
| Maximum sequence length | 768 |
| Gradient checkpointing | Enabled |
| Adapter parameter dtype | fp32 |
| Optimizer | `adamw_torch` (LoRA) · `paged_adamw_32bit` (QLoRA) |

## 4. Repository structure

```
LLM-G11_qlora/
├── README.md
├── requirements.txt            # pinned dependencies (PyTorch comes from Colab)
├── bug_diary.md                # problems we hit and how we fixed them
├── src/
│   ├── data.py                 # download, stratified split, truncation, prompt building
│   ├── train.py                # LoRA / QLoRA fine-tuning (fp16, nf4, fp4 bases)
│   └── eval.py                 # label-likelihood scoring, bootstrap CIs, generations
├── notebooks/
│   ├── 00_setup_data.ipynb                     # environment check and data preparation
│   ├── 01_baseline_eval.ipynb                  # original model in fp16 and NF4
│   ├── 02_lora_16bit.ipynb                     # LoRA training and evaluation
│   ├── 03_qlora_4bit.ipynb                     # QLoRA training and evaluation
│   ├── 04_crosscheck_and_rating_sheet.ipynb    # 2×2 precision cross-check and blind rating sheet
│   ├── 05_results_analysis.ipynb               # tables, figures, statistics
│   ├── 06_huggingface_deployment .ipynb        # publish adapters and Gradio Space
│   └── 07_ablations.ipynb                      # optional rank, placement and quantization ablations
└── results/
    ├── comparison.md           # written comparison of the runs
    ├── summary_metrics.csv     # one row per run; rebuilds every results table
    ├── *_metrics.json          # per-run metrics, including the exact command used
    ├── *_predictions.csv       # per-question test predictions
    ├── table_*.csv             # result tables used in this README
    ├── env_versions.json       # exact library versions of our runs
    ├── human_eval/             # rubric, blind sheet, answer key, three rater files
    └── figures/                # all plots shown below
```

Model weights, checkpoints and data are not stored in Git (see `.gitignore`). During training they are written to Google Drive:

```
MyDrive/cs417_g11_qlora/
├── data/   ├── adapters/   ├── checkpoints/   ├── results/   └── logs/
```

## 5. Getting started

### Option A: Google Colab (recommended, free tier)

1. In Colab, go to **File → Open notebook → GitHub** and paste this repository's URL.
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Run all cells from top to bottom. In every notebook, **Cell 1** mounts Google Drive and clones or pulls this repository, and **Cell 2** installs `requirements.txt`.
4. Run the notebooks in order: `00 → 01 → 02 → 03 → 04 → 05`. Notebooks `06` (deployment) and `07` (ablations) are optional.

> [!TIP]
> **Disconnects are safe.** Every script saves its outputs to Drive and skips work that is already finished. After a disconnect, re-run Cell 1 and then the cell that was interrupted.

> [!NOTE]
> You can ignore the red pip message `cudf-cu13 … requires pyarrow<24`. We do not use cudf (see [`bug_diary.md`](bug_diary.md), entry 1).

### Option B: Command line

```bash
git clone https://github.com/ahmedyar7/LLM-G11_qlora.git
cd LLM-G11_qlora
pip install -r requirements.txt   # requires a CUDA GPU and a preinstalled PyTorch

# 1. Prepare data (skips if already done; --force rebuilds it)
python src/data.py --data_dir <drive>/data --seed 42 --n_train 500 --n_val 100 --n_test 400

# 2. Evaluate the untrained model in 16-bit and 4-bit
python src/eval.py --tag baseline_fp16 --base fp16 --data_dir <drive>/data --out_dir <drive>/results
python src/eval.py --tag baseline_nf4  --base nf4  --data_dir <drive>/data --out_dir <drive>/results

# 3. Train LoRA (fp16 base) and QLoRA (NF4 base)
python src/train.py --tag lora_fp16 --base fp16 --data_dir <drive>/data --adapter_root <drive>/adapters --out_dir <drive>/results
python src/train.py --tag qlora_nf4 --base nf4  --data_dir <drive>/data --adapter_root <drive>/adapters --out_dir <drive>/results

# 4. Evaluate a trained adapter
python src/eval.py --tag qlora_nf4 --base nf4 --adapter <drive>/adapters/qlora_nf4 --data_dir <drive>/data --out_dir <drive>/results
```

<details>
<summary><b>Useful flags</b></summary>

| Script | Flag | Purpose |
|---|---|---|
| `eval.py`, `train.py` | `--base {fp16,nf4,fp4}` | Precision of the frozen base model |
| `eval.py`, `train.py` | `--no_double_quant` | Turn off double quantization (4-bit only) |
| `eval.py`, `train.py` | `--limit N` | Use only the first N examples (quick test) |
| `eval.py`, `train.py` | `--force` | Re-run a tag that already has results |
| `eval.py` | `--batch_size 4` | Smaller batches when GPU memory is tight |
| `train.py` | `--r`, `--alpha`, `--target_modules` | LoRA rank, scaling and placement |
| `train.py` | `--max_steps N` | Stop after N optimizer steps (smoke test) |

</details>

## 6. Results

All numbers come from our recorded Colab T4 runs on the **400 held-out test questions**. Memory and storage are given in binary units (GiB / MiB).

### 6.1 Automatic evaluation

| Model | Accuracy (95% bootstrap CI) | Macro-F1 |
|---|---:|---:|
| Majority class (always "yes") | 55.25% | 0.2373 |
| Original fp16 | 55.50% (50.50–60.50%) | 0.2429 |
| Original NF4 | 56.25% (51.50–61.25%) | 0.2686 |
| **LoRA 16-bit** | **73.00%** (68.50–77.25%) | **0.5094** |
| **QLoRA 4-bit** | 70.25% (65.50–74.50%) | 0.4892 |

<p align="center"><img src="results/figures/accuracy_comparison.png" alt="Accuracy comparison" width="720"></p>

LoRA improved accuracy over the original fp16 model by **17.50 pp** and QLoRA by **14.75 pp**. QLoRA scored 2.75 pp below LoRA. The paired McNemar test gives p = 0.0708, so the difference is not statistically significant at the 5% level, and the test does not show that the two methods are equivalent. Both trained models have **zero recall on the minority `maybe` class**.

### 6.2 Training and memory cost

| Metric | LoRA | QLoRA | QLoRA change |
|---|---:|---:|---:|
| Base model loaded (GiB) | 2.875 | 1.074 | **−62.6%** |
| Before training, with adapter (GiB) | 2.944 | 1.578 | −46.4% |
| Peak allocated training memory (GiB) | 7.545 | 6.722 | −10.9% |
| Peak reserved training memory (GiB) | 14.107 | 13.365 | −5.3% |
| Training time (min) | 11.49 | 14.82 | +29.0% |
| Final validation loss | 1.7108 | 1.7420 | +1.8% |
| Adapter size (MiB) | 70.49 | 70.49 | 0% |

<p align="center">
  <img src="results/figures/memory_lora_vs_qlora.png" alt="Memory comparison" width="49%">
  <img src="results/figures/training_cost_comparison.png" alt="Training cost" width="49%">
</p>
<p align="center"><img src="results/figures/loss_lora_vs_qlora.png" alt="Training and validation loss" width="720"></p>

QLoRA greatly reduces the memory used by the base model. The saving in peak training memory is smaller because activations, gradients and optimizer state are not quantized. QLoRA also trains more slowly, because the 4-bit weights are dequantized again in every forward pass. Both adapters have the same architecture and dtype, so they are the same size. Validation loss rises after epoch 1 in both runs, which suggests some overfitting.

### 6.3 Human evaluation

Three group members rated answers to 10 held-out questions **blind**, on a 1–5 scale ([rubric](results/human_eval/rubric.txt)).

| Model | Correctness | Relevance | Factual accuracy | Clarity / usefulness | Overall |
|---|---:|---:|---:|---:|---:|
| Original fp16 | 2.900 | **4.733** | 3.667 | 3.967 | 3.817 |
| LoRA | 3.667 | 4.300 | **3.867** | 3.967 | 3.950 |
| QLoRA | **3.700** | 4.433 | 3.667 | **4.033** | **3.958** |

<p align="center"><img src="results/figures/human_scores.png" alt="Human evaluation" width="720"></p>

Weighted inter-rater kappa ranged from **0.611 to 0.861**. Both fine-tuned models improved mean correctness and overall ratings. With only 10 questions, this evaluation cannot show clinical reliability.

**Detailed results:**
[comparison.md](results/comparison.md) ·
[quality metrics](results/table_quality_all.csv) ·
[training cost](results/table_cost_lora_vs_qlora.csv) ·
[paired test](results/table_paired_lora_vs_qlora.csv) ·
[human scores](results/human_scores.csv) ·
[inter-rater agreement](results/human_agreement.csv)

## 7. Ablations and precision cross-check

### 7.1 2 × 2 training vs inference precision (completed)

| Adapter trained with | Tested on fp16 base | Tested on NF4 base |
|---|---:|---:|
| LoRA (fp16) | **73.00%** | 69.50% |
| QLoRA (NF4) | 69.25% | **70.25%** |

Each adapter does best when it is evaluated at the precision it was trained with. Swapping the base precision at inference costs 1.0–3.5 pp. This cross-check separates the effect of quantization during training from the effect of quantization during inference ([source](results/table_2x2_train_vs_test_precision.csv)).

### 7.2 Further ablations (future work)

[`notebooks/07_ablations.ipynb`](notebooks/07_ablations.ipynb) can run the following experiments, but **we do not report any results for them**:

- **LoRA placement:** all linear layers vs `q_proj` + `v_proj` only
- **Rank:** 4, 16 and 64
- **Quantization type:** NF4 vs FP4
- **Double quantization:** on vs off

## 8. Communication-cost study

This is a **calculated estimate** of communication cost in a federated-style setting. **We did not build or run a federated learning system.** For 5 clients and 10 rounds, with one download and one upload per client per round:

```
bytes per round = 2 × clients × payload bytes
```

| Payload | Size (MiB) | Per round (MiB) | 10 rounds (GiB) | Saving |
|---|---:|---:|---:|---:|
| Full fp16 model | 2944.44 | 29444.4 | 287.54 | — |
| LoRA adapter (fp32) | 70.49 | 704.9 | 6.88 | 97.61% |
| QLoRA adapter (fp32) | 70.49 | 704.9 | 6.88 | 97.61% |
| Either adapter cast to fp16 (estimated) | 35.22 | 352.2 | 3.44 | **98.80%** |

<p align="center"><img src="results/figures/communication_comparison.png" alt="Communication comparison" width="720"></p>

Sources: [storage](results/storage.csv) · [communication](results/communication.csv).

> [!IMPORTANT]
> Sending fewer bytes is **not** a privacy guarantee. Adapters can still leak information about the training data.

## 9. Trained adapters and live demo

### Adapters

| Model | Size | Hugging Face Hub | Google Drive |
|---|---:|---|---|
| LoRA (16-bit) | 70.49 MiB | [`Umar-Malik-2006/medtune-lora-fp16`](https://huggingface.co/Umar-Malik-2006/medtune-lora-fp16) | [folder](https://drive.google.com/drive/folders/1KTiqoZ2TN7bLBX8dovhiGn3FDGoSQH7A) |
| QLoRA (4-bit NF4) | 70.49 MiB | [`Umar-Malik-2006/medtune-qlora-nf4`](https://huggingface.co/Umar-Malik-2006/medtune-qlora-nf4) | [folder](https://drive.google.com/drive/folders/18HvxpO7lxLv7ksPticQY7vBR4d86_R-L) |

Each adapter folder contains `adapter_config.json`, `adapter_model.safetensors` and `README.md`. Both adapters need the base model `Qwen/Qwen2.5-1.5B-Instruct`. To reproduce our main comparison, load the **LoRA adapter on an fp16 base** and the **QLoRA adapter on an NF4 base** with double quantization and fp16 compute:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base, "Umar-Malik-2006/medtune-qlora-nf4").eval()
```

If a Google Drive link is restricted, request access from the repository maintainers.

### Live demo: MedTune-Bench

The [**MedTune-Bench Space**](https://huggingface.co/spaces/Umar-Malik-2006/MedTune-Bench) lets you compare the original, LoRA and QLoRA models on medical research questions:

- Side-by-side comparison of the three models
- Yes / no / maybe predictions with generated explanations
- Inference time measured live
- A summary of the experimental results

> [!NOTE]
> The Space runs **fp32 inference on CPU** (free Hugging Face hosting), so it is slower than the T4 GPU used for training. Deployment problems and fixes are documented in [`bug_diary.md`](bug_diary.md).

## 10. Reproducibility

**Environment of our runs** (from [`results/env_versions.json`](results/env_versions.json)):

| Component | Version |
|---|---|
| GPU | NVIDIA Tesla T4 (15 GB, compute capability 7.5) |
| Python | 3.13.16 |
| PyTorch | 2.14.1 + CUDA 13.0 (preinstalled on Colab) |
| transformers | 5.23.0 |
| peft | 0.21.3 |
| bitsandbytes | 0.50.2 |
| accelerate | 1.16.0 |
| datasets | 5.2.0 |

- **Fixed seed 42** for the data split, training and bootstrap.
- **Greedy decoding** for all generated answers.
- Every `*_metrics.json` file stores the **exact command** that produced it.
- [`results/summary_metrics.csv`](results/summary_metrics.csv) has one row per run, so every results table can be rebuilt from it.
- Each training and evaluation job runs in its **own process**, so memory measurements from one run do not affect the next.

## 11. Limitations

- **Small test set.** 400 questions give wide confidence intervals, so the gap between LoRA and QLoRA may not be meaningful.
- **Small human evaluation.** 10 questions were rated by 3 raters, none of whom are medical experts.
- **Label imbalance.** `maybe` makes up about 11% of the data, so macro-F1 depends heavily on a few examples. Both trained models have zero recall on this class.
- **One setting only.** We tested one model size, one GPU type (T4) and fp16 compute instead of bf16, so the results may not hold for other settings.
- **Truncated abstracts.** Keeping only the last 384 tokens removes some context from long abstracts.
- **Ablations not done.** We report no results for the rank, placement, FP4 or double-quantization sweeps.
- **Estimated communication cost.** The numbers come from file sizes. We did not measure real network or federated training.

## 12. Team and contributions

| Member | Responsibilities |
|---|---|
| **Muhammad Umar Malik** | QLoRA research and implementation, model fine-tuning, training environment setup, GitHub repository management and the interactive demo. |
| **Ahmed Yar** | LoRA research and implementation review, baseline evaluation, model performance comparison, GPU memory benchmarking and communication-cost analysis. |
| **Fatima Raza** | Dataset preparation and analysis, human evaluation, results visualization, literature review, project documentation and report preparation. |

All three members share responsibility for reviewing the findings, preparing the presentation and understanding the full methodology.

## 13. AI tools usage and disclosure

We used the following AI tools during development:

- **Claude (Anthropic):** project planning, help reading the research papers, code generation, experimental methodology, debugging and results analysis.
- **ChatGPT (OpenAI):** technical explanations, implementation guidance, code review, debugging, Hugging Face deployment, organizing the GitHub repository and documentation.

We used these tools as development and learning assistants. **All reported results come from real training and evaluation runs on Google Colab, not from AI tools.** The group takes responsibility for understanding, reviewing and being able to explain all submitted code and findings.

## 14. References

1. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. **QLoRA: Efficient Finetuning of Quantized LLMs.** *NeurIPS*, 2023.
2. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. **LoRA: Low-Rank Adaptation of Large Language Models.** *ICLR*, 2022.
3. Q. Jin, B. Dhingra, Z. Liu, W. Cohen, X. Lu. **PubMedQA: A Dataset for Biomedical Research Question Answering.** *EMNLP-IJCNLP*, 2019.
4. Qwen Team. **Qwen2.5 Technical Report.** arXiv:2412.15115, 2024.
5. Hugging Face [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [Datasets](https://github.com/huggingface/datasets), [Accelerate](https://github.com/huggingface/accelerate), and [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) (T. Dettmers et al.).

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@inproceedings{dettmers2023qlora,
  title     = {QLoRA: Efficient Finetuning of Quantized LLMs},
  author    = {Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2023}
}

@inproceedings{hu2022lora,
  title     = {LoRA: Low-Rank Adaptation of Large Language Models},
  author    = {Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  booktitle = {International Conference on Learning Representations},
  year      = {2022}
}

@inproceedings{jin2019pubmedqa,
  title     = {PubMedQA: A Dataset for Biomedical Research Question Answering},
  author    = {Jin, Qiao and Dhingra, Bhuwan and Liu, Zhengping and Cohen, William and Lu, Xinghua},
  booktitle = {Proceedings of EMNLP-IJCNLP},
  year      = {2019}
}
```

</details>

---

<div align="center">
<sub>CS417 Large Language Models · Fall 2026 · Group G11 · For academic research and demonstration only. Not for medical use.</sub>
</div>
