# QLoRA vs LoRA on Medical Question Answering

**CS417 Large Language Models · Fall 2026 · Group G11**
Implemented paper: **P10 QLoRA** (Dettmers et al., NeurIPS 2023) · Presented paper: **P9 LoRA** (Hu et al., ICLR 2022)

We fine-tune **Qwen2.5-1.5B-Instruct** on the medical research questions of **PubMedQA** in two ways and compare them:

| | LoRA (16-bit) | QLoRA (4-bit) |
|---|---|---|
| Frozen base weights stored as | fp16 | 4-bit NormalFloat (NF4) + double quantization |
| Trainable part | LoRA adapters | the same LoRA adapters |
| Optimizer | AdamW | paged AdamW |

We report **accuracy, peak GPU memory, adapter file size**, group ratings of 10 answers before and after fine-tuning, and an estimate of the **bytes sent per round if adapters were shared instead of the full model**. That last part is a communication-cost study, **not** a privacy guarantee.

> ⚠️ This is a course project. The models are **not** medical tools and must not be used for medical decisions.

---

## Contents
1. [Research questions](#1-research-questions)
2. [Dataset](#2-dataset)
3. [Method](#3-method)
4. [Repository structure](#4-repository-structure)
5. [How to run](#5-how-to-run-google-colab-free-tier)
6. [Results](#6-results)
7. [Ablations](#7-ablations)
8. [Communication-cost study](#8-communication-cost-study)
9. [Reproducibility](#9-reproducibility)
10. [Limitations](#10-limitations)
11. [Team and contributions](#11-team-and-contributions)
12. [AI-use disclosure](#12-ai-use-disclosure)
13. [References](#13-references)

---

## 1. Research questions
- **RQ1 (memory):** How much less GPU memory does 4-bit QLoRA need than 16-bit LoRA on a free Colab T4?
- **RQ2 (quality):** Does QLoRA reach the same accuracy as LoRA on PubMedQA?
- **RQ3 (cost):** How do training time and adapter file size compare?
- **RQ4 (design choices):** How much do LoRA placement, rank r, NF4 vs FP4 and double quantization matter?
- **RQ5 (communication):** How many bytes per round are saved by sending adapters instead of the full model?

## 2. Dataset
**PubMedQA**, Hugging Face ID `qiaojin/PubMedQA`, config `pqa_labeled`. It has 1000 research questions written from PubMed abstracts. Experts labelled each one **yes / no / maybe**, and each has a `long_answer` (the abstract's conclusion).

**Why this dataset:**
- It's public and needs no access approval.
- It's in the medical domain.
- It has a clear automatic metric: accuracy and macro-F1 over 3 classes.
- The `long_answer` gives us free text for human rating.
- It's small enough for a free T4.

**Split** (stratified by label, seed 42; created by `src/data.py`):

| Split | yes | no | maybe | Total |
|---|---|---|---|---|
| train | 276 | 169 | 55 | **500** |
| val | 55 | 34 | 11 | **100** |
| test | 221 | 135 | 44 | **400** |
| rating10 (subset of test) | 5 | 3 | 2 | **10** |

- **Majority-class baseline** (always answer "yes") on test: accuracy **0.5525**, macro-F1 **0.2373**.
- Abstracts are cut to their **last 384 tokens** (the RESULTS part matters most). 114 of the 500 training abstracts were cut.
- Training sequence length: mean 445, 95th percentile 545, max 613 tokens.

**Prompt format** (sent through Qwen's chat template):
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

## 3. Method
**LoRA** freezes each weight matrix W and learns a low-rank update, giving `Y = XW + s·X·L1·L2` with rank r ≪ d. Only `L1` and `L2` are trained and saved.

**QLoRA** stores the frozen W in 4-bit NF4 and uses three tricks:
- **NF4:** 16 levels placed at the quantiles of a normal distribution, with blocks of 64 weights.
- **Double quantization:** the per-block scaling constants are quantized too, saving about 0.37 bits per parameter.
- **Paged optimizers:** optimizer state moves to CPU RAM during memory spikes instead of crashing.

During each forward pass the 4-bit weights are turned back into 16-bit for the maths, and gradients flow only into the LoRA adapters.

**Our setup.** Differences from the paper are written in **bold**:
- Base model: `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0, no access approval needed).
- Compute dtype: **fp16**. The paper uses bf16, but the T4 has no native bf16.
- Training loss is on the answer tokens only; the prompt tokens are masked.
- **Evaluation by label likelihood.** We read the probability of the first answer token, with P(yes)+P(Yes), P(no)+P(No) and P(maybe)+P(Maybe), and predict the highest. Every model is scored the same way, however it phrases the rest of the answer.
- Metrics: accuracy, macro-F1, per-class recall, a confusion matrix, and 95% bootstrap confidence intervals (1000 resamples).
- **Fair memory measurement:** every training and evaluation job runs as a **separate Python process**, so `torch.cuda.max_memory_allocated()` is never polluted by an earlier run.
- Hugging Face PEFT + bitsandbytes is used for both arms. Unsloth is not used in the main comparison, because its custom kernels would mix "4-bit" and "Unsloth" effects and it does not expose FP4 or double-quantization switches.

## 4. Repository structure
```
├── README.md
├── requirements.txt          pinned library versions (torch = Colab's preinstalled version)
├── bug_diary.md              every bug we hit: error, cause, fix, time lost
├── src/
│   ├── data.py               ✅ download PubMedQA, stratified split, prompt format
│   ├── eval.py               ✅ label-likelihood scoring, metrics, bootstrap CI, generations
│   ├── train.py              ⏳ LoRA-16 / QLoRA-4 training (one process per run)
│   └── comm_cost.py          ⏳ adapter vs full-model bytes per round
├── notebooks/
│   ├── 00_setup_data.ipynb             ✅ environment, API checks, data split, 4-bit smoke test
│   ├── 01_baseline_eval.ipynb          ✅ untrained model in fp16 and NF4
│   ├── 02_lora_16bit.ipynb             ⏳
│   ├── 03_qlora_4bit.ipynb             ⏳
│   ├── 04_ablations.ipynb              ⏳ target modules, rank, NF4 vs FP4, double quant
│   ├── 05_comm_cost.ipynb              ⏳
│   ├── 06_error_analysis_rating.ipynb  ⏳ error analysis + blind group rating
│   ├── 07_gradio_demo.ipynb            ⏳ base vs LoRA vs QLoRA side by side + adapter norms
│   └── 08_master_notebook.ipynb        ⏳ runs everything: reproduction · new dataset/ablations · debugging
└── results/                  small result files (metrics JSON, summary CSVs, figures)
```
✅ = done · ⏳ = in progress

Large files (adapters, checkpoints, prediction CSVs) are kept on Google Drive, not in Git:
```
MyDrive/cs417_g11_qlora/
├── data/          train/val/test/rating10 .jsonl + data_stats.json
├── adapters/      saved LoRA / QLoRA adapters
├── checkpoints/   training checkpoints (for resuming after a disconnect)
├── results/       metrics, predictions, generations, figures
└── logs/
```

## 5. How to run (Google Colab, free tier)
1. Open a notebook in Colab: File → Open notebook → GitHub tab → paste this repository's URL.
2. **Runtime → Change runtime type → T4 GPU.**
3. Run the cells top to bottom. Cell 1 of every notebook mounts Google Drive and clones or pulls this repository. Cell 2 installs `requirements.txt`.
4. Run the notebooks in order: `00 → 01 → 02 → 03 → 04 → 05 → 06 → 07`, or `08_master_notebook` for everything.

The red pip message `cudf-cu13 … requires pyarrow<24` is harmless. We don't use cudf (see `bug_diary.md`, entry 1).

**Disconnects:** every script saves its outputs to Drive and skips work that is already done. After a disconnect, re-run Cell 1 and then the cell that was interrupted.

### Command-line use
```bash
# prepare data (skips if already done; --force to rebuild)
python src/data.py --data_dir <drive>/data --seed 42 --n_train 500 --n_val 100 --n_test 400

# evaluate the untrained model, 16-bit and 4-bit
python src/eval.py --tag baseline_fp16 --base fp16 --data_dir <drive>/data --out_dir <drive>/results
python src/eval.py --tag baseline_nf4  --base nf4  --data_dir <drive>/data --out_dir <drive>/results

# evaluate a trained adapter (after notebooks 02/03)
python src/eval.py --tag qlora_r16 --base nf4 --adapter <drive>/adapters/qlora_r16 --data_dir <drive>/data --out_dir <drive>/results
```
Useful `eval.py` flags:
- `--limit N`: quick test or fallback on fewer questions
- `--batch_size 4`: if memory is tight
- `--no_double_quant`: turn double quantization off
- `--base fp4`: use FP4 instead of NF4
- `--force`: re-run a finished tag

## 6. Results
> All numbers come from our own runs on a Colab T4. Cells marked `TBD` are filled in when the run is finished.

**Main comparison** (400 test questions):

| Model | Accuracy (95% CI) | Macro-F1 | Peak GPU memory, training (GB) | Training time (min) | Adapter size (MB) |
|---|---|---|---|---|---|
| Majority class ("yes") | 0.5525 | 0.2373 | – | – | – |
| Baseline fp16 (no training) | TBD | TBD | – | – | – |
| Baseline NF4 (no training) | TBD | TBD | – | – | – |
| LoRA 16-bit | TBD | TBD | TBD | TBD | TBD |
| QLoRA 4-bit | TBD | TBD | TBD | TBD | TBD |

**GPU memory after loading the base model** (from `results/smoke_test_4bit.json` and `*_metrics.json`):

| Base weights | Memory after load (GB) |
|---|---|
| fp16 | TBD |
| NF4 + double quant | 1.074 (smoke test) |

**Group ratings** (10 questions, 3 raters, blind, scored 1–5):

| Model | Correctness | Relevance | Clarity | Overall |
|---|---|---|---|---|
| Before (baseline) | TBD | TBD | TBD | TBD |
| LoRA 16-bit | TBD | TBD | TBD | TBD |
| QLoRA 4-bit | TBD | TBD | TBD | TBD |

## 7. Ablations
Each ablation is run on the QLoRA setup, changing one setting at a time (notebook 04):

| Ablation | Setting | Accuracy | Macro-F1 | Peak memory (GB) | Adapter (MB) |
|---|---|---|---|---|---|
| (a) LoRA placement | all linear layers (default) | TBD | TBD | TBD | TBD |
| | q_proj, v_proj only | TBD | TBD | TBD | TBD |
| (b) Rank r | 4 | TBD | TBD | TBD | TBD |
| | 16 (default) | TBD | TBD | TBD | TBD |
| | 64 | TBD | TBD | TBD | TBD |
| (c) 4-bit data type | NF4 (default) | TBD | TBD | TBD | TBD |
| | FP4 | TBD | TBD | TBD | TBD |
| (d) Double quantization | on (default) | TBD | TBD | TBD | TBD |
| | off | TBD | TBD | TBD | TBD |

## 8. Communication-cost study
In a federated-style setting, each client sends its update to a server every round. We compare the bytes sent per round for the full model and for the adapter alone:

`bytes per round = number of clients × payload size`, and `saving % = (full − adapter) / full × 100`

| Payload | Size (MB) | Bytes per round (TBD clients) | Saving vs full model |
|---|---|---|---|
| Full model (fp16) | TBD | TBD | – |
| LoRA adapter | TBD | TBD | TBD |
| QLoRA adapter | TBD | TBD | TBD |

> Sending fewer bytes is **not** a privacy guarantee. Adapters are trained on the data and can still leak information about it.

## 9. Reproducibility
**Environment of our runs** (`results/env_versions.json`):

| | Version |
|---|---|
| GPU | Tesla T4 (15 GB, compute capability 7.5) |
| Python | 3.13.16 |
| PyTorch | 2.14.1 + CUDA 13.0 (Colab preinstalled) |
| transformers | 5.23.0 |
| peft | 0.21.3 |
| bitsandbytes | 0.50.2 |
| accelerate | 1.16.0 |
| datasets | 5.2.0 |

- **Fixed seed 42** for the data split. Fixed seeds for training and the bootstrap.
- **Greedy decoding** for all generated answers.
- Every `*_metrics.json` stores the **exact command** that produced it.
- `results/summary_metrics.csv` has one row per run, so the whole results table can be rebuilt from it.

## 10. Limitations
- **Small test set.** 400 test questions give wide confidence intervals, so small differences between LoRA and QLoRA may not be meaningful.
- **Small human evaluation.** Ratings cover only 10 questions from 3 raters who are not medical experts.
- **Label imbalance.** "maybe" is rare (11% of the data), so macro-F1 is sensitive to a few examples.
- **One setting only.** We tested one model size, one GPU type (T4) and fp16 compute instead of bf16, so the results may not transfer to larger models or other hardware.
- **Truncated abstracts.** Long abstracts were cut to their last 384 tokens, so some information was dropped.
- **Communication cost is estimated** from file sizes. No real network or federated training was run.

## 11. Team and contributions
| Member | Main responsibilities | Paper |
|---|---|---|
| Muhammad Umar Malik | TBD | QLoRA (implement) |
| Fatima Raza | TBD | QLoRA (implement) |
| Ahmed Yar | TBD | LoRA (present) |

Every member has commits in this repository and can explain the whole project. See the Git history.


## 12. References
1. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. **QLoRA: Efficient Finetuning of Quantized LLMs.** NeurIPS 2023.
2. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. **LoRA: Low-Rank Adaptation of Large Language Models.** ICLR 2022.
3. Q. Jin, B. Dhingra, Z. Liu, W. Cohen, X. Lu. **PubMedQA: A Dataset for Biomedical Research Question Answering.** EMNLP-IJCNLP 2019.
4. Qwen Team. **Qwen2.5 Technical Report.** arXiv:2412.15115, 2024.
5. Hugging Face libraries: Transformers, PEFT, Datasets, Accelerate; and bitsandbytes (T. Dettmers et al.).
