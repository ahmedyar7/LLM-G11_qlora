# Repository Study: LLM-G11_qlora (MedTune-Bench)

A complete study of this repository: what it is, how it is built, how the pipeline runs, what the results show, and where it falls short. Every number below comes from the files in `results/`. A companion website that presents the same material lives in [`website/`](website/index.html).

---

## 1. Summary

**MedTune-Bench** is the CS417 (Large Language Models, Fall 2026) project of Group G11. It asks one controlled question:

> If we fine-tune the same model with the same adapters, data and hyperparameters, what changes when the frozen base weights are stored in **4-bit NF4 (QLoRA)** instead of **fp16 (LoRA)**?

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Task | PubMedQA `pqa_labeled`, 3-class (yes / no / maybe) |
| Hardware | One free Google Colab NVIDIA Tesla T4 (15 GB) |
| Implemented paper | QLoRA (Dettmers et al., NeurIPS 2023) |
| Presented paper | LoRA (Hu et al., ICLR 2022) |
| Stack | Hugging Face Transformers 5.23, PEFT 0.21, bitsandbytes 0.50, Accelerate 1.16, Datasets 5.2 |

**Headline result:** QLoRA reduces base-model GPU memory by **62.6%** (2.875 → 1.074 GiB), trains **29% slower** (11.49 → 14.82 min), and scores **2.75 pp lower** in accuracy (73.00% → 70.25%). The accuracy gap is **not statistically significant** (paired McNemar p = 0.0708).

---

## 2. Repository layout

```
LLM-G11_qlora/
├── README.md                 # full project write-up (main documentation)
├── STUDY.md                  # this study
├── LLM_SEM_Report.pdf        # semester report (PDF)
├── bug_diary.md              # Hugging Face deployment problems and fixes
├── requirements.txt          # pinned HF stack; PyTorch comes from Colab
├── src/
│   ├── data.py   (240 lines) # download, stratified split, truncation, prompts
│   ├── train.py  (328 lines) # LoRA / QLoRA fine-tuning
│   └── eval.py   (271 lines) # label-likelihood scoring, metrics, bootstrap CIs
├── notebooks/                # 00–07 Colab pipeline (thin wrappers around src/)
├── results/                  # metrics JSON, prediction CSVs, tables, figures, human eval
└── website/                  # static site describing the project
```

Model weights, checkpoints and data are **not** committed; during runs they go to `MyDrive/cs417_g11_qlora/{data,adapters,checkpoints,results,logs}`.

---

## 3. Source code

The three scripts in `src/` hold all logic. The notebooks call them with `!python src/...` so that each run is a **separate Python process** — this is the design choice that keeps `torch.cuda.max_memory_allocated()` honest between runs.

### 3.1 `src/data.py` — data preparation

- Loads `qiaojin/PubMedQA` / `pqa_labeled` (1,000 expert-labelled questions).
- Flattens each row into a record: question, joined abstract sections, label, `long_answer`.
- `stratified_split()` makes a 500 / 100 / 400 train / val / test split by label with seed 42.
- `pick_rating_items()` picks a 10-question test subset (5 yes / 3 no / 2 maybe) for human rating.
- `build_messages()` / `prompt_text()` build Qwen chat-template prompts and keep only the **last 384 tokens** of each abstract (the RESULTS section matters most). 114 of 500 training abstracts were truncated.
- Writes `train.jsonl`, `val.jsonl`, `test.jsonl`, `rating10.jsonl` and `data_stats.json`. Skips if outputs exist unless `--force`.

### 3.2 `src/train.py` — fine-tuning

- `load_base(base, double_quant)` loads the model in fp16, or in 4-bit (`nf4` / `fp4`) through `BitsAndBytesConfig` with fp16 compute and optional double quantization.
- `add_lora()` attaches LoRA (r 16, alpha 32, dropout 0.05) to all seven linear projections; for 4-bit bases it first calls `prepare_model_for_kbit_training`.
- `encode()` masks the loss so only the answer tokens are learned.
- Records memory at three points (base loaded, adapter attached, peak during training), wall time, seconds per step, validation loss, adapter file size and storage saving versus the full model.
- Upserts a row into `train_summary.csv` and writes `<tag>_train_metrics.json` / `<tag>_train_log.json`. Idempotent unless `--force`.

### 3.3 `src/eval.py` — evaluation

- **Label-likelihood scoring:** for the first answer token, sums P(yes)+P(Yes), P(no)+P(No), P(maybe)+P(Maybe) and predicts the largest. Every model is scored the same way regardless of what it would generate afterwards.
- Computes accuracy, macro-F1, per-class precision/recall, confusion matrix and **1,000-resample bootstrap 95% CIs**.
- Generates greedy free-text answers for the rating subset.
- Records load time, scoring time and GPU memory, plus the exact command line, into `<tag>_metrics.json`; upserts `summary_metrics.csv`.

### 3.4 Shared flags

| Flag | Scripts | Purpose |
|---|---|---|
| `--base {fp16,nf4,fp4}` | train, eval | Precision of the frozen base |
| `--no_double_quant` | train, eval | Disable double quantization |
| `--limit N` | train, eval | Quick test on N examples |
| `--force` | all | Re-run even if results exist |
| `--r`, `--alpha`, `--target_modules` | train | LoRA rank, scale, placement |
| `--max_steps N` | train | Smoke-test cap |

---

## 4. Notebook pipeline

| # | Notebook | Role | Executed outputs committed |
|---|---|---|---|
| 00 | `00_setup_data.ipynb` | Environment check, version capture, data prep | Yes |
| 01 | `01_baseline_eval.ipynb` | Untrained model in fp16 and NF4 | Yes |
| 02 | `02_lora_16bit.ipynb` | LoRA training + evaluation | Yes |
| 03 | `03_qlora_4bit.ipynb` | QLoRA training + evaluation | Yes |
| 04 | `04_crosscheck_and_rating_sheet.ipynb` | 2×2 precision cross-check, blind rating sheet | Yes |
| 05 | `05_results_analysis.ipynb` | Tables, figures, statistics | Yes |
| 06 | `06_huggingface_deployment .ipynb` | Push adapters, build Gradio Space | No (optional) |
| 07 | `07_ablations.ipynb` | Rank / placement / NF4-vs-FP4 / double-quant sweeps | No (not run) |

Every notebook starts with the same two cells: mount Drive and clone/pull the repo, then install `requirements.txt`. Because every script is idempotent, a Colab disconnect only costs the interrupted step.

---

## 5. Experimental design

### 5.1 Dataset split

| Split | yes | no | maybe | Total |
|---|---:|---:|---:|---:|
| train | 276 | 169 | 55 | 500 |
| val | 55 | 34 | 11 | 100 |
| test | 221 | 135 | 44 | 400 |
| rating10 | 5 | 3 | 2 | 10 |

Majority-class ("always yes") test accuracy is **55.25%**, macro-F1 0.2373. Training sequence length: mean 445, p95 545, max 613 tokens.

### 5.2 Training configuration (identical for both methods)

| Setting | Value |
|---|---|
| Rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | q, k, v, o, gate, up, down projections |
| Trainable parameters | 18,464,768 (1.182%) |
| Epochs / optimizer steps | 3 / 96 |
| Batch × grad accumulation | 4 × 4 (effective 16) |
| Learning rate / warmup | 2e-4 / 0.03 |
| Max grad norm | 0.3 |
| Max sequence length | 768 |
| Gradient checkpointing | On |
| Adapter dtype | fp32 |
| Optimizer | `adamw_torch` (LoRA) · `paged_adamw_32bit` (QLoRA) |

The only differences between the arms are base precision (fp16 vs NF4 + double quant) and the paged optimizer, which is part of the QLoRA recipe. Compute dtype is fp16 rather than the paper's bf16 because the T4 lacks native bf16.

---

## 6. Results

### 6.1 Accuracy (n = 400 test questions)

| Model | Accuracy (95% CI) | Macro-F1 |
|---|---:|---:|
| Majority class | 55.25% | 0.2373 |
| Original fp16 | 55.50% (50.50–60.50) | 0.2429 |
| Original NF4 | 56.25% (51.50–61.25) | 0.2686 |
| **LoRA 16-bit** | **73.00%** (68.50–77.25) | **0.5094** |
| **QLoRA 4-bit** | 70.25% (65.50–74.50) | 0.4892 |

The untrained model almost always answers "yes" (398 of 400 predictions in fp16), which is why it sits at the majority baseline.

**Per-class recall (trained models):**

| Model | yes | no | maybe |
|---|---:|---:|---:|
| LoRA | 0.873 | 0.733 | 0.000 |
| QLoRA | 0.842 | 0.704 | 0.000 |

Both trained models **never correctly predict `maybe`** — the main quality weakness of the project.

### 6.2 Paired comparison

| Statistic | Value |
|---|---|
| Questions only LoRA got right | 21 |
| Questions only QLoRA got right | 10 |
| McNemar p | 0.0708 |
| Prediction agreement | 90.75% |
| Accuracy difference (QLoRA − LoRA) | −2.75 pp, 95% CI [−5.5, 0.0] |

Not significant at 5%, but the CI touches zero, so the data neither prove a difference nor prove equivalence.

### 6.3 Memory and cost

| Metric | LoRA | QLoRA | Change |
|---|---:|---:|---:|
| Base model loaded (GiB) | 2.875 | 1.074 | **−62.6%** |
| + adapter, before training (GiB) | 2.944 | 1.578 | −46.4% |
| Peak allocated in training (GiB) | 7.545 | 6.722 | −10.9% |
| Peak reserved in training (GiB) | 14.107 | 13.365 | −5.3% |
| Training overhead (peak − before) (GiB) | 4.601 | 5.144 | +11.8% |
| Training time (min) | 11.49 | 14.82 | +29.0% |
| Seconds per step | 7.18 | 9.26 | +29.0% |
| Final validation loss | 1.7108 | 1.7420 | +1.8% |
| Adapter size (MiB) | 70.49 | 70.49 | 0% |

**Interpretation.** 4-bit storage shrinks the *weights* a lot, but at sequence length ~450 with gradient checkpointing the peak is dominated by activations, gradients and optimizer state, which are not quantized — so the peak saving is only ~11%. The slowdown comes from dequantizing NF4 blocks on every forward and backward pass. Validation loss rises after epoch 1 in both runs, a sign of mild overfitting.

### 6.4 Precision cross-check (2 × 2)

| Adapter trained on | Tested on fp16 | Tested on NF4 |
|---|---:|---:|
| fp16 (LoRA) | **73.00%** | 69.50% |
| NF4 (QLoRA) | 69.25% | **70.25%** |

Each adapter is best at the precision it was trained on; swapping costs 1.0–3.5 pp. The most striking cell: running the LoRA adapter on an NF4 base drops it 3.5 pp (McNemar p = 0.034), whereas training in NF4 and testing in NF4 changes little versus that cell (p = 0.70). In other words, much of the LoRA–QLoRA gap is an **inference-precision** effect, and QLoRA's adapter has learned to compensate for quantization error.

### 6.5 Human evaluation

Three group members blind-rated 10 questions on a 1–5 rubric (`results/human_eval/rubric.txt`).

| Model | Correctness | Relevance | Factual | Clarity | Overall |
|---|---:|---:|---:|---:|---:|
| Original fp16 | 2.900 | 4.733 | 3.667 | 3.967 | 3.817 |
| LoRA | 3.667 | 4.300 | 3.867 | 3.967 | 3.950 |
| QLoRA | 3.700 | 4.433 | 3.667 | 4.033 | 3.958 |

Weighted kappa between rater pairs: 0.611, 0.673 and 0.861 (within-1-point agreement 85–97.5%). Fine-tuning clearly helped correctness; LoRA and QLoRA are indistinguishable at this sample size.

### 6.6 Communication-cost estimate

Calculated, not measured — no federated system was built. For 5 clients × 10 rounds, bytes per round = 2 × clients × payload.

| Payload | Size (MiB) | 10 rounds (GiB) | Saving |
|---|---:|---:|---:|
| Full fp16 model | 2944.44 | 287.54 | — |
| Adapter (fp32) | 70.49 | 6.88 | 97.61% |
| Adapter cast to fp16 (est.) | 35.22 | 3.44 | 98.80% |

---

## 7. Deployment

- Adapters are published on the Hugging Face Hub: `Umar-Malik-2006/medtune-lora-fp16` and `Umar-Malik-2006/medtune-qlora-nf4`.
- A Gradio Space, `Umar-Malik-2006/MedTune-Bench`, compares the original, LoRA and QLoRA models side by side.
- The Space runs **fp32 on CPU**, so its timings and outputs differ from the T4 experiments.
- `bug_diary.md` records four deployment fixes: Python 3.12 pin for Transformers 5.23, importing `spaces` before PyTorch, forcing `torch_device="cpu"` when loading adapters, and reducing max new tokens 96 → 48.

---

## 8. Strengths

1. **Clean control.** One variable changes between arms; Unsloth is deliberately avoided so its kernels do not confound the comparison.
2. **Honest memory measurement.** One process per run; allocated and reserved memory both reported.
3. **Format-independent scoring.** Label likelihood avoids penalising a model for wording.
4. **Proper statistics.** Bootstrap CIs, paired McNemar test and a stated equivalence margin rather than raw accuracy alone.
5. **Reproducibility.** Seed 42 everywhere, pinned versions, exact command stored in each metrics file, idempotent scripts, `summary_metrics.csv` rebuilds every table.
6. **Careful claims.** The README states non-significance, non-equivalence, and that communication savings are not a privacy guarantee.

## 9. Limitations and observations

1. **`maybe` collapse.** Zero recall on 11% of data caps macro-F1 near 0.5. Class weighting or oversampling is the obvious next step.
2. **Small samples.** 400 test items give ±4–5 pp CIs; the human study has 10 items and non-expert raters.
3. **Single setting.** One 1.5B model, one GPU, fp16 compute, short sequences — the memory finding may differ for larger models where weights dominate.
4. **Ablations not run.** Notebook 07 is ready but has no outputs; RQ4 is only partly answered by the 2×2 cross-check.
5. **Truncation.** Last-384-token abstracts drop some context.
6. **Repository hygiene:**
   - `notebooks/06_huggingface_deployment .ipynb` has a trailing space in its filename, which is awkward on the command line.
   - `requirements.txt` says Space requirements are generated "by Notebook 07", but deployment lives in notebook 06.

## 10. Conclusion

The repository is a well-documented, reproducible course project whose central claim is supported by its data: on a free T4, QLoRA cuts base-model memory by about 63%, trains about 29% slower, and costs a small accuracy drop that is not statistically significant. The 2×2 cross-check adds a useful insight — most of the gap is about matching inference precision to training precision. The highest-value follow-ups are fixing the `maybe`-class collapse and running the prepared ablations.

---

*Disclaimer: an academic project. The models are not medical tools and must not be used for any medical decision.*
