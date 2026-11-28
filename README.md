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
12. [Trained model adapters](#12-trained-model-adapters)
13. [Live Interaction Demo](#13-Demo-Features)
14. [AI Tools Usage and Disclosure](#14-AI-Tools-Usage-and-Disclosure)
15. [References](#15-references)

---

## 1. Research questions
- **RQ1 (memory):** How much less GPU memory does 4-bit QLoRA need than 16-bit LoRA on a free Colab T4?
- **RQ2 (quality):** Does QLoRA reach the same accuracy as LoRA on PubMedQA?
- **RQ3 (cost):** How do training time and adapter file size compare?
- **RQ4 (design choices):** How does training precision interact with inference precision? Additional rank, placement and quantization ablations are future work.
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

During computation the 4-bit weights are dequantized to fp16, and gradients propagate through the frozen base computations to the trainable LoRA adapters; only adapter parameters are updated.

**Our setup.** Differences from the paper are written in **bold**:
- Base model: `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0, no access approval needed).
- Compute dtype: **fp16**. The paper uses bf16, but the T4 has no native bf16.
- Training loss is on the answer tokens only; the prompt tokens are masked.
- **Evaluation by label likelihood.** We read the probability of the first answer token, with P(yes)+P(Yes), P(no)+P(No) and P(maybe)+P(Maybe), and predict the highest. Every model is scored the same way, however it phrases the rest of the answer.
- Metrics: accuracy, macro-F1, per-class recall, a confusion matrix, and 95% bootstrap confidence intervals (1000 resamples).
- **Fair memory measurement:** every training and evaluation job runs as a **separate Python process**, so `torch.cuda.max_memory_allocated()` is never polluted by an earlier run.
- Hugging Face PEFT + bitsandbytes is used for both arms. Unsloth is not used in the main comparison, because its custom kernels would mix "4-bit" and "Unsloth" effects and it does not expose FP4 or double-quantization switches.

**Training configuration (both arms):**

| Setting | Value |
|---|---|
| Rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trainable parameters | 18,464,768 (1.182%) |
| Epochs / optimizer steps | 3 / 96 |
| Batch size / gradient accumulation | 4 / 4 (effective batch 16) |
| Learning rate | 2e-4 |
| Maximum sequence length | 768 |
| Gradient checkpointing | Enabled |
| Adapter parameter dtype | fp32 |
| Optimizers | adamw_torch (LoRA), paged_adamw_32bit (QLoRA) |

## 4. Repository structure
```
├── README.md
├── requirements.txt
├── bug_diary.md
├── src/                  data preparation, evaluation and training code
├── notebooks/            setup, baselines, LoRA, QLoRA, cross-check and analysis
└── results/
    ├── comparison.md
    ├── summary_metrics.csv
    ├── train_summary.csv
    ├── env_versions.json
    ├── figures/
    ├── human_eval/
    └── other metrics, predictions, logs and comparison tables
```

Final adapters and training checkpoints are stored on Google Drive. Public adapter download links are in Section 12. The Colab working directory is:

```
MyDrive/cs417_g11_qlora/
├── data/
├── adapters/
├── checkpoints/
├── results/
└── logs/
```

## 5. How to run (Google Colab, free tier)
1. Open a notebook in Colab: File → Open notebook → GitHub tab → paste this repository's URL.
2. **Runtime → Change runtime type → T4 GPU.**
3. Run the cells top to bottom. Cell 1 of every notebook mounts Google Drive and clones or pulls this repository. Cell 2 installs `requirements.txt`.
4. Run the completed notebooks in numerical order: `00 → 01 → 02 → 03 → 04 → 05`. Additional notebooks are optional future work.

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
python src/eval.py --tag qlora_nf4 --base nf4 --adapter <drive>/adapters/qlora_nf4 --data_dir <drive>/data --out_dir <drive>/results
```
Useful `eval.py` flags:
- `--limit N`: quick test or fallback on fewer questions
- `--batch_size 4`: if memory is tight
- `--no_double_quant`: turn double quantization off
- `--base fp4`: use FP4 instead of NF4
- `--force`: re-run a finished tag

## 6. Results

All results below are from our recorded Colab T4 experiments on 400 held-out PubMedQA questions. Memory and storage values use binary units (GiB and MiB), corresponding to the GB and MB labels in the exported results.

### Automatic evaluation

| Model | Accuracy (95% bootstrap CI) | Macro-F1 |
|---|---:|---:|
| Majority class (always yes) | 55.25% | 0.2373 |
| Original fp16 | 55.50% (50.50–60.50%) | 0.2429 |
| Original NF4 | 56.25% (51.50–61.25%) | 0.2686 |
| LoRA 16-bit | **73.00%** (68.50–77.25%) | **0.5094** |
| QLoRA 4-bit | 70.25% (65.50–74.50%) | 0.4892 |

![Accuracy comparison](results/figures/accuracy_comparison.png)

LoRA and QLoRA improved accuracy over the original fp16 baseline by 17.50 and 14.75 percentage points respectively. QLoRA scored 2.75 percentage points below LoRA. The paired McNemar test returned p = 0.0708; this does not establish equivalence or a statistically significant difference at the 5% level. Both trained models had zero recall for the minority `maybe` class.

### Training and memory cost

| Metric | LoRA | QLoRA | QLoRA change |
|---|---:|---:|---:|
| Base model loaded (GiB) | 2.875 | 1.074 | −62.6% |
| Before training, with adapter (GiB) | 2.944 | 1.578 | −46.4% |
| Peak allocated training memory (GiB) | 7.545 | 6.722 | −10.9% |
| Peak reserved training memory (GiB) | 14.107 | 13.365 | −5.3% |
| Training time (min) | 11.49 | 14.82 | +29.0% |
| Final validation loss | 1.7108 | 1.7420 | +1.8% |
| Adapter size (MiB) | 70.49 | 70.49 | 0% |

![Memory comparison](results/figures/memory_lora_vs_qlora.png)

![Training cost](results/figures/training_cost_comparison.png)

![Training and validation loss](results/figures/loss_lora_vs_qlora.png)

QLoRA substantially reduced base-model memory, but the peak training saving was smaller because training also requires activations, gradients and optimizer state. Quantization did not reduce the saved adapter size, since both adapters have the same architecture and fp32 dtype. Validation loss increased after epoch 1 in both runs, suggesting possible overfitting.

### Human evaluation

Ten held-out questions were rated blindly by three group members on a 1–5 scale.

| Model | Correctness | Relevance | Factual accuracy | Clarity/usefulness | Overall |
|---|---:|---:|---:|---:|---:|
| Original fp16 | 2.900 | 4.733 | 3.667 | 3.967 | 3.817 |
| LoRA | 3.667 | 4.300 | 3.867 | 3.967 | 3.950 |
| QLoRA | 3.700 | 4.433 | 3.667 | 4.033 | 3.958 |

![Human evaluation](results/figures/human_scores.png)

Weighted inter-rater kappa ranged from 0.611 to 0.861. Both fine-tuned models improved mean correctness and overall ratings, although the small evaluation cannot establish clinical reliability.

See [comparison.md](results/comparison.md), [quality metrics](results/table_quality_all.csv), [training costs](results/table_cost_lora_vs_qlora.csv), and [human scores](results/human_scores.csv) for the underlying results.

## 7. Ablations and precision cross-check

### Completed 2 × 2 cross-check

| Adapter training precision | Tested on fp16 | Tested on NF4 |
|---|---:|---:|
| LoRA (fp16) | **73.00%** | 69.50% |
| QLoRA (NF4) | 69.25% | **70.25%** |

Both adapters performed better when evaluated with their original training precision. This cross-check helps distinguish training-time quantization from inference-time quantization. See [cross-check results](results/table_2x2_train_vs_test_precision.csv).

### Additional ablations (not reported as completed)

- LoRA placement: all linear layers versus q_proj and v_proj only.
- Rank: 4, 16 and 64.
- Quantization type: NF4 versus FP4.
- Double quantization: enabled versus disabled.

No numerical results are claimed for these additional experiments.

## 8. Communication-cost study

This is a calculated federated-style communication estimate, not an implemented federated learning system. For five clients and ten rounds, assuming one download and one upload per client per round:

`bytes per round = 2 × number of clients × payload bytes`

| Payload | Size (MiB) | Per round (MiB) | Ten rounds (GiB) | Saving |
|---|---:|---:|---:|---:|
| Full fp16 model | 2944.44 | 29444.4 | 287.54 | — |
| LoRA adapter (fp32) | 70.49 | 704.9 | 6.88 | 97.61% |
| QLoRA adapter (fp32) | 70.49 | 704.9 | 6.88 | 97.61% |
| Either adapter cast to fp16 (estimated) | 35.22 | 352.2 | 3.44 | 98.80% |

![Communication comparison](results/figures/communication_comparison.png)

Source: [storage measurements](results/storage.csv) and [communication estimates](results/communication.csv). Sending fewer bytes is not a privacy guarantee; adapters can still leak training information.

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
- **Minority-class performance.** Both trained models had zero recall for the `maybe` class.
- **Incomplete additional ablations.** Rank, placement, FP4 and double-quantization sweeps are not reported as completed.
- **Communication cost is estimated** from file sizes. No real network or federated training was run.

## 11. Team and Contributions

| Member | Assigned Responsibilities |
|---|---|
| Muhammad Umar Malik | QLoRA research and implementation, model fine-tuning, training environment setup, GitHub repository management and interactive demo development. |
| Ahmed Yar | LoRA research and implementation review, baseline evaluation, model performance comparison, GPU memory benchmarking and communication-cost analysis. |
| Fatima Raza | Dataset preparation and analysis, human evaluation, results visualization, literature review, project documentation and report preparation. |

All three members are jointly responsible for reviewing the experimental findings, preparing the presentation and understanding the overall project methodology.


## 12. Trained model adapters

The trained PEFT adapters allow inference without repeating fine-tuning. Each folder contains `adapter_config.json`, `adapter_model.safetensors` and `README.md`.

| Model | Adapter size | Download |
|---|---:|---|
| LoRA (16-bit) | 70.49 MiB | [Google Drive](https://drive.google.com/drive/folders/1KTiqoZ2TN7bLBX8dovhiGn3FDGoSQH7A) |
| QLoRA (4-bit NF4) | 70.49 MiB | [Google Drive](https://drive.google.com/drive/folders/18HvxpO7lxLv7ksPticQY7vBR4d86_R-L) |

Both require the original `Qwen/Qwen2.5-1.5B-Instruct` base model. For the main comparison, load the LoRA adapter with an fp16 base and the QLoRA adapter with an NF4 base using double quantization and fp16 compute. Download the entire corresponding adapter folder. If access is restricted, request access from the repository maintainers.

## Live Interactive Demo

The MedTune-Bench application is deployed on Hugging Face Spaces, allowing users to compare the baseline, LoRA-trained and QLoRA-trained models on medical research questions.

- [Launch Live Demo](https://huggingface.co/spaces/Umar-Malik-2006/MedTune-Bench)
- [LoRA Trained Adapter](https://huggingface.co/Umar-Malik-2006/medtune-lora-fp16)
- [QLoRA Trained Adapter](https://huggingface.co/Umar-Malik-2006/medtune-qlora-nf4)

### 13. Demo Features

- Side-by-side model comparison
- Yes/No/Maybe predictions
- Generated explanations
- Live inference time measurements
- Experimental results and performance comparison

**Deployment Note:** The live application uses FP32 CPU inference on free Hugging Face hosting. The original LoRA and QLoRA training experiments were conducted on a Google Colab T4 GPU.

This application is intended for academic research and demonstration purposes only.

## 14. AI Tools Usage and Disclosure

During the development of this project, the following AI tools were used:

- **Claude (Anthropic):** Assistance with project planning, research paper interpretation, code generation, experimental methodology, debugging and results analysis.
- **ChatGPT (OpenAI):** Assistance with technical explanations, implementation guidance, code review, debugging, Hugging Face deployment, GitHub repository organization and documentation.

These tools were used as development and learning assistants. The reported experimental results were obtained from actual model training and evaluation runs on Google Colab, rather than generated by AI tools.

The group acknowledges the use of AI-assisted code and documentation and takes responsibility for understanding, reviewing and explaining the submitted implementation and experimental findings.

## 15. References
1. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. **QLoRA: Efficient Finetuning of Quantized LLMs.** NeurIPS 2023.
2. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen. **LoRA: Low-Rank Adaptation of Large Language Models.** ICLR 2022.
3. Q. Jin, B. Dhingra, Z. Liu, W. Cohen, X. Lu. **PubMedQA: A Dataset for Biomedical Research Question Answering.** EMNLP-IJCNLP 2019.
4. Qwen Team. **Qwen2.5 Technical Report.** arXiv:2412.15115, 2024.
5. Hugging Face libraries: Transformers, PEFT, Datasets, Accelerate; and bitsandbytes (T. Dettmers et al.).
