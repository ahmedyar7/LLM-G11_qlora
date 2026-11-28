"""
src/train.py - CS417 G11: LoRA (16-bit base) and QLoRA (4-bit base) fine-tuning on PubMedQA.

ONE script for both experiments, so the only thing that changes between them is --base:
    LoRA  (notebook 02): python src/train.py --tag lora_fp16 --base fp16 ...
    QLoRA (notebook 03): python src/train.py --tag qlora_nf4 --base nf4 ...
Every hyperparameter is a default below. Do not pass different values in the two notebooks.

Training target = answer tokens only:  "{label}\nExplanation: {long_answer}<|im_end|>"
The prompt is built with data.prompt_text(), the exact string eval.py scores, so the
first token the model learns to produce is the same token eval.py reads.

Outputs
    <adapter_root>/<tag>/                   adapter_config.json + adapter_model.safetensors
    <out_dir>/<tag>_train_metrics.json      memory, time, params, sizes, losses
    <out_dir>/<tag>_train_log.json          Trainer log history (loss curve)
    <out_dir>/train_summary.csv             one row per tag (replaced on re-run)
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DEFAULT_MAX_CONTEXT_TOKENS, MODEL_ID, answer_text, prompt_text, read_jsonl  # noqa: E402

ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GB = 1024 ** 3  # same unit as eval.py (2.875 "GB" for the fp16 model = 3.09e9 bytes)
ANSWER_END = "<|im_end|>"  # Qwen chat turn terminator = the model's EOS


# ----------------------------------------------------------------------------- data
def encode(rec, tok, max_ctx, max_len):
    """Prompt tokens are masked (-100); only answer tokens contribute to the loss."""
    p_ids = tok(prompt_text(tok, rec, max_context_tokens=max_ctx), add_special_tokens=False)["input_ids"]
    a_ids = tok(answer_text(rec) + ANSWER_END, add_special_tokens=False)["input_ids"]
    a_ids = a_ids[: max(1, max_len - len(p_ids))]  # truncate the explanation tail, never the label
    return {"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids}


class ListDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class PadCollator:
    """Right-pads a batch; padded positions get attention 0 and label -100."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            labels[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": att}


# ----------------------------------------------------------------------------- model
def load_base(base, double_quant):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kw = dict(dtype=torch.float16, device_map={"": 0})  # T4 has no bf16 -> fp16 everywhere
    if base in ("nf4", "fp4"):
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=base,
            bnb_4bit_use_double_quant=double_quant,
            bnb_4bit_compute_dtype=torch.float16,
        )
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, **kw)


def add_lora(model, args, is_4bit):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model.config.use_cache = False  # incompatible with gradient checkpointing
    ckpt_kw = {"use_reentrant": False}
    if is_4bit:
        # Standard QLoRA recipe: up-casts the non-quantized layers (embeddings, norms) to fp32
        # and enables gradient checkpointing. Its memory cost is recorded as mem_after_peft_gb.
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.grad_ckpt, gradient_checkpointing_kwargs=ckpt_kw)
    elif args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=ckpt_kw)
        model.enable_input_require_grads()

    cfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
                     target_modules=args.target_modules, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    # fp16 mixed precision cannot unscale fp16 gradients -> trainable (LoRA) weights must be fp32.
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return model


# ----------------------------------------------------------------------------- helpers
def dir_bytes(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def full_model_bytes():
    """Size of the base model's weights file, read from the local HF cache (no network)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(MODEL_ID, "model.safetensors")
        return os.path.getsize(p) if isinstance(p, str) and os.path.exists(p) else None
    except Exception:
        return None


def upsert_csv(path, row):
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("tag") != row["tag"]]
    rows.append({k: row[k] for k in row})
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def versions():
    out = {"torch": torch.__version__}
    for name in ["transformers", "peft", "bitsandbytes", "accelerate"]:
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="LoRA / QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on PubMedQA")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default="fp16", choices=["fp16", "nf4", "fp4"])
    ap.add_argument("--no_double_quant", action="store_true", help="4-bit only")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--adapter_root", required=True, help="adapter is saved to <adapter_root>/<tag>")
    ap.add_argument("--out_dir", required=True)
    # shared hyperparameters (keep identical for LoRA and QLoRA)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--max_grad_norm", type=float, default=0.3)  # QLoRA paper value
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--target_modules", nargs="+", default=ALL_LINEAR)
    ap.add_argument("--max_context_tokens", type=int, default=DEFAULT_MAX_CONTEXT_TOKENS)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--optim", default="auto",
                    help="auto = adamw_torch for fp16, paged_adamw_32bit for 4-bit (QLoRA paper)")
    ap.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    # debug controls
    ap.add_argument("--limit", type=int, default=0, help="use only the first N train/val rows")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after N optimizer steps")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "No GPU! Runtime > Change runtime type > T4 GPU"
    is_4bit = args.base in ("nf4", "fp4")
    double_quant = is_4bit and not args.no_double_quant
    optim = args.optim if args.optim != "auto" else ("paged_adamw_32bit" if is_4bit else "adamw_torch")

    adapter_dir = os.path.join(args.adapter_root, args.tag)
    os.makedirs(args.out_dir, exist_ok=True)
    metrics_path = os.path.join(args.out_dir, f"{args.tag}_train_metrics.json")
    log_path = os.path.join(args.out_dir, f"{args.tag}_train_log.json")
    if (os.path.exists(metrics_path) and os.path.exists(os.path.join(adapter_dir, "adapter_config.json"))
            and not args.force):
        print(f"{args.tag}: already trained ({metrics_path}). Pass --force to retrain.")
        print(open(metrics_path).read())
        return

    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed
    set_seed(args.seed)

    # ---- data
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_recs = read_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    val_recs = read_jsonl(os.path.join(args.data_dir, "val.jsonl"))
    if args.limit:
        train_recs, val_recs = train_recs[: args.limit], val_recs[: args.limit]
    train_rows = [encode(r, tok, args.max_context_tokens, args.max_len) for r in train_recs]
    val_rows = [encode(r, tok, args.max_context_tokens, args.max_len) for r in val_recs]
    lens = [len(r["input_ids"]) for r in train_rows]
    ans_lens = [sum(1 for t in r["labels"] if t != -100) for r in train_rows]
    print(f"train {len(train_rows)} | val {len(val_rows)} | seq len mean {sum(lens) / len(lens):.0f} "
          f"max {max(lens)} | answer tokens mean {sum(ans_lens) / len(ans_lens):.0f}")
    # sanity check: the first trained token must be the label word eval.py reads
    first = train_rows[0]["labels"][[i for i, t in enumerate(train_rows[0]["labels"]) if t != -100][0]]
    print(f"first target token of row 0: {tok.decode([first])!r} (label {train_recs[0]['label']!r})")

    # ---- model
    torch.cuda.reset_peak_memory_stats()
    model = load_base(args.base, double_quant)
    torch.cuda.synchronize()
    mem_after_load = torch.cuda.memory_allocated() / GB
    model = add_lora(model, args, is_4bit)
    torch.cuda.synchronize()
    mem_after_peft = torch.cuda.memory_allocated() / GB
    trainable, total = model.get_nb_trainable_parameters()
    print(f"GPU memory: base loaded {mem_after_load:.3f} GB | with LoRA {mem_after_peft:.3f} GB")
    print(f"trainable params {trainable:,} / {total:,} ({100 * trainable / total:.3f}%) | optimizer {optim}")

    # ---- trainer
    eff_batch = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, len(train_rows) // eff_batch)
    total_steps = args.max_steps or math.ceil(steps_per_epoch * args.epochs)
    targs = TrainingArguments(
        output_dir=f"/content/tmp_trainer/{args.tag}",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps else -1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(args.warmup_ratio * total_steps)),
        weight_decay=0.0,
        max_grad_norm=args.max_grad_norm,
        optim=optim,
        fp16=True,
        gradient_checkpointing=False,  # already enabled above with use_reentrant=False
        logging_steps=5 if not args.max_steps else 1,
        eval_strategy="no" if args.max_steps else "epoch",
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ListDataset(train_rows),
                      eval_dataset=ListDataset(val_rows), data_collator=PadCollator(tok.pad_token_id))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    train_out = trainer.train()
    torch.cuda.synchronize()
    train_time = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / GB
    peak_reserved = torch.cuda.max_memory_reserved() / GB

    final_eval = trainer.evaluate()  # after the peak measurement, so it does not affect it
    model.save_pretrained(adapter_dir)  # adapter only (no tokenizer) -> folder size = adapter size

    # ---- record
    log = trainer.state.log_history
    json.dump(log, open(log_path, "w"), indent=1)
    train_losses = [e["loss"] for e in log if "loss" in e]
    val_by_epoch = [{"epoch": round(e["epoch"], 2), "eval_loss": round(e["eval_loss"], 4)}
                    for e in log if "eval_loss" in e]
    adapter_file = os.path.join(adapter_dir, "adapter_model.safetensors")
    adapter_bytes = os.path.getsize(adapter_file) if os.path.exists(adapter_file) else dir_bytes(adapter_dir)
    full_bytes = full_model_bytes()
    steps = trainer.state.global_step

    m = {
        "tag": args.tag, "base": args.base, "double_quant": double_quant, "optim": optim,
        "gpu": torch.cuda.get_device_name(0), "compute_dtype": "fp16",
        "lora_r": args.r, "lora_alpha": args.alpha, "lora_dropout": args.dropout,
        "target_modules": " ".join(args.target_modules),
        "trainable_params": trainable, "total_params": total,
        "trainable_pct": round(100 * trainable / total, 4),
        "n_train": len(train_rows), "n_val": len(val_rows), "epochs": args.epochs, "steps": steps,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "effective_batch": eff_batch,
        "lr": args.lr, "max_len": args.max_len, "grad_ckpt": args.grad_ckpt,
        "mem_after_load_gb": round(mem_after_load, 3),
        "mem_after_peft_gb": round(mem_after_peft, 3),
        "peak_train_alloc_gb": round(peak_alloc, 3),
        "peak_train_reserved_gb": round(peak_reserved, 3),
        "train_time_s": round(train_time, 1),
        "train_time_min": round(train_time / 60, 2),
        "sec_per_step": round(train_time / max(1, steps), 2),
        "train_loss_mean": round(train_out.training_loss, 4),
        "train_loss_last_logged": round(train_losses[-1], 4) if train_losses else None,
        "val_loss_final": round(final_eval["eval_loss"], 4),
        "val_loss_by_epoch": val_by_epoch,
        "adapter_bytes": adapter_bytes,
        "adapter_mb": round(adapter_bytes / 1024 ** 2, 2),
        "full_model_bytes": full_bytes,
        "storage_reduction_pct": round(100 * (full_bytes - adapter_bytes) / full_bytes, 3) if full_bytes else None,
        "seed": args.seed, "versions": versions(),
    }
    json.dump(m, open(metrics_path, "w"), indent=2)
    flat = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in m.items()}
    upsert_csv(os.path.join(args.out_dir, "train_summary.csv"), flat)
    print(json.dumps({k: m[k] for k in ["tag", "steps", "train_time_min", "mem_after_load_gb",
                                        "peak_train_alloc_gb", "peak_train_reserved_gb",
                                        "val_loss_final", "adapter_mb"]}, indent=2))
    print(f"Adapter saved to {adapter_dir}")


if __name__ == "__main__":
    main()
