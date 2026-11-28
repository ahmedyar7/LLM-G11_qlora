"""
src/eval.py  -  CS417 G11: evaluate a model on PubMedQA (yes / no / maybe)

Used for EVERY model in the project, so all numbers are measured the same way:
    baseline (no adapter), LoRA 16-bit adapter, QLoRA 4-bit adapter, ablation adapters.

How accuracy is measured ("label-likelihood scoring")
----------------------------------------------------
We give the model the prompt and look ONLY at its very first answer token.
For each label we add up the probability of the lowercase and capitalised word
(e.g. "yes" + "Yes"). The label with the highest probability is the prediction.
This never depends on how the model phrases the rest of its answer.

We also GENERATE full answers for the 10 rating questions (for the group's blind rating).

Run it as a separate process, e.g.
    !python src/eval.py --tag baseline_fp16 --base fp16 \
        --data_dir /content/drive/MyDrive/cs417_g11_qlora/data \
        --out_dir  /content/drive/MyDrive/cs417_g11_qlora/results
    !python src/eval.py --tag qlora_r16 --base nf4 --adapter .../adapters/qlora_r16 ...
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import (DEFAULT_MAX_CONTEXT_TOKENS, LABELS, MODEL_ID,  # noqa: E402
                  prompt_text, read_jsonl)


# ---------------------------------------------------------------- metrics (pure python)
def compute_metrics(y_true, y_pred, labels=LABELS):
    """Accuracy, per-class precision/recall/F1, macro-F1 and confusion matrix."""
    n = len(y_true)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / n
    confusion = {t: {p: 0 for p in labels} for t in labels}   # confusion[true][pred]
    for t, p in zip(y_true, y_pred):
        confusion[t][p] += 1
    per_class = {}
    for lab in labels:
        tp = confusion[lab][lab]
        fp = sum(confusion[t][lab] for t in labels if t != lab)
        fn = sum(confusion[lab][p] for p in labels if p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[lab] = {"precision": round(prec, 4), "recall": round(rec, 4),
                          "f1": round(f1, 4), "support": tp + fn}
    macro_f1 = sum(per_class[l]["f1"] for l in labels) / len(labels)
    return {"accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4),
            "per_class": per_class, "confusion_true_by_pred": confusion}


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=0):
    """95% confidence intervals for accuracy and macro-F1 by resampling the test set."""
    rng = random.Random(seed)
    n = len(y_true)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        m = compute_metrics([y_true[i] for i in idx], [y_pred[i] for i in idx])
        accs.append(m["accuracy"])
        f1s.append(m["macro_f1"])
    accs.sort()
    f1s.sort()
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot) - 1
    return {"accuracy_ci95": [accs[lo], accs[hi]], "macro_f1_ci95": [f1s[lo], f1s[hi]]}


def first_word_label(text):
    """Which label (if any) does a generated answer start with?"""
    m = re.match(r"\s*([A-Za-z]+)", text or "")
    word = m.group(1).lower() if m else ""
    return word if word in LABELS else "invalid"


# ---------------------------------------------------------------- model loading
def load_model(base, adapter=None, double_quant=True):
    """base: 'fp16' (16-bit weights) | 'nf4' | 'fp4' (4-bit weights). adapter: folder of a saved LoRA."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"            # left padding: the last position is the real last token
    kwargs = {"dtype": torch.float16, "device_map": {"": 0}}
    if base in ("nf4", "fp4"):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=base,
            bnb_4bit_use_double_quant=double_quant, bnb_4bit_compute_dtype=torch.float16)
    elif base != "fp16":
        raise ValueError(f"unknown base {base!r}")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


def label_token_ids(tok):
    """Token ids of 'yes'/'Yes', 'no'/'No', 'maybe'/'Maybe' (each must be ONE token)."""
    ids = {}
    for lab in LABELS:
        ids[lab] = []
        for variant in (lab, lab.capitalize()):
            t = tok.encode(variant, add_special_tokens=False)
            assert len(t) == 1, f"{variant!r} is {len(t)} tokens - scoring assumes 1"
            ids[lab].append(t[0])
    return ids


# ---------------------------------------------------------------- scoring + generation
def score_records(model, tok, recs, max_ctx, batch_size):
    """Return, for each record, the probability of each label as the first answer word."""
    import torch
    lab_ids = label_token_ids(tok)
    rows = []
    with torch.no_grad():
        for i in range(0, len(recs), batch_size):
            batch = recs[i:i + batch_size]
            enc = tok([prompt_text(tok, r, max_ctx) for r in batch], return_tensors="pt",
                      padding=True, add_special_tokens=False).to("cuda")
            # with left padding we must give correct positions (0,1,2,... starting at the first real token)
            pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            try:
                out = model(**enc, position_ids=pos, logits_to_keep=1)   # only the last position's logits
            except TypeError:
                out = model(**enc, position_ids=pos)                     # older API: all positions
            logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            lab_logp = torch.stack([torch.logsumexp(logp[:, ids], dim=-1) for ids in lab_ids.values()], dim=-1)
            mass = lab_logp.exp().sum(-1)                  # total probability on the 6 label words
            probs = torch.softmax(lab_logp, dim=-1)        # renormalised over yes/no/maybe
            for r, p, m in zip(batch, probs.tolist(), mass.tolist()):
                pred = LABELS[max(range(len(LABELS)), key=lambda k: p[k])]
                rows.append({"id": r["id"], "label": r["label"], "pred": pred,
                             **{f"p_{lab}": round(p[k], 5) for k, lab in enumerate(LABELS)},
                             "label_mass": round(m, 5)})
            print(f"  scored {min(i + batch_size, len(recs))}/{len(recs)}", flush=True)
    return rows


def generate_answers(model, tok, recs, max_ctx, max_new_tokens, batch_size):
    import torch
    outs = []
    with torch.no_grad():
        for i in range(0, len(recs), batch_size):
            batch = recs[i:i + batch_size]
            enc = tok([prompt_text(tok, r, max_ctx) for r in batch], return_tensors="pt",
                      padding=True, add_special_tokens=False).to("cuda")
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            for r, g in zip(batch, gen[:, enc["input_ids"].shape[1]:]):
                text = tok.decode(g, skip_special_tokens=True).strip()
                outs.append({"id": r["id"], "question": r["question"], "label": r["label"],
                             "reference_answer": r["long_answer"], "generated": text,
                             "generated_label": first_word_label(text)})
    return outs


# ---------------------------------------------------------------- summary table
def upsert_summary(summary_path, row):
    """One row per tag in results/summary_metrics.csv (re-running a tag replaces its row)."""
    import pandas as pd
    df = pd.read_csv(summary_path) if os.path.exists(summary_path) else pd.DataFrame()
    if len(df) and "tag" in df:
        df = df[df["tag"] != row["tag"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(summary_path, index=False)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Evaluate a (possibly adapted) Qwen model on PubMedQA")
    ap.add_argument("--tag", required=True, help="name of this run, e.g. baseline_fp16, lora16_r16")
    ap.add_argument("--base", choices=["fp16", "nf4", "fp4"], default="fp16")
    ap.add_argument("--no_double_quant", action="store_true", help="4-bit only: turn double quantization off")
    ap.add_argument("--adapter", default=None, help="folder with a saved LoRA adapter")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="only the first N examples (quick test / fallback)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_context_tokens", type=int, default=DEFAULT_MAX_CONTEXT_TOKENS)
    ap.add_argument("--gen_split", default="rating10", help="split to generate full answers for ('' = none)")
    ap.add_argument("--gen_max_new_tokens", type=int, default=160)
    ap.add_argument("--force", action="store_true", help="re-run even if results exist")
    args = ap.parse_args()

    import pandas as pd
    import torch

    os.makedirs(args.out_dir, exist_ok=True)
    metrics_path = os.path.join(args.out_dir, f"{args.tag}_metrics.json")
    if os.path.exists(metrics_path) and not args.force:
        print(f"{metrics_path} exists - skipping (use --force to re-run).")
        print(open(metrics_path).read())
        return

    torch.manual_seed(0)
    recs = read_jsonl(os.path.join(args.data_dir, f"{args.split}.jsonl"))
    if args.limit:
        recs = recs[: args.limit]

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tok, model = load_model(args.base, args.adapter, double_quant=not args.no_double_quant)
    load_s = time.time() - t0
    mem_load = torch.cuda.memory_allocated() / 1024**3

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rows = score_records(model, tok, recs, args.max_context_tokens, args.batch_size)
    score_s = time.time() - t0
    peak_eval = torch.cuda.max_memory_allocated() / 1024**3
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, f"{args.tag}_{args.split}_predictions.csv"), index=False)

    y_true = [r["label"] for r in rows]
    y_pred = [r["pred"] for r in rows]
    m = compute_metrics(y_true, y_pred)
    m.update(bootstrap_ci(y_true, y_pred))

    gen_info = {}
    if args.gen_split:
        gen_recs = read_jsonl(os.path.join(args.data_dir, f"{args.gen_split}.jsonl"))
        t0 = time.time()
        gens = generate_answers(model, tok, gen_recs, args.max_context_tokens,
                                args.gen_max_new_tokens, args.batch_size)
        pd.DataFrame(gens).to_csv(os.path.join(args.out_dir, f"{args.tag}_{args.gen_split}_generations.csv"),
                                  index=False)
        gen_info = {"gen_split": args.gen_split, "gen_seconds": round(time.time() - t0, 1),
                    "gen_label_accuracy": round(sum(g["generated_label"] == g["label"] for g in gens) / len(gens), 4),
                    "gen_invalid_format": sum(g["generated_label"] == "invalid" for g in gens)}

    result = {
        "tag": args.tag, "base": args.base, "double_quant": (not args.no_double_quant) if args.base != "fp16" else None,
        "adapter": args.adapter, "split": args.split, "n": len(rows),
        **m,
        "mean_label_mass": round(sum(r["label_mass"] for r in rows) / len(rows), 4),
        "pred_counts": {lab: y_pred.count(lab) for lab in LABELS},
        "gpu_mem_after_load_gb": round(mem_load, 3), "peak_gpu_mem_eval_gb": round(peak_eval, 3),
        "load_seconds": round(load_s, 1), "score_seconds": round(score_s, 1),
        **gen_info,
        "gpu": torch.cuda.get_device_name(0), "command": " ".join(sys.argv),
    }
    with open(metrics_path, "w") as f:
        json.dump(result, f, indent=2)

    upsert_summary(os.path.join(args.out_dir, "summary_metrics.csv"), {
        "tag": args.tag, "base": args.base, "double_quant": result["double_quant"], "adapter": args.adapter,
        "n": len(rows), "accuracy": m["accuracy"], "acc_ci_low": m["accuracy_ci95"][0],
        "acc_ci_high": m["accuracy_ci95"][1], "macro_f1": m["macro_f1"],
        "f1_ci_low": m["macro_f1_ci95"][0], "f1_ci_high": m["macro_f1_ci95"][1],
        "recall_yes": m["per_class"]["yes"]["recall"], "recall_no": m["per_class"]["no"]["recall"],
        "recall_maybe": m["per_class"]["maybe"]["recall"],
        "gpu_mem_after_load_gb": result["gpu_mem_after_load_gb"],
        "peak_gpu_mem_eval_gb": result["peak_gpu_mem_eval_gb"],
        "gen_label_accuracy": gen_info.get("gen_label_accuracy"),
    })
    print(json.dumps({k: result[k] for k in ["tag", "n", "accuracy", "accuracy_ci95", "macro_f1",
                                              "macro_f1_ci95", "pred_counts", "mean_label_mass",
                                              "gpu_mem_after_load_gb", "peak_gpu_mem_eval_gb"]}, indent=2))
    print("Saved to", args.out_dir)


if __name__ == "__main__":
    main()
