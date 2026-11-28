"""
src/data.py  -  CS417 G11 (QLoRA vs LoRA on PubMedQA)

What this file does
-------------------
1. Downloads PubMedQA (config "pqa_labeled": 1000 expert-labelled questions).
2. Turns every row into a simple record: id, question, context (the abstract), long_answer, label.
3. Makes a STRATIFIED split (same yes/no/maybe proportions in every part):
       train = 500, val = 100, test = 400
4. Picks 10 test questions (5 yes, 3 no, 2 maybe) for the group's blind human rating.
5. Saves everything as .jsonl files to the folder you pass in (on Google Drive).
6. Holds the ONE prompt format used by train.py, eval.py and the Gradio demo,
   so every experiment sees exactly the same text.

Run it from a notebook as a separate process:
    !python src/data.py --data_dir /content/drive/MyDrive/cs417_g11_qlora/data
"""
import argparse
import json
import os
import random
from collections import Counter

# ---------------------------------------------------------------- constants
DATASET_ID = "qiaojin/PubMedQA"
DATASET_CONFIG = "pqa_labeled"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LABELS = ["yes", "no", "maybe"]

SYSTEM_PROMPT = (
    "You are a biomedical research assistant. Read the abstract and answer the "
    "research question with exactly one word: yes, no, or maybe. Then give a short explanation."
)
USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Abstract:\n{context}\n\n"
    "Answer with yes, no, or maybe on the first line, then explain."
)
# The model must produce:  "<label>\nExplanation: <long_answer>"
ANSWER_TEMPLATE = "{label}\nExplanation: {long_answer}"

DEFAULT_MAX_CONTEXT_TOKENS = 384   # long abstracts are cut to their LAST 384 tokens
RATING_MIX = {"yes": 5, "no": 3, "maybe": 2}  # the 10 human-rating questions


# ---------------------------------------------------------------- small helpers
def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- 1. load
def row_to_record(row):
    """Convert one PubMedQA row into our simple flat record."""
    ctx = row["context"]
    # In the Hugging Face version, "context" is a dict of lists:
    #   {"contexts": [paragraph, ...], "labels": ["BACKGROUND", "METHODS", ...], ...}
    paragraphs = ctx.get("contexts", []) if isinstance(ctx, dict) else list(ctx)
    sections = ctx.get("labels", []) if isinstance(ctx, dict) else []
    if sections and len(sections) == len(paragraphs):
        context = "\n".join(f"{s}: {p}" for s, p in zip(sections, paragraphs))
    else:
        context = "\n".join(paragraphs)
    label = str(row["final_decision"]).strip().lower()
    assert label in LABELS, f"unexpected label {label!r}"
    return {
        "id": str(row["pubid"]),
        "question": row["question"].strip(),
        "context": context.strip(),
        "long_answer": row["long_answer"].strip(),
        "label": label,
    }


def load_pubmedqa():
    from datasets import load_dataset  # imported here so the helpers work without it
    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split="train")
    return [row_to_record(r) for r in ds]


# ---------------------------------------------------------------- 2. split
def stratified_split(records, n_train, n_val, n_test, seed):
    """Split so that every part keeps the overall yes/no/maybe proportions."""
    total = n_train + n_val + n_test
    assert total <= len(records), f"asked for {total} rows but only {len(records)} exist"
    rng = random.Random(seed)
    by_label = {lab: [r for r in records if r["label"] == lab] for lab in LABELS}
    for lab in LABELS:
        rng.shuffle(by_label[lab])
    share = {lab: len(by_label[lab]) / len(records) for lab in LABELS}  # overall proportions

    def quota(n):
        # proportional share per label, rounding fixed so the shares sum to n exactly
        raw = {lab: n * share[lab] for lab in LABELS}
        q = {lab: int(raw[lab]) for lab in LABELS}
        for lab in sorted(LABELS, key=lambda l: raw[l] - q[l], reverse=True)[: n - sum(q.values())]:
            q[lab] += 1
        return q

    parts = {}
    for name, n in [("test", n_test), ("val", n_val), ("train", n_train)]:
        q = quota(n)
        part = []
        for lab in LABELS:
            part += by_label[lab][: q[lab]]
            by_label[lab] = by_label[lab][q[lab]:]
        rng.shuffle(part)
        parts[name] = part
    return parts["train"], parts["val"], parts["test"]


def pick_rating_items(test, seed, mix=RATING_MIX):
    """Pick the 10 fixed questions for blind human rating (5 yes, 3 no, 2 maybe)."""
    rng = random.Random(seed + 1)
    picked = []
    for lab, k in mix.items():
        pool = [r for r in test if r["label"] == lab]
        picked += rng.sample(pool, k)
    rng.shuffle(picked)
    return picked


# ---------------------------------------------------------------- 3. prompt format
def truncate_context(text, tokenizer, max_tokens):
    """Keep the LAST max_tokens tokens (the RESULTS part is at the end and matters most)."""
    if tokenizer is None or not max_tokens:
        return text, False
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return text, False
    return "... " + tokenizer.decode(ids[-max_tokens:]), True


def build_messages(rec, tokenizer=None, max_context_tokens=DEFAULT_MAX_CONTEXT_TOKENS, with_answer=False):
    context, _ = truncate_context(rec["context"], tokenizer, max_context_tokens)
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(question=rec["question"], context=context)},
    ]
    if with_answer:
        msgs.append({"role": "assistant", "content": answer_text(rec)})
    return msgs


def answer_text(rec):
    return ANSWER_TEMPLATE.format(label=rec["label"], long_answer=rec["long_answer"])


def prompt_text(tokenizer, rec, max_context_tokens=DEFAULT_MAX_CONTEXT_TOKENS):
    """The exact text the model sees before it starts answering (Qwen chat format)."""
    msgs = build_messages(rec, tokenizer, max_context_tokens)
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------- 4. stats
def label_counts(rows):
    c = Counter(r["label"] for r in rows)
    return {lab: c.get(lab, 0) for lab in LABELS}


def token_stats(rows, tokenizer, max_context_tokens):
    """Length of prompt + answer in tokens (used to choose max_seq_len for training)."""
    lengths, truncated = [], 0
    for r in rows:
        _, cut = truncate_context(r["context"], tokenizer, max_context_tokens)
        truncated += int(cut)
        p = len(tokenizer(prompt_text(tokenizer, r, max_context_tokens), add_special_tokens=False)["input_ids"])
        a = len(tokenizer(answer_text(r) + tokenizer.eos_token, add_special_tokens=False)["input_ids"])
        lengths.append(p + a)
    lengths.sort()
    return {
        "max_context_tokens": max_context_tokens,
        "n_contexts_truncated": truncated,
        "seq_len_mean": round(sum(lengths) / len(lengths), 1),
        "seq_len_p95": lengths[int(0.95 * (len(lengths) - 1))],
        "seq_len_max": lengths[-1],
    }


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Prepare PubMedQA splits for CS417 G11")
    ap.add_argument("--data_dir", required=True, help="output folder (put it on Google Drive)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_train", type=int, default=500)
    ap.add_argument("--n_val", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=400)
    ap.add_argument("--max_context_tokens", type=int, default=DEFAULT_MAX_CONTEXT_TOKENS)
    ap.add_argument("--model_id", default=MODEL_ID, help="tokenizer for length stats; '' to skip")
    ap.add_argument("--force", action="store_true", help="re-create files even if they exist")
    args = ap.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    files = {k: os.path.join(args.data_dir, f"{k}.jsonl") for k in ["train", "val", "test", "rating10"]}
    stats_path = os.path.join(args.data_dir, "data_stats.json")

    if all(os.path.exists(p) for p in files.values()) and os.path.exists(stats_path) and not args.force:
        print("Data already prepared - nothing to do (use --force to rebuild).")
        print(open(stats_path).read())
        return

    records = load_pubmedqa()
    print(f"Loaded {len(records)} rows from {DATASET_ID}/{DATASET_CONFIG}")
    train, val, test = stratified_split(records, args.n_train, args.n_val, args.n_test, args.seed)
    rating10 = pick_rating_items(test, args.seed)

    # sanity checks: no question appears in two splits
    ids = [set(r["id"] for r in part) for part in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "overlap between splits!"

    for name, rows in [("train", train), ("val", val), ("test", test), ("rating10", rating10)]:
        write_jsonl(rows, files[name])

    stats = {
        "dataset": f"{DATASET_ID}/{DATASET_CONFIG}",
        "seed": args.seed,
        "n_total_available": len(records),
        "label_counts_all": label_counts(records),
        "splits": {n: {"n": len(r), "labels": label_counts(r)}
                   for n, r in [("train", train), ("val", val), ("test", test), ("rating10", rating10)]},
        "majority_class_test_accuracy": round(max(label_counts(test).values()) / len(test), 4),
    }
    if args.model_id:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_id)
        stats["train_token_stats"] = token_stats(train, tok, args.max_context_tokens)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    print(f"Saved: {', '.join(files.values())}, {stats_path}")


if __name__ == "__main__":
    main()
