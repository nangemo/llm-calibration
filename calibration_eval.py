"""
Is a small language model calibrated?

Asks a small open instruct model (Qwen2.5-0.5B-Instruct) multiple-choice science
questions from ARC (AI2 Reasoning Challenge), reads its probability over the
answer letters A/B/C/D, and checks whether its confidence matches its accuracy.

Two subsets are compared:
  - ARC-Easy      ("in-distribution" / easier questions)
  - ARC-Challenge (harder questions: a simple distribution-shift check)

Usage:
    python calibration_eval.py --n 100
"""

import argparse
import json
import os
import random

import matplotlib
matplotlib.use("Agg")  # save plots to file, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LETTERS = ["A", "B", "C", "D"]


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
def load_questions(config, n, seed=0):
    """Load n random 4-option questions from an ARC subset (test split).

    ARC has a few questions with 3 or 5 options; we keep only 4-option ones
    so every question has the same answer letters A-D. Options are relabelled
    A-D by position (some items use labels 1-4).
    """
    ds = load_dataset("allenai/ai2_arc", config, split="test")
    items = []
    for row in ds:
        if len(row["choices"]["text"]) != 4:
            continue
        correct_idx = row["choices"]["label"].index(row["answerKey"])
        items.append({
            "id": row["id"],
            "question": row["question"],
            "options": row["choices"]["text"],
            "correct_idx": correct_idx,
        })
    random.Random(seed).shuffle(items)
    return items[:n]


# ---------------------------------------------------------------------------
# 2. Asking the model
# ---------------------------------------------------------------------------
def build_prompt(tokenizer, item):
    """Format one question as a chat message and ask for a single letter."""
    options = "\n".join(f"{L}. {t}" for L, t in zip(LETTERS, item["options"]))
    user_msg = (
        f"{item['question']}\n\n{options}\n\n"
        "Answer with only the letter of the correct option (A, B, C, or D)."
    )
    messages = [{"role": "user", "content": user_msg}]
    # add_generation_prompt=True ends the text where the assistant's reply starts,
    # so the model's very next token should be its answer letter.
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def get_letter_probs(model, tokenizer, prompt, letter_ids):
    """Return the model's probability for each of A, B, C, D (sums to 1).

    We run the model once, look at its scores (logits) for the *next* token,
    keep only the 4 answer-letter tokens, and softmax over those 4.
    This is the model's "confidence" in each option.

    Also returns letter_mass: how much of the model's full next-token
    probability fell on A-D at all (a sanity check that it is "answering").
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    logits = model(**inputs).logits[0, -1]        # scores for the next token
    letter_logits = logits[letter_ids]             # keep only A, B, C, D
    letter_mass = torch.softmax(logits, dim=-1)[letter_ids].sum().item()
    return torch.softmax(letter_logits, dim=-1).numpy(), letter_mass


# ---------------------------------------------------------------------------
# 3. Metrics  (written by hand: see TODOs)
# ---------------------------------------------------------------------------
def brier_score(probs, correct_idx):
    """Multi-class Brier score, averaged over questions. Lower is better.

    probs:       array of shape (N, 4), each row the model's probabilities for A-D
    correct_idx: array of shape (N,), index (0-3) of the right answer

    For one question: sum over the 4 options of (p_k - y_k)^2,
    where y_k = 1 for the correct option and 0 for the others.
    Return the average over all N questions.
    Range: 0 (perfect, certain and right) to 2 (certain and wrong).
    """
    n = len(correct_idx)
    y = np.zeros_like(probs)
    y[np.arange(n), correct_idx] = 1 
    per_question = ((probs - y) ** 2).sum(axis=1)
    return per_question.mean()
def expected_calibration_error(confidence, correct, n_bins=10):
    """Expected Calibration Error (ECE). Lower is better.

    confidence: array (N,), the probability the model gave to its chosen answer
    correct:    array (N,), 1 if the chosen answer was right, else 0

    Steps:
      1. Split [0, 1] into n_bins equal-width bins by confidence.
      2. For each non-empty bin: gap = |mean(correct) - mean(confidence)|.
      3. ECE = sum over bins of (fraction of all questions in that bin) * gap.
    """
    edges = np.linspace(0, 1, n_bins + 1)           # 区间边界:0, 0.1, 0.2 ... 1.0
    bin_ids = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)  # 每道题落在第几个区间(0–9)
    ece = 0.0
    for b in range(n_bins):                          # 逐个区间看
        in_bin = bin_ids == b                        # 哪些题在这个区间里
        if in_bin.any():                             # 跳过空区间
            gap = abs(correct[in_bin].mean() - confidence[in_bin].mean())  # 实际答对率 vs 平均置信度
            ece += in_bin.mean() * gap               # in_bin.mean() = 这个区间占全部题目的比例(权重)
    return ece


# ---------------------------------------------------------------------------
# 4. Plot
# ---------------------------------------------------------------------------
def reliability_points(confidence, correct, n_bins=10):
    """Per-bin (mean confidence, accuracy, count) for the reliability diagram."""
    edges = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    pts = []
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            pts.append((confidence[mask].mean(), correct[mask].mean(), int(mask.sum())))
    return pts


def plot_reliability(results, path, n_bins=10):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5), sharey=True)
    for ax, (name, r) in zip(np.atleast_1d(axes), results.items()):
        pts = reliability_points(r["confidence"], r["correct"], n_bins)
        conf, acc, cnt = zip(*pts)
        ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
        ax.plot(conf, acc, "o-", color="tab:blue", label="model")
        for c, a, k in pts:
            ax.annotate(str(k), (c, a), textcoords="offset points", xytext=(4, -10), fontsize=8)
        ax.set_title(f"{name}\nacc={r['accuracy']:.2f}  ECE={r['ece']:.3f}")
        ax.set_xlabel("confidence (prob. of chosen answer)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(loc="upper left")
    np.atleast_1d(axes)[0].set_ylabel("accuracy")
    fig.suptitle(f"Reliability diagram: {MODEL_NAME} (numbers = questions per bin)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="questions per subset")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs("results", exist_ok=True)

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    model.eval()
    letter_ids = [tokenizer.encode(L, add_special_tokens=False)[0] for L in LETTERS]

    results, summary, rows = {}, {}, []
    for config in ["ARC-Easy", "ARC-Challenge"]:
        items = load_questions(config, args.n, args.seed)
        probs, masses = [], []
        for i, item in enumerate(items):
            p, mass = get_letter_probs(model, tokenizer, build_prompt(tokenizer, item), letter_ids)
            probs.append(p)
            masses.append(mass)
            if (i + 1) % 25 == 0:
                print(f"{config}: {i + 1}/{len(items)}")
        probs = np.array(probs)
        correct_idx = np.array([it["correct_idx"] for it in items])
        pred = probs.argmax(axis=1)
        confidence = probs.max(axis=1)
        correct = (pred == correct_idx).astype(float)

        r = {
            "n": len(items),
            "accuracy": float(correct.mean()),
            "mean_confidence": float(confidence.mean()),
            "mean_letter_mass": float(np.mean(masses)),
            "brier": float(brier_score(probs, correct_idx)),
            "ece": float(expected_calibration_error(confidence, correct)),
        }
        summary[config] = r
        results[config] = {**r, "confidence": confidence, "correct": correct}
        for it, p, c, mass in zip(items, probs, correct, masses):
            rows.append({"subset": config, "id": it["id"], "correct_idx": it["correct_idx"],
                         "probs": [round(float(x), 4) for x in p], "correct": int(c),
                         "letter_mass": round(mass, 4)})
        print(config, json.dumps(r, indent=2))

    with open("results/summary.json", "w") as f:
        json.dump({"model": MODEL_NAME, "seed": args.seed, "results": summary}, f, indent=2)
    with open("results/per_question.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    plot_reliability(results, "results/reliability_diagram.png")
    print("Saved results/ summary.json, per_question.jsonl, reliability_diagram.png")


if __name__ == "__main__":
    main()
