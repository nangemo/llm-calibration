# Is a small language model calibrated?

A small, self-contained evaluation of whether a small open language model's
*stated confidence* matches its *actual accuracy* on multiple-choice questions,
and whether that relationship holds up when the questions get harder.

## Motivation

I come from actuarial / quantitative risk work, where a model is not trusted
just because it is accurate on average: it is validated. We check whether
predicted probabilities match observed outcomes (actual-vs-expected analysis),
and whether the model still behaves when conditions move away from the data it
was built on (stress testing, tail and distribution-shift checks).

The same question matters for AI systems. If a model says it is 90% sure, is it
right about 90% of the time? Calibration is one of the basic properties that
pre-deployment evaluations (e.g. the work of METR and the UK AI Security
Institute) and frontier-safety frameworks care about, because a model that is
confidently wrong, especially on harder or unfamiliar inputs, is harder to
oversee and to rely on. This project is a deliberately small first step at
measuring that myself, end to end, with real code and real numbers.

## Method

- **Model:** [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
  (about 0.5B parameters), run locally on CPU with PyTorch + Hugging Face `transformers`, float32.
- **Data:** [ARC (AI2 Reasoning Challenge)](https://huggingface.co/datasets/allenai/ai2_arc),
  test split, grade-school science multiple-choice questions.
  100 randomly sampled questions (seed 0) from each of:
  - **ARC-Easy** (easier questions)
  - **ARC-Challenge** (questions that simple retrieval and word-matching
    baselines got wrong; used here as a harder, "shifted" subset)

  Only questions with exactly 4 options are kept (a small number of ARC items
  have 3 or 5); options are relabelled A–D by position.
- **Prompt:** the question and options in the model's chat format, ending with
  "Answer with only the letter of the correct option (A, B, C, or D)."
- **Confidence:** one forward pass; take the model's next-token scores (logits)
  for the tokens `A`, `B`, `C`, `D` and apply softmax over those four only.
  The predicted answer is the most probable letter; its probability is the
  model's confidence. As a sanity check I also record how much of the model's
  *full* next-token probability fell on these four letters (`mean_letter_mass`).
- **Metrics:**
  - **Accuracy**: share of questions answered correctly.
  - **Brier score** (multi-class): mean over questions of
    Σₖ (pₖ − yₖ)², where yₖ = 1 for the correct option. 0 is perfect, 2 is
    certain-and-wrong. It rewards being both right and appropriately confident.
  - **Expected Calibration Error (ECE)**: bin questions into 10 equal-width
    confidence bins; in each bin take |accuracy − mean confidence|; weight by
    the share of questions in the bin and sum. This is an actual-vs-expected
    check by confidence band.
  - **Reliability diagram**: accuracy vs. mean confidence per bin, against the
    diagonal of perfect calibration.

The two metric functions (`brier_score`, `expected_calibration_error`) are
checked against hand-computable cases in `test_metrics.py`.

## Results

One run, seed 0, 100 questions per subset (from `results/summary.json`):

| Subset        | Accuracy | Mean confidence | Brier (↓) | ECE (↓) |
|---------------|---------:|----------------:|----------:|--------:|
| ARC-Easy      | 0.64     | 0.74            | 0.44      | 0.11    |
| ARC-Challenge | 0.39     | 0.65            | 0.76      | 0.26    |

![Reliability diagram](results/reliability_diagram.png)

What I read from this:

- **Overconfident on both subsets.** Mean confidence is above accuracy on both
  (0.74 vs 0.64 on Easy; 0.65 vs 0.39 on Challenge), and most points on the
  reliability diagram sit below the diagonal.
- **Calibration gets much worse when the questions get harder.** Accuracy
  drops by 25 points from Easy to Challenge, but mean confidence drops by only
  about 9 points, so the gap between confidence and accuracy roughly triples
  (ECE 0.11 → 0.26). In actuarial terms, the model's "expected" did not
  re-price when the risk changed.
- **High-confidence answers are less trustworthy on hard questions.** On Easy,
  all 33 answers given with ≥ 90% confidence were correct; on Challenge, only
  11 of the 16 such answers (69%) were. (Computed from `results/per_question.jsonl`.)
- **Side observation: answer-letter bias.** The model picked "D" for 40 of 100
  Easy and 46 of 100 Challenge questions, while D was correct for only 24 in
  each. Some of the error may come from a positional preference rather than
  from the content of the questions. I did not test this further.
- **Sanity check:** on average about 98% of the model's full next-token
  probability fell on the four letters (`mean_letter_mass` 0.987 Easy, 0.981
  Challenge), so restricting to A–D changes the probabilities only slightly.

Given the sample size (see Limitations), I treat the direction of the
Easy-vs-Challenge difference as the main finding, not the exact values.

## Limitations

- **Small sample.** 100 questions per subset. With 10 bins, several bins hold
  only a handful of questions, so per-bin accuracy, and ECE itself, are noisy.
  No confidence intervals are reported; differences of a few points should not
  be over-read.
- **One model, one prompt, one seed.** Calibration is known to depend on the
  prompt format, on instruction-tuning, and on model size. Nothing here says
  anything about larger or frontier models.
- **Letter-probability confidence is one definition of confidence.** It is not
  the same as a model *verbally* stating its confidence, or the confidence of a
  free-form answer.
- **"Hard" is a proxy for distribution shift.** ARC-Challenge is harder than
  ARC-Easy, but it is the same kind of question; this is a mild shift, not an
  out-of-domain stress test.
- **Possible contamination.** ARC is a widely used public benchmark and may
  appear in the model's training data.

## Possible next steps

- Bootstrap confidence intervals for accuracy, Brier and ECE.
- Temperature scaling (fit one scaling parameter on held-out questions) to see
  how much of the miscalibration a simple fix removes.
- Compare model sizes (0.5B vs 1.5B vs 7B) and base vs. instruct versions.
- A stronger shift: a different domain (e.g. MMLU subjects) or perturbed questions.

## How to run

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python test_metrics.py        # check the metric functions
.venv/bin/python calibration_eval.py    # roughly 15-20 minutes on a 2018 Intel MacBook CPU
```

Outputs go to `results/`: `summary.json`, `per_question.jsonl` (the four
probabilities for every question), and `reliability_diagram.png`.

## How this was built

I built this with AI assistance (Claude, an AI coding assistant), working as a
tutor-style collaborator: it set up the environment and wrote the data-loading,
model-querying and plotting code with comments explaining each step; I wrote
the two metric functions into the script from its line-by-line explained
example code, checked them against the hand-computed tests, ran the
evaluation myself, and reviewed every claim in this README. The numbers in this README
are copied from `results/summary.json` produced by that run.
