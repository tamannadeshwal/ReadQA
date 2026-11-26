"""
Evaluate on the SQuAD 2.0 validation set: Exact Match, F1, plus has-answer / no-answer
accuracy, precision, recall.

  python evaluate.py --n 500
  python evaluate.py --n 500 --model models/readqa-distilbert
"""
import argparse
import re
import string
from collections import Counter

from datasets import load_dataset

from qa_engine import QAEngine


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def best_over_golds(pred, golds, fn):
    if not golds:  # unanswerable: correct only if prediction empty
        return float(normalize(pred) == "")
    return max(fn(pred, g) for g in golds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--model", default=None)
    ap.add_argument("--fallback", action="store_true")
    args = ap.parse_args()

    eng = QAEngine(model_name=args.model, force_fallback=args.fallback)
    print("Engine:", eng.engine_name, eng.model_name or "")
    val = load_dataset("rajpurkar/squad_v2")["validation"].shuffle(seed=42).select(range(args.n))

    em = f1 = 0.0
    tp = fp = fn = tn = 0
    for ex in val:
        golds = ex["answers"]["text"]
        pred = eng.answer(ex["context"], ex["question"])
        text = pred.answer if pred.answerable else ""
        em += best_over_golds(text, golds, lambda p, g: float(normalize(p) == normalize(g)))
        f1 += best_over_golds(text, golds, f1_score)
        gold_has, pred_has = bool(golds), pred.answerable
        tp += gold_has and pred_has
        fp += (not gold_has) and pred_has
        fn += gold_has and (not pred_has)
        tn += (not gold_has) and (not pred_has)

    n = len(val)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    print(f"\nExamples        : {n}")
    print(f"Exact Match     : {100 * em / n:.2f}")
    print(f"F1              : {100 * f1 / n:.2f}")
    print(f"Answerability accuracy : {100 * (tp + tn) / n:.2f}")
    print(f"Answerability precision: {100 * precision:.2f}")
    print(f"Answerability recall   : {100 * recall:.2f}")
    print(f"Confusion (has-answer): TP={tp} FP={fp} FN={fn} TN={tn}")


if __name__ == "__main__":
    main()
