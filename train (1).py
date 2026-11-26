"""
Fine-tune DistilBERT on SQuAD 2.0 (our own model: ReadQA-DistilBERT).

  python train.py                 # quick run on a subset (CPU friendly, ~minutes)
  python train.py --full --epochs 2   # full dataset (use a GPU / Colab)

The saved model in models/readqa-distilbert is picked up automatically by the app.
"""
import argparse

import numpy as np
from datasets import load_dataset
from transformers import (AutoModelForQuestionAnswering, AutoTokenizer, TrainingArguments,
                          Trainer, default_data_collator)

BASE = "distilbert-base-uncased"
MAX_LEN, STRIDE = 384, 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--subset", type=int, default=3000)
    ap.add_argument("--out", default="models/readqa-distilbert")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForQuestionAnswering.from_pretrained(BASE)
    ds = load_dataset("rajpurkar/squad_v2")
    train, val = ds["train"], ds["validation"]
    if not args.full:
        train = train.shuffle(seed=0).select(range(args.subset))
        val = val.shuffle(seed=0).select(range(max(500, args.subset // 6)))

    def prep_train(ex):
        enc = tok([q.lstrip() for q in ex["question"]], ex["context"], truncation="only_second",
                  max_length=MAX_LEN, stride=STRIDE, return_overflowing_tokens=True,
                  return_offsets_mapping=True, padding="max_length")
        smap = enc.pop("overflow_to_sample_mapping")
        offs = enc.pop("offset_mapping")
        starts, ends = [], []
        for i, off in enumerate(offs):
            ids = enc["input_ids"][i]
            cls = ids.index(tok.cls_token_id)
            seq = enc.sequence_ids(i)
            ans = ex["answers"][smap[i]]
            if len(ans["answer_start"]) == 0:
                starts.append(cls); ends.append(cls); continue
            sc = ans["answer_start"][0]
            ec = sc + len(ans["text"][0])
            ts = 0
            while seq[ts] != 1: ts += 1
            te = len(ids) - 1
            while seq[te] != 1: te -= 1
            if not (off[ts][0] <= sc and off[te][1] >= ec):
                starts.append(cls); ends.append(cls); continue
            while ts < len(off) and off[ts][0] <= sc: ts += 1
            starts.append(ts - 1)
            while off[te][1] >= ec: te -= 1
            ends.append(te + 1)
        enc["start_positions"], enc["end_positions"] = starts, ends
        return enc

    tr = train.map(prep_train, batched=True, remove_columns=train.column_names)
    targs = TrainingArguments(output_dir="outputs/checkpoints", learning_rate=3e-5,
                              per_device_train_batch_size=16, num_train_epochs=args.epochs,
                              weight_decay=0.01, save_strategy="no", logging_steps=50,
                              report_to="none")
    Trainer(model=model, args=targs, train_dataset=tr, processing_class=tok,
            data_collator=default_data_collator).train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("Saved model to", args.out)


if __name__ == "__main__":
    main()
