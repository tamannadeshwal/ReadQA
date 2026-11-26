"""EDA + cleaning + preprocessing for SQuAD 2.0.  Run:  python eda.py"""
import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

STOP = set("a an the of in on at to is are was were be been and or for with by from as that this it its".split())


def preprocess(text: str) -> list:
    """Lowercase, strip punctuation, tokenise, drop stopwords."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def main():
    ds = load_dataset("rajpurkar/squad_v2")
    df = ds["train"].to_pandas()
    print("Raw shape:", df.shape)

    # ---- Data cleaning
    df["context"] = df["context"].str.strip()
    df["question"] = df["question"].str.strip()
    before = len(df)
    df = df.drop_duplicates(subset=["question", "context"])
    df = df[(df.question.str.len() > 0) & (df.context.str.len() > 0)]
    print(f"Removed {before - len(df)} duplicate/empty rows; clean shape {df.shape}")

    df["answerable"] = df["answers"].apply(lambda a: len(a["text"]) > 0)
    df["q_len"] = df.question.str.split().str.len()
    df["c_len"] = df.context.str.split().str.len()
    df["a_len"] = df["answers"].apply(lambda a: len(a["text"][0].split()) if len(a["text"]) else 0)

    print(df.answerable.value_counts(normalize=True))
    print(df[["q_len", "c_len", "a_len"]].describe())

    # ---- Plots
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    df.answerable.value_counts().plot.bar(ax=ax[0, 0], title="Answerable vs unanswerable")
    df.q_len.plot.hist(bins=40, ax=ax[0, 1], title="Question length (words)")
    df.c_len.plot.hist(bins=40, ax=ax[1, 0], title="Passage length (words)")
    df[df.answerable].a_len.clip(upper=30).plot.hist(bins=30, ax=ax[1, 1], title="Answer length (words)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/eda_distributions.png", dpi=120)

    wh = df.question.str.split().str[0].str.lower()
    top = wh.value_counts().head(10)
    top.plot.bar(title="Top question starting words", figsize=(8, 4))
    plt.tight_layout()
    plt.savefig(f"{OUT}/eda_question_types.png", dpi=120)

    common = Counter(w for q in df.question.sample(10000, random_state=0) for w in preprocess(q)).most_common(20)
    print("Most common question words:", common)

    # ---- Feature engineering demo: TF-IDF similarity between question and passage
    from sklearn.feature_extraction.text import TfidfVectorizer
    sample = df.sample(2000, random_state=0)
    vec = TfidfVectorizer(stop_words="english").fit(list(sample.context) + list(sample.question))
    print("TF-IDF vocabulary size:", len(vec.vocabulary_))
    print(f"Plots saved in ./{OUT}/")


if __name__ == "__main__":
    main()
