"""
ReadQA - core extractive question answering engine.

Primary model : a transformer fine-tuned on SQuAD 2.0 (handles unanswerable questions).
                Inference is done directly with AutoModelForQuestionAnswering (works on
                transformers v4 and v5; the old `pipeline("question-answering")` was removed in v5).
Fallback      : TF-IDF sentence ranking (no download needed) so the app never crashes
                if the model cannot be loaded (offline, no disk, etc.).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

DEFAULT_MODEL = os.environ.get("READQA_MODEL", "deepset/roberta-base-squad2")
LOCAL_MODEL_DIR = os.environ.get("READQA_LOCAL_MODEL", "models/readqa-distilbert")

MAX_PASSAGE_CHARS = 50_000
MAX_QUESTION_CHARS = 1_000
MIN_PASSAGE_WORDS = 3
NO_ANSWER_THRESHOLD = 0.05   # best span probability below this -> "not in passage"

MAX_SEQ_LEN = 384            # tokens per window
DOC_STRIDE = 128             # overlap between windows
MAX_ANSWER_TOKENS = 30
N_BEST = 20
BATCH_WINDOWS = 8


@dataclass
class QAResult:
    answer: str
    confidence: float          # 0..1
    start: int                 # char offset in (cleaned) passage, -1 if none
    end: int
    answerable: bool
    engine: str                # "transformer" or "fallback"
    message: str = ""          # user-facing note / error
    warnings: List[str] = field(default_factory=list)


def clean_text(text: str) -> str:
    """Normalise whitespace and strip control characters."""
    text = text.replace(" ", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_inputs(passage: str, question: str) -> Optional[str]:
    """Return an error message if inputs are unusable, else None."""
    if not isinstance(passage, str) or not isinstance(question, str):
        return "Passage and question must be text."
    if not passage.strip():
        return "Please enter a passage."
    if not question.strip():
        return "Please enter a question."
    if len(passage.split()) < MIN_PASSAGE_WORDS:
        return "The passage is too short to answer questions from."
    if len(question.strip()) < 2:
        return "The question is too short."
    return None


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class QAEngine:
    def __init__(self, model_name: Optional[str] = None, force_fallback: bool = False):
        self.model = None
        self.tok = None
        self.model_name = None
        self.load_error = ""
        if not force_fallback:
            self._try_load(model_name)

    # ------------------------------------------------------------------ loading
    def _try_load(self, model_name: Optional[str]) -> None:
        candidates = []
        if model_name:
            candidates.append(model_name)
        if os.path.isdir(LOCAL_MODEL_DIR):
            candidates.append(LOCAL_MODEL_DIR)  # our own fine-tuned model first
        candidates.append(DEFAULT_MODEL)
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        except Exception as e:
            self.load_error = f"torch/transformers not available: {e}"
            return
        errors = []
        for name in dict.fromkeys(candidates):
            try:
                tok = AutoTokenizer.from_pretrained(name)
                model = AutoModelForQuestionAnswering.from_pretrained(name)
                model.eval()
                self.tok, self.model, self.model_name = tok, model, name
                return
            except Exception as e:
                errors.append(f"{name}: {e}")
        self.load_error = " | ".join(errors)

    @property
    def engine_name(self) -> str:
        return "transformer" if self.model is not None else "fallback"

    # ------------------------------------------------------------------ answering
    def answer(self, passage: str, question: str) -> QAResult:
        err = validate_inputs(passage, question)
        if err:
            return QAResult("", 0.0, -1, -1, False, self.engine_name, message=err)

        warnings: List[str] = []
        passage = clean_text(passage)
        question = clean_text(question)
        if len(passage) > MAX_PASSAGE_CHARS:
            passage = passage[:MAX_PASSAGE_CHARS]
            warnings.append(f"Passage truncated to {MAX_PASSAGE_CHARS:,} characters.")
        if len(question) > MAX_QUESTION_CHARS:
            question = question[:MAX_QUESTION_CHARS]
            warnings.append("Question was truncated.")

        if self.model is not None:
            try:
                res = self._answer_transformer(passage, question)
                res.warnings = warnings
                return res
            except Exception as e:  # never crash the UI
                warnings.append(f"Model error, used fallback instead ({type(e).__name__}: {str(e)[:120]}).")
        res = self._answer_fallback(passage, question)
        res.warnings = warnings + res.warnings
        return res

    def _answer_transformer(self, passage: str, question: str) -> QAResult:
        """Sliding-window span extraction with SQuAD 2.0 no-answer handling.

        Each window gives start/end logits. We softmax them over the passage tokens (plus the
        [CLS]/<s> token, which stands for "no answer"), score a span as P(start)*P(end), and
        compare the best span against the no-answer score.
        """
        import torch

        enc = self.tok(
            question, passage,
            truncation="only_second", max_length=MAX_SEQ_LEN, stride=DOC_STRIDE,
            return_overflowing_tokens=True, return_offsets_mapping=True,
            padding=True, return_tensors="pt",
        )
        n_windows = enc["input_ids"].shape[0]
        offsets = enc["offset_mapping"].tolist()
        feed = {k: enc[k] for k in self.tok.model_input_names if k in enc}

        starts, ends = [], []
        with torch.no_grad():
            for i in range(0, n_windows, BATCH_WINDOWS):
                out = self.model(**{k: v[i:i + BATCH_WINDOWS] for k, v in feed.items()})
                starts.append(out.start_logits.float().cpu().numpy())
                ends.append(out.end_logits.float().cpu().numpy())
        start_logits = np.concatenate(starts)
        end_logits = np.concatenate(ends)

        best_score, best_span, min_null = 0.0, None, None
        for w in range(n_windows):
            seq = enc.sequence_ids(w)
            ctx = np.array([sid == 1 for sid in seq], dtype=bool)
            if not ctx.any():
                continue
            keep = ctx.copy()
            keep[0] = True  # CLS / <s> = no-answer position
            s = np.where(keep, start_logits[w, :len(seq)], -1e9)
            e = np.where(keep, end_logits[w, :len(seq)], -1e9)
            ps, pe = _softmax(s), _softmax(e)
            null = float(ps[0] * pe[0])
            min_null = null if min_null is None else min(min_null, null)
            for si in np.argsort(ps)[-N_BEST:][::-1]:
                if not ctx[si]:
                    continue
                for ei in np.argsort(pe)[-N_BEST:][::-1]:
                    if not ctx[ei] or ei < si or ei - si + 1 > MAX_ANSWER_TOKENS:
                        continue
                    sc = float(ps[si] * pe[ei])
                    if sc > best_score:
                        best_score = sc
                        best_span = (int(offsets[w][si][0]), int(offsets[w][ei][1]))

        no_answer = QAResult(
            "", float(best_score), -1, -1, False, "transformer",
            message="The passage does not contain an answer to this question.",
        )
        if best_span is None or min_null is None:
            return no_answer
        if best_score <= min_null or best_score < NO_ANSWER_THRESHOLD:
            return no_answer

        s_char, e_char = best_span
        raw = passage[s_char:e_char]
        s_char += len(raw) - len(raw.lstrip())
        e_char -= len(raw) - len(raw.rstrip())
        answer = passage[s_char:e_char]
        if not answer:
            return no_answer
        return QAResult(answer, float(best_score), s_char, e_char, True, "transformer")

    # ------------------------------------------------------------------ fallback
    def _answer_fallback(self, passage: str, question: str) -> QAResult:
        """TF-IDF sentence retrieval: returns the most similar sentence as the answer."""
        sentences = split_sentences(passage)
        if not sentences:
            return QAResult("", 0.0, -1, -1, False, "fallback",
                            message="Could not find sentences in the passage.")
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            mat = vec.fit_transform([s for s, _ in sentences] + [question])
            sims = cosine_similarity(mat[-1], mat[:-1]).ravel()
            best = int(sims.argmax())
            score = float(sims[best])
        except Exception:
            q = set(re.findall(r"\w+", question.lower()))
            scores = []
            for s, _ in sentences:
                w = set(re.findall(r"\w+", s.lower()))
                scores.append(len(q & w) / (len(q) or 1))
            best = max(range(len(scores)), key=scores.__getitem__)
            score = float(scores[best])
        if score < 0.08:
            return QAResult("", score, -1, -1, False, "fallback",
                            message="The passage does not seem to contain an answer.",
                            warnings=["Running in fallback mode (no transformer model loaded)."])
        sent, start = sentences[best]
        return QAResult(sent, min(score, 1.0), start, start + len(sent), True, "fallback",
                        warnings=["Running in fallback mode (no transformer model loaded). "
                                  "Answers are whole sentences, not exact spans."])


def split_sentences(text: str):
    """Return [(sentence, char_start)] using a simple regex splitter."""
    out = []
    for m in re.finditer(r"[^.!?\n]+(?:[.!?]+|\n|$)", text):
        s = m.group(0).strip()
        if len(s.split()) >= 2:
            out.append((s, m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))))
    return out
