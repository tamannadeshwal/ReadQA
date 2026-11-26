# ReadQA - Extractive Question Answering System

Reads a passage and answers questions **only from that passage** (extractive QA, SQuAD 2.0 style,
including "no answer" detection). Model name: **ReadQA-DistilBERT** (our fine-tune) with
`deepset/roberta-base-squad2` as the default strong pretrained model.

## Pipeline
1. Problem identification - passage + question -> answer span or "not in passage"
2. Dataset - SQuAD 2.0 (Hugging Face `squad_v2`)
3. Cleaning - strip, drop duplicates/empty rows (`eda.py`)
4. Preprocessing - lowercase, tokenise, stopword removal (`eda.py`); subword tokenisation in the model
5. EDA - class balance, length distributions, question types (`outputs/*.png`)
6. Feature engineering - TF-IDF (fallback engine), contextual transformer embeddings (main model)
7. Model - DistilBERT fine-tuned for start/end span prediction with sliding windows (`train.py`)
8. Evaluation - Exact Match, F1, answerability accuracy/precision/recall (`evaluate.py`)
9. GUI - Streamlit (`app.py`)
10. Testing - `pytest` (`tests/`)

## Setup
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py           # GUI (first run downloads the model, needs internet once)
python eda.py                  # EDA plots -> outputs/
python train.py                # fine-tune on a subset (add --full for the whole dataset, GPU advised)
python evaluate.py --n 500     # metrics on SQuAD 2.0 validation
python -m pytest -q            # unit tests
```

## Reliability design
- Input validation: empty, too short, non-text, very long (truncated with a warning)
- Sliding-window inference handles passages longer than 384 tokens
- `handle_impossible_answer` + confidence threshold -> says "not in passage" instead of guessing
- Model errors never crash the UI; app drops to a TF-IDF sentence-retrieval fallback

## Limitations
Extractive only (cannot synthesise or reason across facts), English only, answer quality depends
on passage clarity, confidence is a model score and not a guarantee of correctness.

## Screenshots
Add GUI screenshots to `screenshots/` and reference them here.
