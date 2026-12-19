# Text-Summariser

A locally deployed dialogue and text summarization web application built with **FastAPI**, **Hugging Face Transformers (`t5-small`)**, and a vanilla **HTML/CSS/JS** frontend, fine-tuned on the **SAMSum** dialogue dataset.

---

## Features

- **Fine-Tuned T5 Model**: `t5-small` encoder-decoder model fine-tuned on conversational dialogue summarization.
- **FastAPI Backend**: Serves the web UI and exposes a `POST /summarize` JSON API with automatic GPU (`CUDA` / `MPS`) or `CPU` device selection.
- **Non-Blocking Inference**: Uses synchronous FastAPI route handling (`def`) with `torch.inference_mode()` so `model.generate()` runs in a worker thread without blocking the event loop.
- **Evaluation Suite**: Dedicated evaluation notebook computing **ROUGE**, **Corpus BLEU**, **BERTScore**, length/compression statistics, and qualitative comparisons on the SAMSum test split.

---

## Architecture & Data Flow

1. **Preprocessing (`clean_data`)**:
   - Replaces `\r\n` with spaces, collapses repeated whitespace, strips HTML-like tags (`<.*?>`), trims, and lowercases input text.
2. **Tokenization & Generation**:
   - Encodes cleaned text with `T5Tokenizer` (`max_length=512`, `truncation=True`).
   - Generates summaries with `T5ForConditionalGeneration.generate()` using beam search (`num_beams=4`, `max_length=150`, `early_stopping=True`).
3. **Web App (`app/main.py`)**:
   - `GET /` renders `app/templates/index.html` via Jinja2 and serves assets from `/static`.
   - `POST /summarize` accepts `{"dialogue": "<text>"}` (validated by Pydantic `DialogueInput`) and returns `{"summary": "<summary>"}`.

---

## Model & Training Summary

- **Base Model**: `t5-small` (6 encoder layers, 6 decoder layers, `d_model=512`, `d_ff=2048`, 8 attention heads, `vocab_size=32128`)
- **Dataset**: SAMSum (`data/samsum-train.csv`, `data/samsum-validation.csv`, `data/samsum-test.csv`)
  - Training subset: `4,000` samples | Validation subset: `500` samples (`random_state=42`)
- **Training Configuration** (`notebooks/train_summarizer.ipynb`):
  - `6` epochs, `per_device_train_batch_size=8`, `per_device_eval_batch_size=8`, `weight_decay=0.01`, `warmup_steps=500`
  - Validation loss improved from `0.381368` (epoch 1) to `0.349254` (epoch 6)

---

## Evaluation Results

Evaluated on all **819** samples of `data/samsum-test.csv` (`notebooks/evaluate_model.ipynb`, `BATCH_SIZE=16`, CUDA):

| Metric | Score (%) |
| --- | ---: |
| ROUGE-1 | 43.47 |
| ROUGE-2 | 19.14 |
| ROUGE-L | 35.50 |
| ROUGE-Lsum | 35.54 |
| Corpus BLEU | 10.70 |
| BERTScore Precision | 91.13 |
| BERTScore Recall | 90.33 |
| BERTScore F1 | 90.71 |

- **Mean Dialogue Length**: `95.13` words
- **Mean Reference Summary Length**: `20.02` words
- **Mean Predicted Summary Length**: `16.67` words (`0.256` compression ratio)
- **Empty Predictions**: `0` | **Exact Matches**: `6`

---

## Project Structure

```text
Text-Summariser/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app, model loading, and /summarize endpoint
│   ├── static/
│   │   ├── script.js            # Frontend form submission & fetch handler
│   │   └── style.css            # UI styling
│   └── templates/
│       └── index.html           # Web interface template
├── data/
│   ├── samsum-train.csv         # Training split
│   ├── samsum-validation.csv    # Validation split
│   └── samsum-test.csv          # Test split (819 samples)
├── models/
│   ├── saved_summary_model/     # Fine-tuned T5 config (generate/place model.safetensors here)
│   └── saved_summary_tokenizer/ # Saved T5 tokenizer files
├── notebooks/
│   ├── train_summarizer.ipynb   # Data preprocessing, fine-tuning, and model export
│   └── evaluate_model.ipynb     # Test-set inference & metric evaluation
├── README.md
└── requirements.txt
```

---

## Setup & Run

> **Note on Model Weights**: `models/saved_summary_model/model.safetensors` (~231 MB) is excluded from Git due to GitHub's 100 MB file limit. Before starting the app, either:
> - Run `notebooks/train_summarizer.ipynb` to train and save the weights into `models/saved_summary_model/`, **or**
> - Download `model.safetensors` (e.g., from GitHub Releases / Hugging Face Hub) and place it in `models/saved_summary_model/`.

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Web Application
Run from the project root (`Text-Summariser/`):
```bash
uvicorn app.main:app --reload
```
Then open `http://127.0.0.1:8000` in your browser.

### 3. Call the API Directly
```bash
curl -X POST "http://127.0.0.1:8000/summarize" \
  -H "Content-Type: application/json" \
  -d '{"dialogue": "Alice: Are we still meeting at 5? Bob: Yes, see you at the cafe!"}'
```

### 4. Run Training or Evaluation Notebooks
```bash
jupyter notebook notebooks/
```
- **Training**: Open and run `notebooks/train_summarizer.ipynb` to retrain and save weights to `models/`.
- **Evaluation**: Open and run `notebooks/evaluate_model.ipynb` to compute ROUGE, BLEU, BERTScore, and length statistics on `data/samsum-test.csv`.
