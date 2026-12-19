
from pathlib import Path
from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
import re

from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse


# Resolve project paths
APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
MODEL_DIR = BASE_DIR / "models" / "saved_summary_model"
TOKENIZER_DIR = BASE_DIR / "models" / "saved_summary_tokenizer"


# Initialize FastAPI app
app = FastAPI(
    title="Text Summarizer App",
    description="Text Summarization using T5",
    version="1.0"
)


# Static files configuration
app.mount(
    "/static",
    StaticFiles(directory=str(APP_DIR / "static")),
    name="static"
)


# Model and tokenizer loading
model = T5ForConditionalGeneration.from_pretrained(
    str(MODEL_DIR)
)

tokenizer = T5Tokenizer.from_pretrained(
    str(TOKENIZER_DIR)
)


# Device setup
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("CUDA Available")

elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
    print("MPS Available")

else:
    device = torch.device("cpu")
    print("Using CPU")


model.to(device)
model.eval()


# Template configuration
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))


# Input schema
class DialogueInput(BaseModel):
    dialogue: str


# Input preprocessing
def clean_data(text):
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.strip().lower()

    return text


# Summarization function
def summarize_dialogue(dialogue: str) -> str:

    dialogue = clean_data(dialogue)

    inputs = tokenizer(
        dialogue,
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    # Generate summary
    with torch.inference_mode():
        targets = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=150,
            num_beams=4,
            early_stopping=True
        )

    summary = tokenizer.decode(
        targets[0],
        skip_special_tokens=True
    )

    return summary


# API endpoint for summarization
@app.post("/summarize")
def summarize(dialogue_input: DialogueInput):

    summary = summarize_dialogue(dialogue_input.dialogue)

    return {
        "summary": summary
    }


# Home page endpoint
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )
