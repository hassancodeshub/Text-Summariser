from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
import re
from fastapi.templating import Jinja2Templates #UI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# initialize our fastapi app
app = FastAPI(title="Text Summarizer App", description="Text Summarization using T5", version="1.0")


# model & tokenizer loading
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_tokenizer")

# Device setup 

import torch

if torch.backends.mps.is_available():
    device = torch.device("mps")
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Available")
else:
    device = torch.device("cpu")
model.to(device)


# templating
templates = Jinja2Templates(directory=".")

# Input schema defn for dialogue => string
class DialogueInput(BaseModel):
    dialogue: str


# Input pre-processing
def clean_data(text):
    text = re.sub(r"\r\n", " ",text) # Line Removal
    text = re.sub(r"\s+", " ", text) # Whitespace
    text = re.sub(r"<.*?>", " ", text) # HTML tag
    text = text.strip().lower()
    return text

# summarization function
def summarize_dialogue(dialogue : str) -> str:
    # Input Preprocessing
    dialogue = clean_data(dialogue)

    # Tokenization 
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)


    # Summary Generation => Summary Token Ids
    model.to(device)
    targets = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4,
        early_stopping=True
    )

    # Token Ids => Text

    summary = tokenizer.decode(targets[0], skip_special_tokens=True) #EOS & Sep
    return summary

# API Endpoints
@app.post("/summarize")
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
)