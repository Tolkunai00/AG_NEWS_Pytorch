import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import re
from googletrans import Translator
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR

app = FastAPI(title="AI Models API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class SentimentModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, output_dim=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True,
                            num_layers=2, bidirectional=True, dropout=0.4)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc(hidden)


class AGNewsModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, output_dim=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True,
                            num_layers=2, bidirectional=True, dropout=0.4)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc(hidden)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


imdb_vocab = torch.load(MODELS_DIR / "vocab_dict.pth", weights_only=False)
imdb_model = SentimentModel(len(imdb_vocab)).to(device)
imdb_model.load_state_dict(torch.load(MODELS_DIR / "imdb_model (1).pth", map_location=device))
imdb_model.eval()


agnews_vocab = torch.load(MODELS_DIR / "agnews_vocab_dict.pth", weights_only=False)
agnews_model = AGNewsModel(len(agnews_vocab)).to(device)
agnews_model.load_state_dict(torch.load(MODELS_DIR / "agnews_model.pth", map_location=device))
agnews_model.eval()


class TextIn(BaseModel):
    text: str


def basic_english_tokenize(text: str):
    text = text.lower()
    text = re.sub(r"([!\"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~])", r" \1 ", text)
    return text.split()


def preprocess(text: str, vocab: dict):
    tokens = basic_english_tokenize(text)
    unk_idx = vocab.get("<unk>", 0)
    ids = [vocab.get(token, unk_idx) for token in tokens]
    if not ids:
        ids = [unk_idx]
    return torch.tensor(data=[ids], dtype=torch.int64, device=device)

async def translate_text(text: str) -> str:
    try:
        translator = Translator()
        result = await translator.translate(text, dest="en")
        return result.text
    except Exception:
        return text

@app.get("/")
def root():
    return {"status": "ok", "message": "AI Models API is running"}

# IMDB
@app.post("/imdb_model_predict/predict")
async def imdb_predict(item: TextIn):
    translated = await translate_text(item.text)
    x = preprocess(translated, imdb_vocab)
    with torch.no_grad():
        pred = imdb_model(x)
        label = torch.argmax(pred, dim=1).item()
    return {
        "class": "positive" if label == 1 else "negative",
        "original_text": item.text,
        "translated_text": translated,
    }


AGNEWS_LABELS = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

@app.post("/agnews_model_predict/predict")
async def agnews_predict(item: TextIn):
    translated = await translate_text(item.text)
    x = preprocess(translated, agnews_vocab)
    with torch.no_grad():
        pred = agnews_model(x)
        label = torch.argmax(pred, dim=1).item()
    return {
        "class": AGNEWS_LABELS[label],
        "original_text": item.text,
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
