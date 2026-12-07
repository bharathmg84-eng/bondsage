import re
import numpy as np
import pdfplumber, torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from pathlib import Path

# Local model folder (used on your laptop if it exists); otherwise the model is
# downloaded from Hugging Face.
HF_MODEL_ID = "bharathmg685/bondsage-finbert-v2"
_LOCAL_MODEL = Path(__file__).resolve().parent / "outputs" / "finbert_v2" / "final_model"
MODEL_PATH = str(_LOCAL_MODEL) if _LOCAL_MODEL.exists() else HF_MODEL_ID
LABELS = ['hawkish', 'dovish', 'neutral']

def extract_text(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text

def clean_text(text):
    idx = text.find("Minutes of the Monetary Policy Committee")
    if idx != -1:
        text = text[idx:]
    text = re.sub(r'\n\d{1,3}\n', '\n', text)
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def split_sentences(text):
    text = re.sub(r'\bDr\.\s', 'Dr_PLACEHOLDER_ ', text)
    text = re.sub(r'\bProf\.\s', 'Prof_PLACEHOLDER_ ', text)
    text = re.sub(r'\bShri\.\s', 'Shri_PLACEHOLDER_ ', text)
    text = re.sub(r'\bSmt\.\s', 'Smt_PLACEHOLDER_ ', text)
    text = re.sub(r'\bNo\.\s', 'No_PLACEHOLDER_ ', text)
    text = re.sub(r'\s\d{1,3}\.\s', ' ', text)
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    sentences = [s.replace('Dr_PLACEHOLDER_', 'Dr.').replace('Prof_PLACEHOLDER_', 'Prof.')
                  .replace('Shri_PLACEHOLDER_', 'Shri.').replace('Smt_PLACEHOLDER_', 'Smt.')
                  .replace('No_PLACEHOLDER_', 'No.') for s in sentences]
    return [s.strip() for s in sentences if len(s.strip()) > 20]

_cache = {}
def load_model(path=MODEL_PATH):
    if 'm' not in _cache:
        tok = AutoTokenizer.from_pretrained(path)
        mod = AutoModelForSequenceClassification.from_pretrained(path)
        mod.eval()
        _cache['m'] = (tok, mod)
    return _cache['m']

def score_sentences(sentences, batch_size=32):
    tok, mod = load_model()
    probs = []
    for i in range(0, len(sentences), batch_size):
        batch = tok(sentences[i:i+batch_size], padding=True, truncation=True,
                    max_length=96, return_tensors="pt")
        with torch.no_grad():
            out = mod(**batch)
        probs.extend(F.softmax(out.logits, dim=-1).numpy())
    return np.array(probs)

def score_pdf(pdf_path):
    sents = split_sentences(clean_text(extract_text(pdf_path)))
    p = score_sentences(sents)
    labels = [LABELS[k] for k in p.argmax(axis=1)]
    return {'n_sentences': len(sents),
            'tone_score': float((p[:, 0] - p[:, 1]).mean()),
            'hawkish_share': round(labels.count('hawkish') / len(labels), 3),
            'dovish_share': round(labels.count('dovish') / len(labels), 3)}
