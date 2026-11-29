"""Member 2: reusable model inference and resolution lookup."""
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DEFAULT_MODEL = Path(__file__).resolve().parent / "model"
RESOLUTIONS_FILE = Path(__file__).resolve().parent / "resolutions.json"
_cache = {}

def load_model(model_dir=DEFAULT_MODEL):
    key = str(Path(model_dir).resolve())
    if key not in _cache:
        path = Path(key)
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        _cache[key] = tokenizer, model, device
    return _cache[key]

def predict(text, model_dir=DEFAULT_MODEL, max_length=256):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a non-empty complaint.")
    tokenizer, model, device = load_model(model_dir)
    inputs = tokenizer(text.strip(), return_tensors="pt", truncation=True, max_length=max_length).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    idx = int(torch.argmax(probs).item())
    label = model.config.id2label.get(idx, str(idx))
    return {"category": label, "confidence": float(probs[idx]), "probabilities": {
        model.config.id2label.get(i, str(i)): float(p) for i,p in enumerate(probs)}}

def recommend(category, resolutions_file=RESOLUTIONS_FILE):
    path = Path(resolutions_file)
    mapping = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return mapping.get(category, {"department":"Customer Support", "resolution":"A support specialist will review your complaint and contact you with next steps."})

def predict_with_resolution(text, model_dir=DEFAULT_MODEL, resolutions_file=RESOLUTIONS_FILE):
    result = predict(text, model_dir)
    result["recommendation"] = recommend(result["category"], resolutions_file)
    return result
