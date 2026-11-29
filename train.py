"""Member 1: train and evaluate a DistilBERT complaint classifier.

Example (Colab GPU): python train.py --data data/complaints_processed.csv --output model --max-samples 50000
For the complete dataset omit --max-samples; training then takes substantially longer.
"""
from __future__ import annotations
import argparse, json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer,
                          TrainingArguments, DataCollatorWithPadding, set_seed)

MODEL_NAME = "distilbert/distilbert-base-uncased"

class ComplaintDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = list(map(int, labels))
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
        return item

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/complaints_processed.csv")
    ap.add_argument("--output", default="model")
    ap.add_argument("--max-samples", type=int, default=50000, help="Use 0 for all rows; sampling is stratified")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-test-predictions", action="store_true")
    args = ap.parse_args()
    set_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    df = pd.read_csv(args.data)
    required = {"product", "narrative"}
    if not required.issubset(df.columns):
        raise ValueError(f"Expected columns {sorted(required)}, found {list(df.columns)}")
    df = df[["product", "narrative"]].dropna()
    df["product"] = df["product"].astype(str).str.strip()
    df["narrative"] = df["narrative"].astype(str).str.strip()
    df = df[(df.product != "") & (df.narrative != "")].drop_duplicates()
    if args.max_samples and len(df) > args.max_samples:
        df, _ = train_test_split(df, train_size=args.max_samples, stratify=df.product, random_state=args.seed)
    labels = sorted(df.product.unique())
    label2id = {v:i for i,v in enumerate(labels)}
    y = df.product.map(label2id).to_numpy()
    train_idx, rest_idx = train_test_split(np.arange(len(df)), test_size=.2, stratify=y, random_state=args.seed)
    val_idx, test_idx = train_test_split(rest_idx, test_size=.5, stratify=y[rest_idx], random_state=args.seed)
    texts = df.narrative.tolist()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels), id2label={i:v for v,i in label2id.items()}, label2id=label2id)
    ds = {"train": ComplaintDataset([texts[i] for i in train_idx], y[train_idx], tokenizer, args.max_length),
          "val": ComplaintDataset([texts[i] for i in val_idx], y[val_idx], tokenizer, args.max_length),
          "test": ComplaintDataset([texts[i] for i in test_idx], y[test_idx], tokenizer, args.max_length)}
    def metrics(p):
        pred = np.argmax(p.predictions, axis=1)
        pr, rc, f1, _ = precision_recall_fscore_support(p.label_ids, pred, average="macro", zero_division=0)
        return {"accuracy": accuracy_score(p.label_ids,pred), "precision_macro":pr,"recall_macro":rc,"f1_macro":f1}
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate, weight_decay=.01, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1_macro", greater_is_better=True,
        save_total_limit=2, report_to="none", logging_steps=100, fp16=torch.cuda.is_available())
    trainer = Trainer(model=model, args=training_args, train_dataset=ds["train"], eval_dataset=ds["val"],
                      processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics)
    trainer.train()
    result = trainer.predict(ds["test"])
    pred = np.argmax(result.predictions, axis=1)
    names = [labels[i] for i in range(len(labels))]
    report = classification_report(y[test_idx], pred, labels=list(range(len(labels))), target_names=names,
                                   output_dict=True, zero_division=0)
    trainer.save_model(str(out)); tokenizer.save_pretrained(str(out))
    (out / "label_mapping.json").write_text(json.dumps({"label2id":label2id,"id2label":{i:v for i,v in enumerate(labels)}},indent=2),encoding="utf-8")
    (out / "classification_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (out / "confusion_matrix.json").write_text(json.dumps(confusion_matrix(y[test_idx],pred).tolist()),encoding="utf-8")
    if args.save_test_predictions:
        pd.DataFrame({"text":[texts[i] for i in test_idx],"true_label":[labels[i] for i in y[test_idx]],
                      "predicted_label":[labels[i] for i in pred]}).to_csv(out / "test_predictions.csv",index=False)
    print(json.dumps({"rows":len(df),"labels":labels,"test_metrics":metrics(result),"saved_to":str(out)},indent=2))
if __name__ == "__main__": main()
