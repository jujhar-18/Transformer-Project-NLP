"""Print the saved held-out test metrics produced by train.py."""
import argparse, json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--model",default="model"); args=ap.parse_args()
    p=Path(args.model)/"classification_report.json"
    if not p.exists(): raise SystemExit(f"No report found at {p}; run train.py first.")
    report=json.loads(p.read_text(encoding="utf-8"))
    for key in ("accuracy","macro avg","weighted avg"):
        if key in report: print(f"{key}: {report[key]}")
    print(f"Full per-class report: {p}")
if __name__=="__main__": main()
