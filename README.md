# Intelligent Customer Complaint Classification

This project classifies complaint narratives into five `product` categories with a fine-tuned DistilBERT model and displays a rule-based support recommendation.

## Dataset and existing Colab work

The supplied archive contains `complaints_processed.csv` with columns `product` and `narrative`. Upload that CSV to Colab as shown in the original notebook; this repository intentionally does not store the large dataset or trained model weights. The notebooks expect the CSV at `/content/complaints_processed.csv`. The screenshot shows the initial Colab setup/upload cell; keep those existing cells unchanged. These scripts continue from that state and can also be copied into the notebook or run locally.

Labels found in the archive: `credit_card`, `credit_reporting`, `debt_collection`, `mortgages_and_loans`, and `retail_banking`.

## Member 1 — data, EDA, training and evaluation

1. Install dependencies: `pip install -r requirements.txt`.
2. Inspect data and create plots: `python member1/eda.py --data data/complaints_processed.csv`.
3. Train a stratified 50,000-row sample: `python member1/train.py --data data/complaints_processed.csv --output member2/model --max-samples 50000`.
4. For all usable rows, pass `--max-samples 0`. A GPU runtime is strongly recommended; full-dataset fine-tuning can take a long time and require substantial GPU memory.
5. Evaluation is performed on a stratified held-out test split. The model folder contains the tokenizer, model weights/config, `label_mapping.json`, `classification_report.json`, and `confusion_matrix.json`. View summary metrics with `python member1/evaluate.py --model member2/model`.

The data is already heavily normalized/cleaned in the supplied CSV. Do not apply stopword removal or stemming: Transformer tokenizers need normal sentence context. The training script only drops blank rows and duplicate records, and truncates token sequences at 256 tokens (configurable).

## Handoff

Member 1 gives Member 2 the complete `model/` folder produced by training. The folder contains its own label mapping and tokenizer, so no separate pickle encoder is needed. Keep `resolutions.json` keys identical to model labels.

## Member 2 — inference and application

The training command above saves `model/` beside the Member 2 code. Launch the Streamlit app with:

```bash
streamlit run member2/app.py
```

`predict.py` exports `predict(text)` and `predict_with_resolution(text)`. Empty text is rejected; labels without a configured rule receive a generic support fallback. Confidence is the maximum softmax probability and should not be interpreted as a guarantee of correctness.

For a gradient-styled interactive interface, run `python member2/gradio_app.py`. In Colab, use `!python member2/gradio_app.py`; Gradio will display a link to the interface.

## Colab quick start

Upload or mount the CSV, install packages with `!pip install -r requirements.txt`, and run the scripts with `!python ...`. For GPU, select **Runtime → Change runtime type → T4 GPU** (if available). A realistic sequence is:

```text
!python member1/eda.py --data complaints_processed.csv
!python member1/train.py --data complaints_processed.csv --output member2/model --max-samples 50000
!python member2/gradio_app.py
```

To use the app in a hosted notebook, expose Streamlit using an approved tunnel or run it locally; do not put access tokens in the notebook.

## Important limitations

This is a student demonstration, not a production decision system. The dataset is imbalanced and model recommendations should be reviewed by a person. Resolution text is generic guidance, not financial or legal advice. Evaluate per-class scores before making claims about performance.
