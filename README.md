# Intelligent Customer Complaint Classification

A single-author project by **Jujhar Singh** that classifies complaint narratives with fine-tuned DistilBERT and recommends a support team using simple category rules.

## Colab notebook

Open [`notebooks/complaint_classification.ipynb`](notebooks/complaint_classification.ipynb) in Google Colab. Upload `complaints_processed.csv` as in the existing upload cell, then run the notebook from top to bottom. It includes EDA, stratified train/validation/test splits, fine-tuning, held-out metrics, model saving, prediction, and an interactive complaint form.

The data columns are `product` and `narrative`; the known labels are `credit_card`, `credit_reporting`, `debt_collection`, `mortgages_and_loans`, and `retail_banking`. A 50,000-row stratified sample is used by default for practical Colab training. Set `MAX_SAMPLES = 0` to use every usable row. A GPU runtime is recommended.

## Local scripts and app

Install packages with `pip install -r requirements.txt`. Place the CSV at `data/complaints_processed.csv`, then run EDA and training:

```bash
python eda.py --data data/complaints_processed.csv
python train.py --data data/complaints_processed.csv --output model --max-samples 50000
python evaluate.py --model model
```

Put the trained `model/` beside the inference/app files. Start the Streamlit app with `streamlit run app.py`, or the gradient-styled Gradio interface with `python gradio_app.py`.

## Data and model files

The CSV and trained model weights are not stored in this repository. Upload the CSV to Colab, and train the model from the notebook. The saved model folder contains the tokenizer, model weights/configuration, label mapping, and evaluation report.

## Note

This is an educational demonstration. Its predictions and generic recommendations should be reviewed by a person; confidence is not a guarantee of correctness.
