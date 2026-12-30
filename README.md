# E-Commerce Review Analyzer & Product Rating Predictor

**Student:** Sujan K S (1AY25MC065)  
**Guide:** Prof. Sumit Singha Chowdhury  
**Institution:** Acharya Institute of Technology, Department of MCA

## Project Overview
An end-to-end deep-learning application that analyzes e-commerce product reviews and
predicts three-class sentiment (Negative, Neutral, Positive) and five-class star rating
(1–5) from a single shared RoBERTa encoder. The system includes aspect extraction,
keyword highlighting, rating–review mismatch flagging, and an interactive Streamlit
dashboard.

## Dataset
- Amazon Reviews 2023: 450,000 raw reviews streamed, 60,000 balanced, 59,897 after
  leakage-aware grouping
- Categories: Electronics, Cell Phones and Accessories, Clothing Shoes and Jewelry
- Split: 41,927 train, 8,985 validation, 8,985 test
- Additional zero-shot evaluation: Flipkart Summary column (205,038 reviews)

## Final Results (Configuration B, 3 seeds, ddof=1)

| Model | Macro-F1 | Neutral F1 | Rating MAE |
|---|---|---|---|
| TF-IDF + LR | 0.614 | 0.374 | 0.769 |
| TF-IDF + Linear SVM | 0.589 | 0.317 | 0.841 |
| RoBERTa single-task (sent.) | 0.7077 ± 0.0023 | 0.4382 ± 0.0050 | — |
| RoBERTa single-task (rating) | — | — | 0.5283 ± 0.0232 |
| **RoBERTa multi-task (Configuration B)** | **0.6945 ± 0.0186** | **0.3992 ± 0.0589** | **0.5267 ± 0.0042** |

## Additional Evaluation (Guide Feedback Points 1–7)

| Experiment | Result |
|---|---|
| Leave-one-category-out macro-F1 | 0.7252 (Clothing), 0.7195 (Cell Phones), 0.7283 (Electronics) |
| Leave-one-category-out MAE | 0.5284, 0.4852, 0.4865 |
| Flipkart Summary zero-shot | Macro-F1 0.7190, Neutral F1 0.4112, MAE 0.5059 |
| Bootstrap 95% CI (seed 42, M − S) | Macro-F1 −0.0024 [−0.0103, 0.0058] (NS); Neutral F1 +0.0044 [−0.0128, 0.0221] (NS); MAE +0.0236 [0.0119, 0.0347] (S) |
| Sarcasm held-out (20k) | Detection rate 35.3% (reported as limitation) |

NS = not statistically significant; S = statistically significant.

## Repository Structure
- `app.py` — Streamlit dashboard
- `.streamlit/config.toml` — theme configuration
- `notebooks/` — Phase 1–4 notebooks (data, baselines, RoBERTa, LIME)
- `data/test_reviews.csv` — batch sample CSV
- `results/` — result CSVs, confusion matrices, word clouds, LIME HTML
- `synopsis/Synopsis.docx` — approved synopsis

## How to Run Locally
1. Download `roberta_final_model.pth` from
   https://drive.google.com/drive/folders/1ZDgSVZqkv3IggdBvDSwIY3P6LnZsR3rj
   and place it in the root folder.
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

## Model Architecture
RoBERTa-base shared encoder with two heads:
- Sentiment head: `[CLS]` token → Linear(768, 3)
- Rating head: masked mean pooling → Linear(768, 5)

## Future Work
- Dedicated sarcasm detection dataset
- Cloud deployment (Streamlit Cloud / Hugging Face Spaces)
- Multilingual support (IndicBERT)
