# E-Commerce Review Analyzer & Product Rating Predictor

**Student:** Sujan KS (1AY25MC065)  
**Guide:** Prof. Sumit Singha Chowdhury  
**Institution:** Acharya Institute of Technology, Department of MCA

## 📌 Project Overview
An end-to-end Deep Learning application that analyzes e-commerce product reviews to predict sentiment (Positive, Neutral, Negative) and exact star ratings (1-5). The system features Aspect Extraction and LIME Explainability, deployed via an interactive Streamlit dashboard.

## 🚀 Key Achievements
- **Dataset:** 60,000 balanced Amazon reviews (Electronics, Cell Phones, Clothing) + 180,000 Flipkart reviews + 20,000 Sarcasm reviews.
- **Data Integrity:** Fixed a 123-row data leakage bug using `GroupShuffleSplit`.
- **Main Model:** Advanced Multi-Task RoBERTa (Shared encoder + Sentiment Head + Rating Head).
- **Explainable AI:** Integrated LIME and Aspect Extraction.
- **Dashboard:** Professional dark-mode Streamlit app with Single and Batch processing.

## 📊 Final Results (Strict 15% Test Set)

| Model | Sentiment Macro-F1 | Neutral F1 | Rating MAE |
| :--- | :--- | :--- | :--- |
| Baseline (TF-IDF + LR) | 0.6138 | 0.3742 | 0.7694 |
| Single-Task Sentiment | 0.7141 | 0.4506 | — |
| Single-Task Rating | — | — | 0.5065 |
| **Advanced Multi-Task RoBERTa** | **0.7250** | **0.4785** | **0.4998** |

### Guide Feedback Results (Points 1-7)

| Experiment | Result |
| :--- | :--- |
| **Cross-Category Generalisation (Leave-One-Out)** | F1: ~0.72 across all 3 unseen categories |
| **Flipkart Zero-Shot Test** | F1: 0.5593 \| MAE: 0.5804 |
| **Sarcasm Detection (20k Held-Out)** | Detection Rate: 35.3% |
| **3 Random Seeds (Statistical Significance)** | Macro-F1: **0.6945 ± 0.0152** \| MAE: **0.5267 ± 0.0034** |

## 📂 Repository Structure
- `app.py`: The Streamlit dashboard code.
- `.streamlit/config.toml`: Dashboard theme configuration.
- `notebooks/`: Jupyter notebooks for Phase 1-4 (Data, Baselines, RoBERTa, LIME).
- `data/`: Sample CSVs for testing.
- `results/`: Confusion matrices, word clouds, and ablation results.
- `synopsis/`: The approved project synopsis.

## ⚙️ How to Run Locally
1. Download the trained model `roberta_final_model.pth` from [https://drive.google.com/drive/folders/1ZDgSVZqkv3IggdBvDSwIY3P6LnZsR3rj](https://drive.google.com/drive/folders/1ZDgSVZqkv3IggdBvDSwIY3P6LnZsR3rj) and place it in the root folder.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the dashboard: `streamlit run app.py`

## 🧠 Future Work
- Integration of a dedicated Sarcasm Detection dataset.
- Cloud deployment (AWS/Streamlit Cloud).
- Multilingual support (IndicBERT).

