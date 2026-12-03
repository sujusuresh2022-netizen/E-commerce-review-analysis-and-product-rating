# E-Commerce Review Analyzer & Product Rating Predictor

**Student:** Sujan KS (1AY25MC065)  
**Guide:** Prof. Sumit Singha Chowdhury  
**Institution:** Acharya Institute of Technology, Department of MCA

## 📌 Project Overview
An end-to-end Deep Learning application that analyzes e-commerce product reviews to predict sentiment (Positive, Neutral, Negative) and exact star ratings (1-5). The system features Aspect Extraction and LIME Explainability, deployed via an interactive Streamlit dashboard.

## 🚀 Key Achievements
- **Dataset:** 60,000 balanced reviews (Electronics, Cell Phones, Clothing) from Amazon Reviews 2023.
- **Data Integrity:** Fixed a 123-row data leakage bug using `GroupShuffleSplit`.
- **Main Model:** Advanced Multi-Task RoBERTa (Shared encoder + Sentiment Head + Rating Head).
- **Explainable AI:** Integrated LIME and Aspect Extraction.
- **Dashboard:** Professional dark-mode Streamlit app with Single and Batch processing.

## 📊 Final Results (Strict 15% Test Set)
| Model | Sentiment Macro-F1 | Neutral F1 | Rating MAE |
| :--- | :--- | :--- | :--- |
| Baseline (TF-IDF + LR) | 0.6138 | 0.3742 | 0.7694 |
| **Advanced Multi-Task RoBERTa** | **0.7250** | **0.4785** | **0.4998** |

## 📂 Repository Structure
- `app.py`: The Streamlit dashboard code.
- `notebooks/`: Jupyter notebooks for Phase 1 (Data) and Phase 2 (Baselines) and Phase 3 (RoBERTa Training).
- `data/test_reviews.csv`: Sample CSV for testing the batch processing feature.
- `results/`: Confusion matrices, word clouds, and baseline results.
- `synopsis/`: The approved project synopsis.

## ⚙️ How to Run Locally
1. Download the trained model `roberta_final_model.pth` from [https://drive.google.com/drive/folders/1ZDgSVZqkv3IggdBvDSwIY3P6LnZsR3rj] and place it in the root folder.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the dashboard: `streamlit run app.py`

## 🧠 Future Work
- Integration of a dedicated Sarcasm Detection dataset.
- Cloud deployment (AWS/Streamlit Cloud).
- Multilingual support (IndicBERT).



