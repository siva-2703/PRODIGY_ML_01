# PRODIGY_ML_01 — House Price Prediction (Linear Regression + Baselines)

This repository contains **Task-01** of my Machine Learning internship at Prodigy InfoTech: 
a house price prediction model using Linear Regression and tree-based baselines.

## 🔧 Tech Stack
- Python 3.8+
- pandas, numpy, scikit-learn, matplotlib, seaborn, joblib

## 📦 Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 📥 Dataset (Kaggle)
Competition: *House Prices: Advanced Regression Techniques*  
Dataset page: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data

**Do not** push the dataset to GitHub. Instead, download locally with Kaggle CLI:
```bash
pip install kaggle
# Place kaggle.json at ~/.kaggle/kaggle.json and set 600 perms
kaggle competitions download -c house-prices-advanced-regression-techniques -p ./data
unzip ./data/house-prices-advanced-regression-techniques.zip -d ./data
```

Expected files after unzip:
```
./data/train.csv
./data/test.csv
```

## ▶️ Run
- Open the notebook: `notebooks/task01_house_prices.ipynb`
- Ensure `./data/train.csv` exists.
- Run all cells. The best model pipeline will be saved to `./models/house_price_best_model.pkl`.

### Quick inference
After training, run:
```bash
python src/infer.py --csv ./data/train.csv --model ./models/house_price_best_model.pkl
```

## 📊 What’s inside
- End-to-end pipeline: preprocessing (impute/scale/one-hot), model training, evaluation (RMSE, R² on original scale), feature importances.
- Baselines: LinearRegression, Ridge, RandomForest (+ GridSearchCV for RF).

## 📝 Report & Post
- `reports/summary_template.md` — 1–2 page report template.
- `linked_in_post.md` — copy/paste for your mandatory LinkedIn post.

## 🐛 Notes
- Target uses `log1p(SalePrice)` for stability; predictions are back-transformed for reporting.
- You can extend features (LotArea, YearRemodAdd, GarageCars, etc.) and try XGBoost/LightGBM for higher scores.

## 📄 License
MIT
