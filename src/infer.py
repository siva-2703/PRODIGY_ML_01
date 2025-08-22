import argparse, os
import pandas as pd
import numpy as np
import joblib

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to CSV with at least the training columns")
    ap.add_argument("--model", required=True, help="Path to saved pipeline .pkl")
    args = ap.parse_args()

    model = joblib.load(args.model)
    df = pd.read_csv(args.csv)
    # Columns used during training; adjust if you change features
    features_num = ['GrLivArea','TotalBsmtSF','BedroomAbvGr','FullBath','GarageArea','YearBuilt','OverallQual']
    features_cat = ['Neighborhood']
    cols = features_num + features_cat
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns needed for inference: {missing}")

    X = df[cols].copy()
    preds_log = model.predict(X)
    preds = np.expm1(preds_log)  # back-transform
    out = pd.DataFrame({"Prediction_SalePrice": preds})
    out_path = "predictions.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path}")

if __name__ == "__main__":
    main()
