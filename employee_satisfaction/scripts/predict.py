import os, argparse
import pandas as pd
from employee_satisfaction.inference import predict_satisfaction

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with rows to score (no target needed)")
    ap.add_argument("--artifacts", required=True, help="Folder containing preprocessing.json and model.pt")
    ap.add_argument("--out", required=True, help="Path to write scored CSV")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    preds = predict_satisfaction(
        df,
        os.path.join(args.artifacts, "preprocessing.json"),
        os.path.join(args.artifacts, "model.pt")
    )
    out = df.copy()
    out["satisfaction_level_pred"] = preds
    out.to_csv(args.out, index=False)
    print(f"Scored file written to: {os.path.abspath(args.out)}")

if __name__ == "__main__":
    main()
