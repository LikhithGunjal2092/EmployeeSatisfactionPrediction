import os, json, argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from employee_satisfaction.config import TrainConfig
from employee_satisfaction.utils import set_seed, infer_column_types, train_val_test_split
from employee_satisfaction.preprocessing import (
    basic_impute,
    StandardScalerNP,
    one_hot_encode,
    add_basic_interactions, 
    save_prep
)
from employee_satisfaction.dataset import TabularDataset
from employee_satisfaction.model import MLPRegressor
from employee_satisfaction.trainer import train_model, predict
from employee_satisfaction.metrics import regression_metrics
from employee_satisfaction.importance import permutation_importance
from employee_satisfaction.plots import learning_curve, pred_vs_actual, residuals, permutation_importance_plot
from employee_satisfaction.report import write_html_report
from employee_satisfaction.utils import (
    set_seed, infer_column_types, train_val_test_split,
    find_identifier_like_columns
)
def main():


    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to Employee_Attrition.csv (must contain 'satisfaction_level')")
    ap.add_argument("--out", default="./outputs", help="Output directory")

    # NEW refinement toggles
    ap.add_argument("--loss", default="mse", choices=["mse", "mae", "huber"], help="Regression loss")
    ap.add_argument("--huber-delta", type=float, default=0.1, dest="huber_delta", help="Delta for Huber loss")
    ap.add_argument("--dropout", type=float, default=0.2, help="Dropout rate in MLP")
    ap.add_argument("--output-activation", default="auto", choices=["auto","sigmoid","none"],
                    help="Final activation. 'auto' uses sigmoid if target observed ∈ [0,1].")
    ap.add_argument("--interactions", default="none", choices=["none","basic"], help="Add feature interactions")
    args = ap.parse_args()


    os.makedirs(args.out, exist_ok=True)
    cfg = TrainConfig()
    set_seed(cfg.random_state)

    df = pd.read_csv(args.data)
    target = "satisfaction_level"
    df = df.dropna(subset=[target]).reset_index(drop=True)

    # Optional interactions
    if args.interactions == "basic":
        df = add_basic_interactions(df)

    extra_ignores = ["emp_id"]  
    drop_cols = find_identifier_like_columns(df, target, extra_ignores=extra_ignores)

    if drop_cols:
        print(f"[info] dropping identifier-like columns: {drop_cols}")
        df = df.drop(columns=drop_cols)

    
    if target not in df.columns:
        # try common variant
        possible = [c for c in df.columns if c.lower().replace(" ", "_") in {"satisfaction_level", "satisfaction"}]
        if possible:
            df = df.rename(columns={possible[0]: target})
        else:
            raise ValueError(f"'{target}' not found in columns: {list(df.columns)}")
    df = df.dropna(subset=[target]).reset_index(drop=True)

    num_cols, cat_cols = infer_column_types(df, target)
    df_imp = basic_impute(df, num_cols, cat_cols)

    train_df, val_df, test_df = train_val_test_split(df_imp, test_frac=cfg.test_split, val_frac=cfg.val_split, random_state=cfg.random_state)
    train_df_enc, val_df_enc, test_df_enc, cat_categories = one_hot_encode(train_df, val_df, test_df, cat_cols)

    scaler = StandardScalerNP()
    train_df_enc = scaler.fit_transform(train_df_enc, num_cols)
    val_df_enc   = scaler.transform(val_df_enc)
    test_df_enc  = scaler.transform(test_df_enc)

    feature_cols = [c for c in train_df_enc.columns if c != target]
    X_train = train_df_enc[feature_cols].to_numpy().astype(np.float32)
    y_train = train_df_enc[target].to_numpy().astype(np.float32)
    X_val   = val_df_enc[feature_cols].to_numpy().astype(np.float32)
    y_val   = val_df_enc[target].to_numpy().astype(np.float32)
    X_test  = test_df_enc[feature_cols].to_numpy().astype(np.float32)
    y_test  = test_df_enc[target].to_numpy().astype(np.float32)

    y_all = df_imp[target].astype(float).to_numpy()
    tmin, tmax = float(np.min(y_all)), float(np.max(y_all))
    auto_sigmoid = (tmin >= 0.0) and (tmax <= 1.0 + 1e-6)
    use_sigmoid = (args.output_activation == "sigmoid") or (args.output_activation == "auto" and auto_sigmoid)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    in_dim = X_train.shape[1]
    hidden_dims = (max(64, in_dim//2), max(32, in_dim//4), max(16, in_dim//8))
    model = MLPRegressor(
        in_dim=in_dim,
        hidden_dims=hidden_dims,
        dropout=args.dropout,           # <— NEW
        use_batchnorm=True,
        output_activation=(torch.sigmoid if use_sigmoid else None)
    )

    train_loader = DataLoader(TabularDataset(X_train, y_train), batch_size=cfg.batch_size, shuffle=True)
    val_loader   = DataLoader(TabularDataset(X_val, y_val), batch_size=cfg.batch_size, shuffle=False)
    test_loader  = DataLoader(TabularDataset(X_test, y_test), batch_size=cfg.batch_size, shuffle=False)

    model, history = train_model(
        model, train_loader, val_loader,
        max_epochs=cfg.max_epochs, lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay, patience=cfg.patience, device=device,
        loss=args.loss, huber_delta=args.huber_delta
    )

    # Metrics
    y_pred_val, y_true_val = predict(model, val_loader, device=device)
    y_pred_test, y_true_test = predict(model, test_loader, device=device)
    val_metrics = regression_metrics(y_true_val, y_pred_val)
    test_metrics = regression_metrics(y_true_test, y_pred_test)

    # Plots
    learning_curve(history, os.path.join(args.out, "learning_curve.png"))
    pred_vs_actual(y_true_test, y_pred_test, os.path.join(args.out, "pred_vs_actual_test.png"))
    residuals(y_true_test, y_pred_test,
              os.path.join(args.out, "residual_hist_test.png"),
              os.path.join(args.out, "residuals_vs_predicted_test.png"))

    # Importance
    perm_importances, base_mse = permutation_importance(model, X_val, y_val, n_repeats=3, device=device)
    
    imp_df = pd.DataFrame({"feature": feature_cols, "importance_mse_increase": perm_importances})
    imp_df_sorted = imp_df.sort_values("importance_mse_increase", ascending=False).head(25).reset_index(drop=True)
    imp_csv = os.path.join(args.out, "permutation_importance_top.csv")
    imp_df_sorted.to_csv(imp_csv, index=False)
    permutation_importance_plot(imp_df_sorted, os.path.join(args.out, "permutation_importance.png"))

    # Save artifacts
    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    save_prep(os.path.join(args.out, "preprocessing.json"),
          num_cols, cat_cols, cat_categories, feature_cols, scaler,
          (tmin, tmax), use_sigmoid)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"validation": val_metrics, "test": test_metrics}, f, indent=2)

    # Report
    write_html_report(
        out_html_path=os.path.join(args.out, "project_report_employee_satisfaction.html"),
        data_path=args.data,
        df_rows=len(df),
        target=target,
        num_cols=num_cols,
        cat_cols=cat_cols,
        tmin=tmin, tmax=tmax,
        val_metrics=val_metrics, test_metrics=test_metrics,
        model=model,
        val_split=cfg.val_split, test_split=cfg.test_split,
        use_sigmoid=use_sigmoid,
        ignored_cols=drop_cols 
    )

    print("\n=== DONE ===")
    print(f"Artifacts saved to: {os.path.abspath(args.out)}")

if __name__ == "__main__":
    main()
