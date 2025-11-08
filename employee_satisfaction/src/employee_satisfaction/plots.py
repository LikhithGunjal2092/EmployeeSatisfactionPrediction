import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def learning_curve(history, out_path: str):
    plt.figure(figsize=(7,4.5))
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.xlabel("epoch"); plt.ylabel("mse loss"); plt.title("learning curve"); plt.legend()
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()

def pred_vs_actual(y_true, y_pred, out_path: str):
    plt.figure(figsize=(5.5,5.5))
    plt.scatter(y_true, y_pred, s=10, alpha=0.7)
    mn, mx = float(min(np.min(y_true), np.min(y_pred))), float(max(np.max(y_true), np.max(y_pred)))
    plt.plot([mn, mx], [mn, mx])
    plt.xlabel("actual"); plt.ylabel("predicted"); plt.title("predicted vs actual (test)")
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()

def residuals(y_true, y_pred, hist_path: str, vs_pred_path: str):
    res = y_true - y_pred
    plt.figure(figsize=(7,4.5))
    plt.hist(res, bins=30)
    plt.xlabel("residual (actual - predicted)"); plt.ylabel("count")
    plt.title("residual distribution (test)")
    plt.tight_layout(); plt.savefig(hist_path, dpi=150); plt.close()

    plt.figure(figsize=(7,4.5))
    plt.scatter(y_pred, res, s=10, alpha=0.7)
    plt.axhline(0.0); plt.xlabel("predicted"); plt.ylabel("residual")
    plt.title("residuals vs predicted (test)")
    plt.tight_layout(); plt.savefig(vs_pred_path, dpi=150); plt.close()

def permutation_importance_plot(imp_df_sorted: pd.DataFrame, out_path: str):
    plt.figure(figsize=(8, max(3, 0.3 * len(imp_df_sorted))))
    plt.barh(imp_df_sorted["feature"][::-1], imp_df_sorted["importance_mse_increase"][::-1])
    plt.xlabel("mse increase when shuffled"); plt.title("permutation importance (validation)")
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
