from datetime import datetime
import pandas as pd
from torch import nn

def html_escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;")
             .replace("'", "&#39;"))

def arch_summary(model) -> str:
    parts = []
    for layer in model.net:
        if isinstance(layer, nn.Linear): parts.append(f"Linear({layer.in_features},{layer.out_features})")
        elif isinstance(layer, nn.BatchNorm1d): parts.append("BatchNorm1d")
        elif isinstance(layer, nn.ReLU): parts.append("ReLU")
        elif isinstance(layer, nn.Dropout): parts.append("Dropout")
    return " → ".join(parts)

def write_html_report(
    out_html_path: str,
    data_path: str,
    df_rows: int,
    target: str,
    num_cols, cat_cols,
    tmin: float, tmax: float,
    val_metrics: dict, test_metrics: dict,
    model, val_split: float, test_split: float,
    use_sigmoid: bool,
    ignored_cols=None
):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    arch_desc = arch_summary(model)
    ig = ", ".join(ignored_cols or [])
    ignored_block = f"<li><b>I.D. / ignored columns</b>: {ig}</li>" if ignored_cols else ""
    html = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Employee Satisfaction — Report</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body {{ font-family: Arial, sans-serif; line-height: 1.55; max-width: 980px; margin: 2rem auto; padding: 0 1rem; }}
 h1, h2, h3 {{ margin-top: 1.6rem; }}
 code, pre {{ background: #f5f5f5; padding: .2rem .4rem; border-radius: 4px; }}
 table {{ border-collapse: collapse; width: 100%; }}
 th, td {{ border: 1px solid #ddd; padding: .5rem; text-align: left; }}
 th {{ background: #f7f7f7; }}
 img {{ max-width: 100%; height: auto; border: 1px solid #e2e2e2; border-radius: 6px; }}
 .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }}
 .card {{ border: 1px solid #e3e3e3; border-radius: 8px; padding: 1rem; }}
 .muted {{ color: #666; }}
</style></head>
<body>
<h1>Summary - Model Run</h1>
<p class="muted">Generated on {html_escape(now_str)}</p>
<h2>Dataset</h2>
<ul>
  <li>File: <code>{html_escape(data_path)}</code></li>
  <li>Rows used: {df_rows}</li>
  <li>Target: <code>{html_escape(target)}</code>, range: {tmin:.4f}–{tmax:.4f}</li>
  <li>Numeric features: {len(num_cols)} — {html_escape(", ".join(num_cols))}</li>
  <li>Categorical features: {len(cat_cols)} — {html_escape(", ".join(cat_cols))}</li>
  <li>Split: Train {(1-val_split-test_split):.0%}, Val {val_split:.0%}, Test {test_split:.0%}</li>
</ul>
<h2>Model</h2>
<ul>
  <li>Architecture: {html_escape(arch_desc)}</li>
  <li>Loss: MSE; Optimizer: AdamW; Regularization: BatchNorm + Dropout;{" Output: Sigmoid-bounded [0,1]." if use_sigmoid else ""}</li>
  <li>Early stopping on val MSE; ReduceLROnPlateau</li>
</ul>
<h2>Training Diagnostics</h2>
<div class="grid">
  <div class="card"><h3>Learning Curve</h3><img src="learning_curve.png" alt="learning curve"></div>
  <div class="card"><h3>Permutation Importance</h3><img src="permutation_importance.png" alt="permutation importance"></div>
</div>
<h2>Evaluation</h2>
<table>
  <thead><tr><th>Split</th><th>MSE</th><th>RMSE</th><th>MAE</th><th>R²</th></tr></thead>
  <tbody>
    <tr><td>Validation</td><td>{val_metrics["MSE"]:.6f}</td><td>{val_metrics["RMSE"]:.6f}</td><td>{val_metrics["MAE"]:.6f}</td><td>{val_metrics["R2"]:.6f}</td></tr>
    <tr><td>Test</td><td>{test_metrics["MSE"]:.6f}</td><td>{test_metrics["RMSE"]:.6f}</td><td>{test_metrics["MAE"]:.6f}</td><td>{test_metrics["R2"]:.6f}</td></tr>
  </tbody>
</table>
<div class="grid" style="margin-top:1rem;">
  <div class="card"><h3>Predicted vs Actual (Test)</h3><img src="pred_vs_actual_test.png" alt="Pred vs Actual"></div>
  <div class="card">
    <h3>Residuals (Test)</h3>
    <img src="residual_hist_test.png" alt="Residual histogram" style="margin-bottom:.5rem;">
    <img src="residuals_vs_predicted_test.png" alt="Residuals vs Predicted">
  </div>
</div>
<h2>Artifacts</h2>
<ul>
  <li>model.pt, preprocessing.json</li>
  <li>permutation_importance_top.csv</li>
  <li>figures: learning_curve.png, pred_vs_actual_test.png, residual_hist_test.png, residuals_vs_predicted_test.png, permutation_importance.png</li>
</ul>
<ul>
  <li>File: <code>{html_escape(data_path)}</code></li>
  <li>Rows used: {df_rows}</li>
  <li>Target: <code>{html_escape(target)}</code>, range: {tmin:.4f}–{tmax:.4f}</li>
  <li>Numeric features: {len(num_cols)} — {html_escape(", ".join(num_cols))}</li>
  <li>Categorical features: {len(cat_cols)} — {html_escape(", ".join(cat_cols))}</li>
  {ignored_block}
  <li>Split: Train {(1-val_split-test_split):.0%}, Val {val_split:.0%}, Test {test_split:.0%}</li>
</ul>
</body></html>"""
    with open(out_html_path, "w", encoding="utf-8") as f:
        f.write(html)
