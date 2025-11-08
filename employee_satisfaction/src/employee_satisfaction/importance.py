import numpy as np
from torch.utils.data import DataLoader
from .dataset import TabularDataset
from .trainer import predict

def permutation_importance(model, X_val, y_val, n_repeats=3, batch_size=1024, device="cpu"):
    base_loader = DataLoader(TabularDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    base_pred, base_true = predict(model, base_loader, device=device)
    base_mse = float(((base_true - base_pred) ** 2).mean())

    importances = []
    for j in range(X_val.shape[1]):
        losses = []
        for _ in range(n_repeats):
            Xp = X_val.copy()
            np.random.shuffle(Xp[:, j])
            loader_p = DataLoader(TabularDataset(Xp, y_val), batch_size=batch_size, shuffle=False)
            p_pred, p_true = predict(model, loader_p, device=device)
            losses.append(float(((p_true - p_pred) ** 2).mean()))
        importances.append(np.mean(losses) - base_mse)
    return np.array(importances), base_mse
