import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple
from torch.utils.data import DataLoader

def _make_criterion(loss: str, huber_delta: float) -> nn.Module:
    loss = loss.lower()
    if loss == "mse":
        return nn.MSELoss()
    if loss == "mae":
        return nn.L1Loss()
    if loss == "huber":
        # beta=delta in newer PyTorch, fallback to default if not available
        try:
            return nn.SmoothL1Loss(beta=huber_delta)
        except TypeError:
            return nn.SmoothL1Loss()
    raise ValueError(f"Unknown loss: {loss}")


def train_model(model, train_loader: DataLoader, val_loader: DataLoader,
                max_epochs=150, lr=1e-3, weight_decay=1e-4, patience=20,
                device="cpu", loss: str = "mse", huber_delta: float = 0.1,
                scheduler_patience: int = 5, scheduler_factor: float = 0.5):
    criterion = _make_criterion(loss, huber_delta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=scheduler_factor, patience=scheduler_patience
    )

    model.to(device)
    best_val, best_state, epochs_no_improve = float("inf"), None, 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, max_epochs+1):
        model.train()
        train_losses = []
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(Xb)
            loss_val = criterion(preds, yb)
            loss_val.backward()
            optimizer.step()
            train_losses.append(loss_val.item())

        model.eval(); val_losses = []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                preds = model(Xb)
                loss_val = criterion(preds, yb)
                val_losses.append(loss_val.item())

        import numpy as _np
        train_loss = float(_np.mean(train_losses)) if train_losses else float("nan")
        val_loss = float(_np.mean(val_losses)) if val_losses else float("nan")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history

def predict(model, loader: DataLoader, device="cpu"):
    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(device)
            pb = model(Xb).cpu().numpy().reshape(-1)
            preds.append(pb)
            ys.append(yb.numpy().reshape(-1))
    import numpy as np
    return np.concatenate(preds), np.concatenate(ys)
