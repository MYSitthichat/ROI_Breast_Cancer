"""Training loop for single-branch and dual-branch mammography models."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..metrics.classification import compute_metrics, roc_points
from ..train.losses import class_weights_from_labels, weighted_bce_loss
from ..utils.logits import flatten_logits


def _move_batch(x, device: torch.device):
    if isinstance(x, (tuple, list)):
        return tuple(t.to(device) for t in x)
    return x.to(device)


def _forward(model: torch.nn.Module, x) -> torch.Tensor:
    if isinstance(x, (tuple, list)):
        return model(x[0], x[1])
    return model(x)


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        max_epochs: int = 50,
        patience: int = 10,
        max_train_batches: int | None = None,
        max_val_batches: int | None = None,
        show_progress: bool = False,
        train_labels: np.ndarray | pd.Series | None = None,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.max_epochs = max_epochs
        self.patience = patience
        self.max_train_batches = max_train_batches
        self.max_val_batches = max_val_batches
        self.show_progress = show_progress

        if train_labels is None:
            train_labels = np.array(
                [int(train_loader.dataset.df.iloc[i]["label"]) for i in range(len(train_loader.dataset))],
                dtype=int,
            )
        weights = class_weights_from_labels(np.asarray(train_labels)).to(device)
        self.criterion = weighted_bce_loss(weights)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", patience=3, factor=0.5
        )

        self.history: list[dict] = []
        self.best_val_loss = float("inf")
        self.best_state: dict | None = None
        self.epochs_without_improve = 0

    def _run_epoch(self, loader: DataLoader, train: bool, max_batches: int | None) -> tuple[float, dict, float]:
        self.model.train(train)
        losses: list[float] = []
        ys: list[float] = []
        ps: list[float] = []
        t0 = time.perf_counter()

        iterator = loader
        if self.show_progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(loader, desc="train" if train else "val", leave=False)
            except ImportError:
                pass

        for i, (x, y, _) in enumerate(iterator):
            if max_batches is not None and i >= max_batches:
                break
            x = _move_batch(x, self.device)
            y = y.to(self.device)
            with torch.set_grad_enabled(train):
                logits = flatten_logits(_forward(self.model, x))
                loss = self.criterion(logits, y)
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
            losses.append(float(loss.item()))
            prob = torch.sigmoid(logits).detach().cpu().numpy()
            ys.extend(y.cpu().numpy().tolist())
            ps.extend(prob.tolist())

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        metrics = compute_metrics(np.array(ys), np.array(ps)) if ys else {}
        return float(np.mean(losses)) if losses else 0.0, metrics, float(elapsed)

    def fit(self) -> dict:
        t0 = time.time()
        train_seconds_total = 0.0
        val_seconds_total = 0.0
        for epoch in range(1, self.max_epochs + 1):
            train_loss, _, train_sec = self._run_epoch(self.train_loader, True, self.max_train_batches)
            val_loss, val_metrics, val_sec = self._run_epoch(self.val_loader, False, self.max_val_batches)
            train_seconds_total += train_sec
            val_seconds_total += val_sec
            self.scheduler.step(val_loss)
            lr = self.optimizer.param_groups[0]["lr"]
            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_metrics.get("accuracy", 0.0),
                    "val_auc": val_metrics.get("auc", float("nan")),
                    "val_mcc": val_metrics.get("mcc", 0.0),
                    "train_seconds": train_sec,
                    "val_seconds": val_sec,
                    "lr": lr,
                }
            )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                self.epochs_without_improve = 0
            else:
                self.epochs_without_improve += 1

            print(
                f"Epoch {epoch}/{self.max_epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_auc={val_metrics.get('auc', float('nan')):.4f} "
                f"train_s={train_sec:.1f} val_s={val_sec:.1f}"
            )

            if self.epochs_without_improve >= self.patience:
                print(f"Early stopping at epoch {epoch}")
                break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        return {
            "wall_seconds": time.time() - t0,
            "train_seconds_total": train_seconds_total,
            "val_seconds_total": val_seconds_total,
            "epochs_completed": len(self.history),
            "best_epoch": int(np.argmin([h["val_loss"] for h in self.history])) + 1 if self.history else 0,
        }

    def predict_loader(self, loader: DataLoader, max_batches: int | None = None) -> tuple[pd.DataFrame, dict]:
        self.model.eval()
        rows = []
        t0 = time.perf_counter()
        n_images = 0
        with torch.no_grad():
            for i, (x, y, sid) in enumerate(loader):
                if max_batches is not None and i >= max_batches:
                    break
                x = _move_batch(x, self.device)
                logits = flatten_logits(_forward(self.model, x))
                probs = torch.sigmoid(logits).cpu().numpy()
                labels = y.numpy()
                ids = list(sid) if isinstance(sid, (list, tuple)) else [sid]
                for j in range(len(labels)):
                    sample_id = ids[j] if j < len(ids) else str(j)
                    p = float(probs[j] if np.ndim(probs) else probs)
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "y_true": int(labels[j]),
                            "y_prob": p,
                            "y_pred": int(p >= 0.5),
                        }
                    )
                n_images += len(labels)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        timing = {
            "infer_seconds": float(elapsed),
            "n_images": int(n_images),
            "seconds_per_image": float(elapsed / max(n_images, 1)),
            "images_per_second": float(n_images / max(elapsed, 1e-12)),
        }
        return pd.DataFrame(rows), timing

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": self.model.state_dict(), "best_val_loss": self.best_val_loss}, path)

    def save_history(self, path: Path) -> None:
        pd.DataFrame(self.history).to_csv(path, index=False)


def evaluate_predictions(df: pd.DataFrame) -> dict:
    y_true = df["y_true"].to_numpy()
    y_prob = df["y_prob"].to_numpy()
    metrics = compute_metrics(y_true, y_prob)
    if len(np.unique(y_true)) > 1:
        fpr, tpr, thr = roc_points(y_true, y_prob)
        roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})
    else:
        roc_df = pd.DataFrame({"fpr": [], "tpr": [], "threshold": []})
    return {"metrics": metrics, "roc_df": roc_df}


def save_metrics_json(path: Path, payload: dict) -> None:
    def _sanitize(obj):
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize(payload), indent=2), encoding="utf-8")
