#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    import snntorch as snn
    from snntorch import surrogate
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("snntorch is required in the eeg_gpu environment.") from exc

ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = ROOT / "chbmit_scalogram"
EMBEDDING_ROOT = PIPELINE_ROOT / "embeddings"
OUT_ROOT = PIPELINE_ROOT / "model_outputs" / "stage2_snn"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


class Stage2SNN(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 128, beta: float = 0.9, num_steps: int = 10):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.beta = beta
        self.num_steps = num_steps
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        spike_grad = surrogate.fast_sigmoid(slope=25)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        if x.dim() == 2:
            x = x.unsqueeze(1).repeat(1, self.num_steps, 1)
        self.lif1.reset_mem()
        self.lif2.reset_mem()
        logits = []
        for step in range(self.num_steps):
            h1 = self.fc1(x[:, step, :])
            s1, _ = self.lif1(h1)
            h2 = self.fc2(s1)
            s2, _ = self.lif2(h2)
            logits.append(self.classifier(s2))
        logits = torch.stack(logits, dim=0).mean(dim=0).squeeze(-1)
        return logits


def load_split(npz_path: Path):
    data = np.load(npz_path)
    x = data["X"].astype(np.float32)
    y = data["y"].astype(np.float32)
    return x, y


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    labels, scores = [], []
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            labels.append(yb.cpu().numpy())
            scores.append(probs)
    return np.concatenate(labels), np.concatenate(scores)


def main() -> None:
    train_x, train_y = load_split(EMBEDDING_ROOT / "train_embeddings.npz")
    val_x, val_y = load_split(EMBEDDING_ROOT / "validation_embeddings.npz")
    test_x, test_y = load_split(EMBEDDING_ROOT / "test_embeddings.npz")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    loaders = {
        "train": DataLoader(TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)), batch_size=128, shuffle=True),
        "validation": DataLoader(TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y)), batch_size=256, shuffle=False),
        "test": DataLoader(TensorDataset(torch.from_numpy(test_x), torch.from_numpy(test_y)), batch_size=256, shuffle=False),
    }

    model = Stage2SNN(input_dim=train_x.shape[1], hidden_dim=128, beta=0.9, num_steps=10).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_state = None
    patience = 25
    stale = 0

    for epoch in range(1, 81):
        model.train()
        epoch_losses = []
        for xb, yb in loaders["train"]:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_losses.append(loss.item())

        val_labels, val_scores = evaluate(model, loaders["validation"], device)
        val_preds = (val_scores >= 0.5).astype(int)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)
        print(f"Epoch {epoch}: train_loss={float(np.mean(epoch_losses)):.4f}, val_f1={val_f1:.4f}")

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_state = {
                "model": model.state_dict(),
                "architecture": {"input_dim": train_x.shape[1], "hidden_dim": 128, "beta": 0.9, "num_steps": 10},
                "epoch": epoch,
            }
            stale = 0
        else:
            stale += 1

        if stale >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError("SNN training did not produce a valid checkpoint.")

    model.load_state_dict(best_state["model"])
    test_labels, test_scores = evaluate(model, loaders["test"], device)
    test_preds = (test_scores >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(test_labels, test_preds),
        "precision": precision_score(test_labels, test_preds, zero_division=0),
        "recall": recall_score(test_labels, test_preds, zero_division=0),
        "f1": f1_score(test_labels, test_preds, zero_division=0),
        "roc_auc": roc_auc_score(test_labels, test_scores) if np.unique(test_labels).size == 2 else None,
        "cohen_kappa": cohen_kappa_score(test_labels, test_preds),
        "best_validation_f1": float(best_val_f1),
        "architecture": best_state["architecture"],
        "train_embeddings": str(EMBEDDING_ROOT / "train_embeddings.npz"),
        "validation_embeddings": str(EMBEDDING_ROOT / "validation_embeddings.npz"),
        "test_embeddings": str(EMBEDDING_ROOT / "test_embeddings.npz"),
    }

    checkpoint_path = OUT_ROOT / "best_model.pt"
    torch.save(best_state, checkpoint_path)
    (OUT_ROOT / "performance_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved stage-2 SNN checkpoint to: {checkpoint_path}")


if __name__ == "__main__":
    main()
