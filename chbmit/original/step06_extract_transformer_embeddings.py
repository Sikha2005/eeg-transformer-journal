#!/usr/bin/env python3
"""Extract Transformer embeddings from cached scalogram features."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from step05_train_transformer_encoder import TransformerEncoderClassifier


ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = ROOT / "chbmit_scalogram"
FEATURE_ROOT = PIPELINE_ROOT / "scalogram_features"
EMBEDDING_ROOT = PIPELINE_ROOT / "embeddings"
CHECKPOINT = PIPELINE_ROOT / "model_outputs" / "transformer" / "best_model.pt"


def main() -> None:
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing Transformer checkpoint: {CHECKPOINT}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model = TransformerEncoderClassifier(**checkpoint["architecture"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    normalization_path = FEATURE_ROOT / "normalization.npz"
    if not normalization_path.exists():
        raise FileNotFoundError(f"Missing training normalization statistics: {normalization_path}")
    normalization = np.load(normalization_path)
    feature_mean = normalization["mean"]
    feature_std = normalization["std"]
    EMBEDDING_ROOT.mkdir(parents=True, exist_ok=True)

    for split in ("train", "validation", "test"):
        features_path = FEATURE_ROOT / f"{split}_X.npy"
        labels_path = FEATURE_ROOT / f"{split}_y.npy"
        if not features_path.exists() or not labels_path.exists():
            raise FileNotFoundError(f"Missing {split} scalogram feature arrays.")

        features = np.load(features_path, mmap_mode="r")
        labels = np.load(labels_path, mmap_mode="r")
        embeddings = np.empty((len(labels), checkpoint["architecture"]["d_model"]), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(labels), 256):
                end = min(start + 256, len(labels))
                batch = np.array(features[start:end], dtype=np.float32, copy=True)
                batch = np.log10(np.maximum(batch, 1e-20))
                batch = (batch - feature_mean) / feature_std
                batch = torch.from_numpy(batch).to(device)
                embeddings[start:end] = model.embed(batch).cpu().numpy()
                if end % 5000 == 0 or end == len(labels):
                    print(f"{split}: embedded {end}/{len(labels)} windows", flush=True)

        output_path = EMBEDDING_ROOT / f"{split}_embeddings.npz"
        np.savez_compressed(output_path, X=embeddings, y=np.asarray(labels, dtype=np.float32))
        print(f"Saved {output_path}", flush=True)


if __name__ == "__main__":
    main()