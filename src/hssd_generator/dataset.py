from __future__ import annotations
from pathlib import Path
import numpy as np
from .export import OUTPUT_KEYS

class HSSD16Dataset:
    def __init__(self, root, as_torch: bool = False):
        self.files = sorted(Path(root).glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz samples found under {root}")
        self.as_torch = as_torch
        if as_torch:
            try:
                import torch
            except ImportError as exc:
                raise ImportError("Install the optional dependency: pip install 'hssd-generator[torch]'") from exc
            self.torch = torch

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with np.load(self.files[index]) as sample:
            output = {key: sample[key].copy() for key in OUTPUT_KEYS}
        output["images"] = output["images"].astype(np.float32) / 255.0
        if self.as_torch:
            output = {key: self.torch.from_numpy(value) for key, value in output.items()}
        return output
