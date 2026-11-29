import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch 
from torch.utils.data import Dataset

class CQ500SliceDataset(Dataset):
    """Loads 2.5D (3, 224, 224) slices from the combined per-patinet .npy volumes."""

    def __init__(self, data_root: Path, manifest_csv: Path, split: str = "train", augment: bool = False):
        self.data_root = Path(data_root)
        self.split = split
        self.augment = augment and (split == "train")
        self.samples: List[Dict] = []
        self._mmap_cache: Dict[Path, np.ndarray] = {}

        with open(manifest_csv, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader: 
                if row["split"] == split:
                    self.samples.append({
                        "patient_id": row["patient_id"], 
                        "slice_idx": int(row["slice_idx"]),
                        "volume_slice_idx": int(row.get("volume_slice_idx", 0)),
                        "tensor_path": self.data_root / row["tensor_path"],
                        "label": float(row["has_ich"]),
                    })

        if not self.samples:
            raise ValueError(f"No sample found for split='{split}' in {manifest_csv}")

        pos = sum(s["label"] for s in self.samples)
        neg = len(self.samples) - pos
        if pos == 0 or neg == 0:
            raise ValueError(
                f"Split '{split}' in {manifest_csv} has only one class "
                f"(pos={int(pos)}, neg={int(neg)})"
            )


    def get_pos_weight(self) -> float:
        """"""
        pos = sum(s["label"] for s in self.samples)
        neg = len(self.samples) - pos
        return float(neg / max(pos, 1.0))

    def _apply_augmentations(self, tensor: torch.Tensor) -> torch.Tensor:
        #
        if torch.rand(1).item()  < 0.5:
            tensor = torch.flip(tensor, dims=[2])

        #
        k = int(torch.randint(-1, 2, (1,)).item())
        if k != 0: 
            tensor = torch.rot90(tensor, k=k, dims=[1, 2])

        #
        if torch.rand(1).item() < 0.5:
            scale = 1.0 + (torch.rand(1).item() - 0.5) * 0.1
            tensor = torch.clamp(tensor * scale, 0.0, 1.0)

        return tensor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        item = self.samples[idx]
        path = item["tensor_path"]
        if path not in self._mmap_cache:
            self._mmap_cache[path] = np.load(path, mmap_mode="r")

        vol = self._mmap_cache[path]
        arr = np.array(vol[item["volume_slice_idx"]], dtype=np.float32)

        tensor = torch.from_numpy(arr)
        if self.augment:
            tensor = self._apply_augmentations(tensor)

        label = torch.tensor(item["label"], dtype=torch.float32)
        return tensor, label, item["patient_id"]






