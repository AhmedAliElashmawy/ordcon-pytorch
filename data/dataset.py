"""
Dataset loader for unpacked OrdCon .tar archives (metadata.csv + images/*.jpg).
Maps distinct training ages to contiguous proxy indices [0, M-1] so sparse or
missing extreme ages never leave untrained neighbor proxies.
"""

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class OrdConDataset(Dataset):
    """
    Loads facial images and age/identity metadata from an unpacked dataset directory.

    Expected directory layout (produced by data/prepare_datasets.py):
        root_dir/
            metadata.csv   # columns: filepath, age, identity, age_group_6yr, aligned, split
            images/
                000000.jpg
                ...
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        transform=None,
        age_vocab: Optional[Iterable[int]] = None,
        only_aligned: bool = False,
        subset_size: Optional[int] = None,
        seed: int = 42,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.split = split

        csv_path = self.root_dir / "metadata.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"metadata.csv not found in {self.root_dir}. "
                "Make sure the .tar archive has been unpacked."
            )

        df = pd.read_csv(csv_path)
        if split != "all":
            df = df[df["split"] == split]
        if only_aligned and "aligned" in df.columns:
            df = df[df["aligned"].astype(bool)]

        df = df.reset_index(drop=True)
        if subset_size is not None and subset_size < len(df):
            df = df.sample(n=subset_size, random_state=seed).reset_index(drop=True)

        if len(df) == 0:
            raise RuntimeError(
                f"No samples found in {self.root_dir} for split='{split}' "
                f"(only_aligned={only_aligned})."
            )

        self.df = df

        # Sorted distinct integer ages -> contiguous proxy indices [0 .. M-1]
        if age_vocab is None:
            self.age_vocab = sorted(int(a) for a in df["age"].unique())
        else:
            self.age_vocab = sorted(int(a) for a in set(age_vocab))

        self.age_to_idx = {a: i for i, a in enumerate(self.age_vocab)}
        self._vocab_array = np.array(self.age_vocab, dtype=np.int64)

        self.filepaths = [self.root_dir / fp for fp in df["filepath"].tolist()]
        self.ages = df["age"].astype(np.float32).to_numpy()
        self.age_indices = np.array(
            [self._lookup_age_idx(int(a)) for a in df["age"].tolist()],
            dtype=np.int64,
        )
        self.age_groups = (
            df["age_group_6yr"].astype(np.int64).to_numpy()
            if "age_group_6yr" in df.columns
            else (df["age"].astype(np.int64).to_numpy() // 6)
        )
        self.identities = df["identity"].astype(str).tolist()

    def _lookup_age_idx(self, age: int) -> int:
        """Exact lookup if age is in vocab; nearest proxy index for unseen eval ages."""
        if age in self.age_to_idx:
            return self.age_to_idx[age]
        return int(np.argmin(np.abs(self._vocab_array - age)))

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> dict:
        with Image.open(self.filepaths[idx]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        return {
            "image": img,
            "age": float(self.ages[idx]),
            "age_idx": int(self.age_indices[idx]),
            "age_group": int(self.age_groups[idx]),
            "identity": self.identities[idx],
        }
