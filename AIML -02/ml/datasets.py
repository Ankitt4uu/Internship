"""CSV-driven chest X-ray dataset.

Expected CSV columns:
  path        relative image path (under --img-root)
  patient_id  used for the PATIENT-LEVEL split (never split by image!)
  <one column per label in ml.common.LABELS>  values 1, 0, or -1 (uncertain, CheXpert style)
  optional: sex, view   used for subgroup reports

For CheXpert: rename 'Path'->path, derive patient_id from the path (patientXXXXX),
and keep the five competition columns. For NIH ChestX-ray14: one-hot the 'Finding Labels'.
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from monai.transforms import (Compose, LoadImage, EnsureChannelFirst, Resize, ScaleIntensity,
                              RandRotate, RandZoom, RandAdjustContrast, EnsureType)
from sklearn.model_selection import GroupShuffleSplit
from .common import LABELS, IMG_SIZE



def train_tf():
    # NOTE: no horizontal flip. The heart is on the left; flipping creates impossible anatomy.
    return Compose([LoadImage(image_only=True), EnsureChannelFirst(channel_dim="no_channel"),
                    Resize((IMG_SIZE, IMG_SIZE)), ScaleIntensity(),
                    RandRotate(range_x=0.2, prob=0.5), RandZoom(prob=0.3),
                    RandAdjustContrast(prob=0.3), EnsureType()])


def eval_tf():
    return Compose([LoadImage(image_only=True), EnsureChannelFirst(channel_dim="no_channel"),
                    Resize((IMG_SIZE, IMG_SIZE)), ScaleIntensity(), EnsureType()])


def patient_split(df, seed=42):
    """70/15/15 split grouped by patient_id (prevents leakage)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    tr, rest = next(gss.split(df, groups=df.patient_id))
    rest_df = df.iloc[rest]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    va, te = next(gss2.split(rest_df, groups=rest_df.patient_id))
    return df.iloc[tr], rest_df.iloc[va], rest_df.iloc[te]


class CXRDataset(Dataset):
    def __init__(self, df, img_root, transform, uncertain="ones"):
        self.df, self.root, self.tf = df.reset_index(drop=True), img_root, transform
        y = self.df[LABELS].fillna(0).values.astype("float32")
        y[y == -1] = 1.0 if uncertain == "ones" else 0.0  # U-Ones / U-Zeros ablation
        self.y = y

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, p):
        # 1. Direct path check: root + p
        full = os.path.join(self.root, p)
        if os.path.exists(full):
            return full
        # 2. Check under root/synthetic if path is bare filename
        sub = os.path.join(self.root, "synthetic", os.path.basename(p))
        if os.path.exists(sub):
            return sub
        # 3. Check direct path if already absolute or contains root
        if os.path.exists(p):
            return p
        return full

    def __getitem__(self, i):
        path = self._resolve_path(str(self.df.path[i]))
        img = self.tf(path)
        return img.float(), torch.from_numpy(self.y[i])
