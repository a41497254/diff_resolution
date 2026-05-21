"""Pair dataset for RGB + HSI. Supports single or multi domain via class-name union."""
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def list_pairs(root, domains):
    """Read pairs.csv per domain. Return (items, class_to_domains)."""
    items = []
    class_to_domains = {}
    for d in domains:
        base = Path(root) / d
        with open(base / 'pairs.csv', newline='') as f:
            for row in csv.DictReader(f):
                cls = row['hsi_group']
                rgb = base / 'RGB' / row['rgb_group'] / f"{row['rgb_file']}_{row['rgb_idx']}.png"
                hsi = base / 'HSI' / cls / f"{row['hsi_file']}_{row['hsi_idx']}.mat"
                if rgb.exists() and hsi.exists():
                    items.append((str(rgb), str(hsi), cls))
                    class_to_domains.setdefault(cls, set()).add(d)
    return items, class_to_domains


def filter_shared(items, class_to_domains, min_count):
    """Keep only classes appearing in >= min_count domains."""
    keep = {c for c, ds in class_to_domains.items() if len(ds) >= min_count}
    return [x for x in items if x[2] in keep], keep


def build_class_map(items):
    """Union class names sorted. Returns {name: id}."""
    names = sorted({c for _, _, c in items})
    return {n: i for i, n in enumerate(names)}


def compute_hsi_stats(items, max_samples=64):
    """Per-band mean/std on a sample of training cubes. Returns (mean[24], std[24])."""
    random.seed(42)
    sub = random.sample(items, min(max_samples, len(items)))
    cubes = []
    for _, hsi_path, _ in sub:
        m = sio.loadmat(hsi_path)
        cube = next(v for k, v in m.items() if not k.startswith('__'))
        cubes.append(cube.astype(np.float32))
    arr = np.stack(cubes, 0).reshape(-1, cubes[0].shape[-1])
    mean = arr.mean(0)
    std = arr.std(0) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)


class PairsDataset(Dataset):
    def __init__(self, items, class_map, hsi_mean, hsi_std, augment=False):
        self.items = items
        self.cmap = class_map
        self.mean = torch.from_numpy(hsi_mean).view(-1, 1, 1)
        self.std = torch.from_numpy(hsi_std).view(-1, 1, 1)
        self.rgb_mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.rgb_std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def _load_rgb(self, path):
        im = Image.open(path).convert('RGB')
        if im.size != (256, 256):
            im = im.resize((256, 256), Image.BILINEAR)
        x = torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 255.0
        return (x - self.rgb_mean) / self.rgb_std

    def _load_hsi(self, path):
        m = sio.loadmat(path)
        cube = next(v for k, v in m.items() if not k.startswith('__')).astype(np.float32)
        x = torch.from_numpy(cube).permute(2, 0, 1)  # (24, H, W)
        if x.shape[-1] != 256 or x.shape[-2] != 256:
            x = torch.nn.functional.interpolate(x.unsqueeze(0), size=(256, 256),
                                                mode='bilinear', align_corners=False).squeeze(0)
        return (x - self.mean) / self.std

    def _aug(self, rgb, hsi):
        if random.random() < 0.5:
            rgb = torch.flip(rgb, [-1]); hsi = torch.flip(hsi, [-1])
        if random.random() < 0.5:
            rgb = torch.flip(rgb, [-2]); hsi = torch.flip(hsi, [-2])
        k = random.randint(0, 3)
        if k:
            rgb = torch.rot90(rgb, k, [-2, -1]); hsi = torch.rot90(hsi, k, [-2, -1])
        return rgb, hsi

    def __getitem__(self, i):
        rgb_path, hsi_path, cls = self.items[i]
        rgb = self._load_rgb(rgb_path)
        hsi = self._load_hsi(hsi_path)
        if self.augment:
            rgb, hsi = self._aug(rgb, hsi)
        return rgb, hsi, self.cmap[cls]


def save_class_map(cmap, out_path):
    with open(out_path, 'w') as f:
        json.dump(cmap, f, indent=2, ensure_ascii=False)


def save_stats(mean, std, out_path):
    np.savez(out_path, mean=mean, std=std)
