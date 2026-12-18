"""Camera-to-BEV dataset: front RGB (resized to 256x512) -> 100x100 forward BEV label (0.5 m/px, 50x50 m)."""
import json
import random

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

IGNORE = 255
NUM_CLASSES = 11  # 0..10
CLASS_NAMES = ["unlabeled", "road", "sidewalk", "lane_solid", "lane_broken", "stop_sign",
               "tl_green", "tl_yellow", "tl_red", "vehicle", "walker"]
# the native camera is 1024x512; 256x512 is a straight 2x downscale in each dimension
IMG_H, IMG_W = 256, 512
BEV_HW = 100

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_index(path):
    with open(path) as f:
        return {k: [tuple(x) for x in v] for k, v in json.load(f).items()}


class BEVDataset(Dataset):
    def __init__(self, frames, train=True, augment=True):
        self.frames = frames
        self.train = train
        self.augment = augment and train
        self.resize = T.Resize((IMG_H, IMG_W))
        self.jitter = T.ColorJitter(0.3, 0.3, 0.3, 0.05)
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        rgb_path, bev_path = self.frames[i][:2]
        img = Image.open(rgb_path).convert("RGB")
        bev = np.array(Image.open(bev_path))  # HxW uint8, values 0-10 or 255
        img = self.resize(img)
        if self.augment and random.random() < 0.5:
            img = self.jitter(img)
        x = self.to_tensor(img)
        y = torch.from_numpy(bev.astype(np.int64))
        return x, y, rgb_path
