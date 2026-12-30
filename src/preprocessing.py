
from pathlib import Path

import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Project configuration
IMAGE_SIZE = 224
BATCH_SIZE = 32

CLASS_TO_INDEX = {
    "NORMAL": 0,
    "PNEUMONIA": 1
}

INDEX_TO_CLASS = {
    0: "NORMAL",
    1: "PNEUMONIA"
}


# Image preprocessing
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Custom dataset
class ChestXRayDataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = row["path"]
        label = CLASS_TO_INDEX[row["label"]]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# Create DataLoaders
def create_dataloaders(manifest_path):

    dataframe = pd.read_csv(manifest_path)

    train_df = dataframe[dataframe["split"] == "train"]
    val_df = dataframe[dataframe["split"] == "val"]
    test_df = dataframe[dataframe["split"] == "test"]

    train_dataset = ChestXRayDataset(
        train_df,
        transform=train_transform
    )

    val_dataset = ChestXRayDataset(
        val_df,
        transform=val_test_transform
    )

    test_dataset = ChestXRayDataset(
        test_df,
        transform=val_test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader
