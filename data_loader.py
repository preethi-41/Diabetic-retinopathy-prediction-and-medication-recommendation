import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import os
import cv2

class DiabeticRetinopathyDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, is_test=False):
        self.data_frame = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.is_test = is_test
        
    def __len__(self):
        return len(self.data_frame)
    
    def __getitem__(self, idx):
        image_id = self.data_frame.iloc[idx, 0]
        img_path = load_image_from_directory(self.img_dir, image_id)
        
        if img_path is None:
            print(f"Warning: Image for {image_id} not found in {self.img_dir}. Using dummy.")
            image = Image.new('RGB', (384, 384), color='black')
        else:
            try:
                image = Image.open(img_path).convert('RGB')
            except Exception as e:
                print(f"Error loading {img_path}: {e}. Using dummy.")
                image = Image.new('RGB', (384, 384), color='black')
        
        if self.transform:
            image = self.transform(image)
        
        if self.is_test:
            return image, image_id
        else:
            label = self.data_frame.iloc[idx, 1]
            return image, label

def get_transforms(is_train=True):
    if is_train:
        return transforms.Compose([
transforms.Resize((416, 416)),
transforms.RandomCrop(384),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def create_data_loaders(train_csv, train_img_dir, test_csv, test_img_dir, batch_size=32):
    train_transform = get_transforms(is_train=True)
    test_transform = get_transforms(is_train=False)
    
    # Create datasets
    train_dataset = DiabeticRetinopathyDataset(
        csv_file=train_csv,
        img_dir=train_img_dir,
        transform=train_transform,
        is_test=False
    )
    
    test_dataset = DiabeticRetinopathyDataset(
        csv_file=test_csv,
        img_dir=test_img_dir,
        transform=test_transform,
        is_test=True
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, test_loader

def preprocess_image(image_path):
    """Preprocess a single image for inference"""
    transform = get_transforms(is_train=False)
    
    try:
        image = Image.open(image_path).convert('RGB')
    except:
        print(f"Error loading image {image_path}")
        return None
    
    image_tensor = transform(image)
    return image_tensor

def load_image_from_directory(img_dir, image_id):
    """Load image from directory trying different extensions"""
    for ext in ['.png', '.jpg', '.jpeg']:
        img_path = os.path.join(img_dir, image_id + ext)
        if os.path.exists(img_path):
            return img_path
    return None
