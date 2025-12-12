import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from pathlib import Path
import torch

class FetalDataset(Dataset):
    def __init__(self, df, img_dir, transform=None, return_name=False, image_size=260):
        self.df = df
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.return_name = return_name
        self.image_size = image_size
        self.classes = sorted(df['Plane'].unique())
        self.cls_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        
    def __len__(self): return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['Image_name']
        img_path = self.img_dir / img_name
        
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (self.image_size, self.image_size))
            
        label = self.cls_to_idx[row['Plane']]
        
        if self.transform:
            image = self.transform(image)
            
        if self.return_name:
            return image, label, img_name
        return image, label

def get_transforms(image_size=260, phase='train'):
    if phase == 'train':
        return transforms.Compose([
            transforms.Resize((280, 280)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
