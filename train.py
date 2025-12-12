import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
from pathlib import Path

# Modüllerimizi içe aktar
from models.mspa_net import MSPA_Net, FocalLoss
from utils.dataset import FetalDataset, get_transforms

def train_one_fold(fold_idx, train_loader, val_loader, num_classes, device, epochs, lr, save_dir):
    print(f"\n🌀 Fold {fold_idx} Başlıyor...")
    model = MSPA_Net(num_classes).to(device)
    criterion = FocalLoss(gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1, eta_min=1e-6)
    
    best_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for imgs, lbls in tqdm(train_loader, desc=f"Ep {epoch+1}", leave=False):
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        scheduler.step()
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                outputs = model(imgs)
                _, predicted = torch.max(outputs.data, 1)
                total += lbls.size(0)
                correct += (predicted == lbls).sum().item()
        
        val_acc = correct / total
        print(f"   Ep {epoch+1} | Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_dir / f"best_model_fold{fold_idx}.pth")
            
    return best_acc

def main():
    # Parametreler (Spyder'da arg pass etmek zor olabilir, default'ları kullanıyoruz)
    EPOCHS = 50
    BATCH_SIZE = 16
    LR = 3e-4
    
    # Yollar (Otomatik Algılama)
    base_path = Path(os.getcwd())
    data_path = base_path / 'data'
    img_dir = data_path / "FETAL_PLANES_ZENODO" / "Images"
    csv_path = data_path / "FETAL_PLANES_DB_data.csv"
    results_dir = base_path / "results"
    
    # Klasör oluştur
    (results_dir / "models").mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        print(f"❌ HATA: {csv_path} bulunamadı!")
        print("Lütfen 'data' klasörüne FETAL_PLANES_DB_data.csv ve 'FETAL_PLANES_ZENODO' klasörünü kopyalayın.")
        return

    # Veri Yükleme
    print("📂 Veri seti yükleniyor...")
    df = pd.read_csv(csv_path, sep=';')
    if 'Image_name' not in df.columns:
         df['Image_name'] = df.iloc[:, 0]
         
    classes = sorted(df['Plane'].unique())
    num_classes = len(classes)
    
    # 5-Fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2025)
    fold_accuracies = []
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Eğitim Başlıyor (Device: {device})")

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df['Plane'])):
        train_sub = df.iloc[train_idx]
        val_sub = df.iloc[val_idx]
        
        train_ds = FetalDataset(train_sub, img_dir, get_transforms(phase='train'))
        val_ds = FetalDataset(val_sub, img_dir, get_transforms(phase='val'))
        
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        
        save_dir = results_dir / "models"
        acc = train_one_fold(fold+1, train_loader, val_loader, num_classes, device, EPOCHS, LR, save_dir)
        fold_accuracies.append(acc)
        
    print(f"\n✅ Ortalama Doğruluk: {np.mean(fold_accuracies):.4f}")

if __name__ == "__main__":
    main()
