import torch
import os
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from models.mspa_net import MSPA_Net
from utils.dataset import FetalDataset, get_transforms
from pathlib import Path
from PIL import Image

def evaluate_failures():
    base_path = Path(os.getcwd())
    data_path = base_path / 'data'
    img_dir = data_path / "FETAL_PLANES_ZENODO" / "Images"
    csv_path = data_path / "FETAL_PLANES_DB_data.csv"
    model_path = base_path / "results" / "models" / "best_model_fold1.pth"
    
    if not model_path.exists():
        print("Model bulunamadı! Önce train.py çalıştırılmalı.")
        return

    df = pd.read_csv(csv_path, sep=';')
    classes = sorted(df['Plane'].unique())
    
    # Test için küçük bir örneklem (Demo)
    test_df = df.sample(n=200, random_state=42)
    
    ds = FetalDataset(test_df, img_dir, get_transforms(phase='val'), return_name=True)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MSPA_Net(num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    failures = []
    print("Hatalar taranıyor...")
    
    with torch.no_grad():
        for img, lbl, name in loader:
            img = img.to(device)
            out = model(img)
            _, pred = torch.max(out, 1)
            
            if pred.item() != lbl.item():
                failures.append({
                    'true': classes[lbl.item()],
                    'pred': classes[pred.item()],
                    'name': name[0]
                })
    
    print(f"Toplam Hata Sayısı: {len(failures)}")
    print("İlk 5 Hata:")
    for f in failures[:5]:
        print(f"Dosya: {f['name']} | Gerçek: {f['true']} -> Tahmin: {f['pred']}")

if __name__ == "__main__":
    evaluate_failures()
