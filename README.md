# MSPA-Net: Multi-Scale Pyramid Attention Network

This repository contains the official implementation of the paper:
**"MSPA-Net: A Robust Multi-Scale Pyramid Attention Network for Fetal Ultrasound Plane Classification with Explainable AI"**.

## 🚀 Installation
1. Install dependencies:
   `pip install -r requirements.txt`
2. Place your dataset in `data/` folder.
3. Run `python train.py`.

## 🏗️ Architecture
- **Backbone:** EfficientNetV2-S
- **Neck:** BiFPN
- **Head:** CBAM Attention
