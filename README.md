# 🏭 Casting Inspection with Data Augmentation (CNN)

**Course**: Edge AI — L&T EduTech  
**Project Type**: College Course Project  
**Dataset Source**: [Kaggle — Casting Inspection with Data Augmentation (CNN)](https://www.kaggle.com/code/tomythoven/casting-inspection-with-data-augmentation-cnn/data)

---

## 📋 Problem Description

Casting is a manufacturing process in which a liquid material is usually poured into a mold, which contains a hollow cavity of the desired shape and then allowed to solidify. Casting defect detection is a process of identifying defects or inconsistencies in casted products.

**Types of Casting Defects:**
- Blow holes, Pinholes, Burr defects
- Shrinkage defects, Mold material defects
- Pouring metal defects, Metallurgical defects

**Objective:** Develop a CNN model to classify defects and good castings using preprocessing techniques such as data augmentation and dimensionality reduction.

## 📊 Judging Metrics

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correct predictions / total predictions |
| **Precision** | True Positives / (True Positives + False Positives) |
| **Recall** | True Positives / (True Positives + False Negatives) |
| **F1-Score** | Harmonic mean of Precision and Recall |
| **Confusion Matrix** | Visual heatmap of TP, TN, FP, FN |
| **ROC Curve** | Trade-off between TPR and FPR with AUC score |

---

## 📁 Project Structure

```
edge ai/
├── casting_inspection.py      # Main training & evaluation script
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── casting_data/              # Dataset (download from Kaggle)
│   ├── train/
│   │   ├── def_front/         # Defective casting images (~3,758)
│   │   └── ok_front/          # Non-defective images (~2,875)
│   └── test/
│       ├── def_front/         # Defective test images (~453)
│       └── ok_front/          # Non-defective test images (~262)
└── outputs/                   # Auto-generated after training
    ├── 1_class_distribution.png
    ├── 2_sample_images.png
    ├── 3_augmented_samples.png
    ├── 4_training_history.png
    ├── 5_confusion_matrix.png
    ├── 6_roc_curve.png
    ├── 7_metrics_comparison.png
    ├── 8_sample_predictions.png
    ├── casting_inspection_cnn.h5
    └── casting_inspection_cnn.keras
```

## 🗂️ Dataset Setup

1. Go to: https://www.kaggle.com/code/tomythoven/casting-inspection-with-data-augmentation-cnn/data
2. Download the dataset (requires Kaggle account)
3. Extract the ZIP file
4. Place the `train/` and `test/` folders inside `casting_data/` directory:
   ```
   casting_data/
   ├── train/
   │   ├── def_front/
   │   └── ok_front/
   └── test/
       ├── def_front/
       └── ok_front/
   ```

## ⚙️ Installation

```bash
# Install dependencies using Python 3.12
py -3.12 -m pip install -r requirements.txt
```

### Requirements
- Python 3.10 – 3.12 (TensorFlow compatible)
- TensorFlow >= 2.10.0
- NumPy, Matplotlib, Seaborn, scikit-learn, Pillow

## 🚀 How to Run

```bash
# Run with Python 3.12
py -3.12 casting_inspection.py
```

The script will automatically:
1. Explore and visualize the dataset
2. Apply data augmentation (rotation, shift, zoom, flip)
3. Build and train a CNN model (4 conv blocks + dense layers)
4. Compute all judging metrics (Accuracy, Precision, Recall, F1, Confusion Matrix, ROC)
5. Save all plots to `outputs/` directory
6. Save the trained model

## 🏗️ CNN Model Architecture

```
Input (300×300×1 grayscale)
    ↓
Conv2D(32) → BatchNorm → MaxPool(2×2)     ← Low-level features (edges)
    ↓
Conv2D(64) → BatchNorm → MaxPool(2×2)     ← Mid-level features (patterns)
    ↓
Conv2D(128) → BatchNorm → MaxPool(2×2)    ← High-level features (defects)
    ↓
Conv2D(128) → BatchNorm → MaxPool(2×2)    ← Complex combinations
    ↓
Flatten → Dense(512, ReLU) → Dropout(0.5) → Dense(1, Sigmoid)
```

## 🔧 Data Augmentation Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| Rescaling | 1/255 | Normalize pixels to [0, 1] |
| Rotation | 40° | Simulate different capture angles |
| Width Shift | 20% | Horizontal translation |
| Height Shift | 20% | Vertical translation |
| Shear | 0.2 | Shear transformation |
| Zoom | 20% | Simulate camera distance variation |
| Horizontal Flip | Yes | Mirror image horizontally |

## 📚 References

- **Dataset & Reference**: [Casting Inspection with Data Augmentation (CNN) — Kaggle](https://www.kaggle.com/code/tomythoven/casting-inspection-with-data-augmentation-cnn/data)
