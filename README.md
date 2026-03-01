# 🐟 Fish Species Classifier

A machine learning project for automated fish species classification using a **KNN + Random Forest ensemble** with **HOG feature extraction** and **hyperparameter tuning**, trained on 9,000 fish images across 9 species.

The ensemble model achieves **93.83% test accuracy**. Hyperparameter tuning on Random Forest achieved **99.7% faster inference** (22.21s → 0.07s) without accuracy loss.

---

## 📊 Results

| Model | Test Accuracy |
|---|---|
| KNN — baseline (k=5) | 92.22% |
| KNN — tuned | 93.39% |
| Random Forest — baseline (100 estimators) | 84.83% |
| Random Forest — tuned | 86.78% |
| **Ensemble (soft voting)** | **93.83%** |

**Inference Speedup (RF):** 22.21s → 0.07s = **99.7% faster**

---

## 🏗️ Approach

Traditional ML pipeline with HOG feature extraction — no deep learning required:

1. Load 9,000 images using OpenCV, resize to 100×100
2. Extract **HOG (Histogram of Oriented Gradients)** features — 4,356-dimensional vector per image
3. 80/20 stratified train/test split (7,200 train / 1,800 test)
4. Train baseline KNN (k=5) and Random Forest (100 estimators)
5. Hyperparameter tuning via `RandomizedSearchCV` on both models
6. **Soft voting ensemble** — averages predicted probabilities from tuned KNN and tuned RF
7. Evaluate with confusion matrix and classification report

**Why HOG over raw pixels?**
HOG captures shape and texture information compactly. At 100×100 with HOG, each image becomes a 4,356-dim vector vs 30,000-dim for raw pixels — more discriminative features in a smaller, faster representation.

---

## 📁 Project Structure

```
FishClassifier/
├── fishclassifier-improved.ipynb   # Full training and evaluation notebook
├── requirements.txt                 # Python dependencies
└── README.md
```

---

## 🗂️ Dataset

**A Large Scale Fish Dataset** — available on Kaggle:
[https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset](https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset)

- **9 species:** Horse Mackerel, Black Sea Sprat, Sea Bass, Red Mullet, Trout, Striped Red Mullet, Shrimp, Gilt-Head Bream, Red Sea Bream
- **9,000 images** (1,000 per species, augmented)
- Published in IEEE ASYU 2020

---

## ⚙️ Setup

### 1. Clone the repo
```bash
git clone https://github.com/lolsureyeah/FishClassifier.git
cd FishClassifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download from Kaggle and update the dataset path in the notebook:
```python
dataset_path = 'path/to/Fish_Dataset/Fish_Dataset'
```

### 4. Run the notebook
Open in Jupyter or Kaggle and run all cells.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Image Loading | OpenCV (cv2) |
| Feature Extraction | HOG (scikit-image) |
| ML Models | scikit-learn (KNN, Random Forest) |
| Hyperparameter Tuning | RandomizedSearchCV |
| Ensemble | Soft voting (averaged probabilities) |
| Evaluation | Confusion Matrix, Classification Report |
| Visualization | Matplotlib, Seaborn |
| Language | Python 3.12 |

---

## 📈 Hyperparameter Tuning Details

**Random Forest best params:**
- `n_estimators`: 140
- `max_depth`: 21
- `max_features`: sqrt
- `min_samples_leaf`: 1

**KNN best params:**
- `algorithm`: kd_tree
- `metric`: manhattan
- `n_neighbors`: 5
- `weights`: distance
- `leaf_size`: 27

---

## 👤 Author

**Shourya Singh**
B.Tech Data Science Engineering, Manipal Institute of Technology
[GitHub](https://github.com/lolsureyeah) | [LinkedIn](https://linkedin.com/in/shourya-singh-8a06491b0)
