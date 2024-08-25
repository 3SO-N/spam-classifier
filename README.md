# Email Spam Classifier — NLP Pipeline

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![TF-IDF](https://img.shields.io/badge/Features-TF--IDF-blueviolet?style=flat-square)
![NLTK](https://img.shields.io/badge/NLP-NLTK-4B8BBE?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-2ECC71?style=flat-square)

---

## Overview

A complete, end-to-end NLP pipeline that classifies SMS messages as **ham (legitimate)** or **spam** using the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) dataset — 5,574 labeled messages with a natural class imbalance of 86.6% ham and 13.4% spam.

Raw text is cleaned, vectorized with TF-IDF (unigrams + bigrams, 5,000 features), and fed into three classical machine learning classifiers trained and evaluated side-by-side. All results are reproducible with `random_state=42`.

**Key capabilities:**

- Text cleaning pipeline — lowercasing, URL removal, digit-to-token replacement, punctuation stripping
- Exploratory data analysis — class distribution, message length, and word count distributions
- Word clouds — visual comparison of dominant vocabulary in ham vs. spam
- TF-IDF vectorization — 5,000-feature vocabulary with sublinear TF scaling and bigram support
- Three classifiers — Multinomial Naive Bayes, Logistic Regression, Linear SVM
- Rigorous evaluation — Accuracy, Precision, Recall, F1, and 5-fold Stratified CV-F1
- Interpretability plots — top Logistic Regression coefficient features and confusion matrices

---

## Pipeline

```
Raw Text (data/sms_spam.csv)
         │
         ▼
┌──────────────────────────────┐
│        Text Cleaning         │
│  • lowercase                 │
│  • remove URLs               │
│  • replace digits → NUM      │
│  • strip special characters  │
└──────────────────────────────┘
         │
         ▼
┌──────────────────────────────┐
│     TF-IDF Vectorizer        │
│  • max_features  = 5,000     │
│  • ngram_range   = (1, 2)    │
│  • sublinear_tf  = True      │
└──────────────────────────────┘
         │
         ▼
  Train / Test Split
  80% train  |  20% test  |  Stratified by class label
         │
         ▼
┌───────────────────────────────────────┐
│  Model 1 — Naive Bayes   (alpha=0.1)  │
│  Model 2 — Logistic Reg  (C=10)       │
│  Model 3 — Linear SVM    (C=1.0)      │
└───────────────────────────────────────┘
         │
         ▼
  Evaluation
  Accuracy · Precision · Recall · F1 · CV-F1 (5-fold)
         │
         ▼
  Figures saved to outputs/figures/
```

---

## Results

Metrics are computed on the held-out test set (20% of data, stratified split, `random_state=42`).

| Model | Accuracy | Precision | Recall | F1 Score | CV-F1 (5-fold) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Naive Bayes | 97.94% | 0.963 | 0.879 | 0.919 | 0.946 |
| Logistic Regression | 98.48% | 0.985 | 0.899 | 0.940 | 0.929 |
| **SVM (Linear)** | **98.65%** | **0.979** | **0.919** | **0.948** | **0.946** |

> **Linear SVM** achieves the best test-set F1 of **0.948** while misclassifying only 15 messages out of 1,115 — 3 false positives (ham flagged as spam) and 12 false negatives (spam reaching the inbox).

---

## Output Figures

### Figure 1 — Exploratory Data Analysis
Class distribution, message length by class, and word count by class.

![EDA](outputs/figures/01_eda.png)

---

### Figure 2 — Word Clouds: Ham vs. Spam
Most frequent terms in each class after text cleaning. Spam vocabulary clusters around action words ("call", "txt", "claim", "won") while ham reflects natural conversational language.

![Word Clouds](outputs/figures/02_wordclouds.png)

---

### Figure 3 — Top TF-IDF Features (Logistic Regression Weights)
Top 20 unigram/bigram features with the strongest positive (spam) and negative (ham) coefficients in the fitted Logistic Regression model.

![Top Features](outputs/figures/03_top_features.png)

---

### Figure 4 — Confusion Matrices
Side-by-side confusion matrices for all three models, annotated with per-model F1 scores.

![Confusion Matrices](outputs/figures/04_confusion_matrices.png)

---

## How to Run

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Run the full pipeline**

```bash
python classify.py
```

If `data/sms_spam.csv` is not present, the script automatically downloads the UCI SMS Spam Collection from the UCI repository and caches it locally. All four figures are saved to `outputs/figures/`.

---

## Project Structure

```
spam_classifier/
│
├── classify.py                        # Full end-to-end pipeline (single script)
├── requirements.txt                   # Python dependencies
│
├── data/
│   └── sms_spam.csv                   # UCI SMS Spam Collection (5,574 messages)
│
└── outputs/
    └── figures/
        ├── 01_eda.png                 # Class distribution, message length, word count
        ├── 02_wordclouds.png          # Word clouds: Ham vs. Spam
        ├── 03_top_features.png        # Top LR coefficient features (spam / ham)
        └── 04_confusion_matrices.png  # Confusion matrices for all three models
```

---

## Tech Stack

| Library | Version | Role |
|:---|:---:|:---|
| `Python` | 3.11 | Runtime |
| `scikit-learn` | 1.5.1 | TF-IDF vectorizer, MultinomialNB, LogisticRegression, LinearSVC, metrics |
| `pandas` | 2.2.2 | Data loading and manipulation |
| `numpy` | 1.26.4 | Numerical operations |
| `nltk` | 3.8.1 | NLP utilities |
| `matplotlib` | 3.9.1 | Plotting and figure generation |
| `seaborn` | 0.13.2 | Confusion matrix heatmaps |
| `wordcloud` | 1.9.x | Word cloud generation |
