"""
SMS Spam Classifier — UCI SMS Spam Collection
TF-IDF features with Naive Bayes, Logistic Regression, and SVM.

Author: Asim Almuayqili
"""

import warnings
warnings.filterwarnings("ignore")

import os
import re
import io
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ── Config ───────────────────────────────────────────────────────────────────
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
DATA_PATH     = "data/sms_spam.csv"
FIGURES_DIR   = "outputs/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE  = (1, 2)

plt.rcParams.update({"figure.dpi": 150, "font.size": 11})

# ── 1. Download & Load Data ───────────────────────────────────────────────────
def load_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded from {DATA_PATH}")
    else:
        print("Downloading SMS Spam Collection dataset ...")
        url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                raw = resp.read()
            zf = zipfile.ZipFile(io.BytesIO(raw))
            txt = zf.read("SMSSpamCollection").decode("latin-1")
            rows = []
            for line in txt.strip().split("\n"):
                label, *parts = line.split("\t")
                rows.append({"label": label.strip(), "text": "\t".join(parts).strip()})
            df = pd.DataFrame(rows)
        except Exception as e:
            print(f"  Download failed ({e}). Using fallback built-in dataset ...")
            df = _make_fallback_dataset()

        df.to_csv(DATA_PATH, index=False)
        print(f"  Saved to {DATA_PATH}")

    df["label"] = df["label"].str.strip()
    df = df.dropna(subset=["text", "label"])
    print(f"Dataset: {len(df)} messages — {(df['label']=='spam').sum()} spam ({(df['label']=='spam').mean()*100:.1f}%)")
    return df


def _make_fallback_dataset():
    """Minimal fallback if UCI is unreachable."""
    spam_msgs = [
        "Free entry in 2 a weekly comp to win FA Cup final tkts",
        "WINNER!! You have been selected in our lucky draw",
        "Claim your prize now, call 08718 XXXXXX",
        "Congratulations! You won a $1000 Walmart gift card",
        "SIX chances to win CASH! From 100 to 20,000 pounds text",
        "URGENT! You have won a 1 week FREE membership",
        "You have been selected to receive a cash reward",
        "Call now to claim your exclusive offer before midnight",
        "FREE ringtone download for your mobile, text YES",
        "You are the lucky winner of our monthly draw",
    ] * 55
    ham_msgs = [
        "Hey, are you free tonight for dinner?",
        "I'll be there in 20 minutes",
        "Can you pick up some milk on the way home",
        "Meeting moved to 3pm tomorrow",
        "Happy birthday! Hope you have a great day",
        "Thanks for the help yesterday really appreciated",
        "Did you see the game last night?",
        "Running a bit late, see you soon",
        "The report is ready, I'll send it over",
        "Call me when you get a chance",
    ] * 242
    import random
    random.seed(42)
    msgs = ([(m, "spam") for m in spam_msgs] + [(m, "ham") for m in ham_msgs])
    random.shuffle(msgs)
    return pd.DataFrame(msgs, columns=["text", "label"])


# ── 2. Text Cleaning ──────────────────────────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " NUM ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── 3. EDA Plots ──────────────────────────────────────────────────────────────
def plot_eda(df):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle("SMS Spam Dataset — Exploratory Analysis", fontsize=14, fontweight="bold")

    # Class distribution
    counts = df["label"].value_counts()
    axes[0].bar(counts.index, counts.values,
                color=["#2ECC71", "#E74C3C"], edgecolor="white")
    axes[0].set_title("Class Distribution")
    axes[0].set_ylabel("Count")
    for i, (label, v) in enumerate(counts.items()):
        axes[0].text(i, v + 10, f"{v}\n({v/len(df)*100:.1f}%)", ha="center", fontsize=10)

    # Message length distribution
    df["length"] = df["text"].apply(len)
    for label, color in [("ham", "#2ECC71"), ("spam", "#E74C3C")]:
        subset = df[df["label"] == label]["length"]
        axes[1].hist(subset, bins=40, alpha=0.65, color=color,
                     label=label.capitalize(), edgecolor="white")
    axes[1].set_xlabel("Message Length (characters)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Message Length by Class")
    axes[1].legend()

    # Word count distribution
    df["word_count"] = df["text"].apply(lambda x: len(x.split()))
    for label, color in [("ham", "#2ECC71"), ("spam", "#E74C3C")]:
        subset = df[df["label"] == label]["word_count"]
        axes[2].hist(subset, bins=30, alpha=0.65, color=color,
                     label=label.capitalize(), edgecolor="white")
    axes[2].set_xlabel("Word Count")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Word Count by Class")
    axes[2].legend()

    plt.tight_layout()
    path = f"{FIGURES_DIR}/01_eda.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── 4. Word Clouds ────────────────────────────────────────────────────────────
def plot_wordclouds(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Word Clouds — Ham vs Spam", fontsize=14, fontweight="bold")

    for ax, label, color in [
        (axes[0], "ham",  "#1A7A4A"),
        (axes[1], "spam", "#C0392B"),
    ]:
        text = " ".join(df[df["label"] == label]["text"].apply(clean_text))
        wc = WordCloud(
            width=600, height=400, background_color="white",
            colormap="Greens" if label == "ham" else "Reds",
            max_words=100, collocations=False,
        ).generate(text)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"{'Ham (Legitimate)' if label == 'ham' else 'Spam'}", fontsize=13)

    plt.tight_layout()
    path = f"{FIGURES_DIR}/02_wordclouds.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── 5. Preprocessing ──────────────────────────────────────────────────────────
def preprocess(df):
    df["clean_text"] = df["text"].apply(clean_text)
    y = (df["label"] == "spam").astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df["clean_text"], y,
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test  = vectorizer.transform(X_test_raw)

    return X_train, X_test, y_train, y_test, vectorizer


# ── 6. Train & Evaluate ───────────────────────────────────────────────────────
def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Naive Bayes":        MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(C=10, max_iter=1000, random_state=RANDOM_STATE),
        "SVM (Linear)":       LinearSVC(C=1.0, max_iter=2000, random_state=RANDOM_STATE),
    }

    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}

    print("\n-- Model Results ------------------------------------------")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        cv_acc  = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")

        results[name] = {
            "model":     model,
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "cv_f1":     cv_acc.mean(),
            "y_pred":    y_pred,
        }
        r = results[name]
        print(f"  {name:<22} Acc={r['accuracy']:.4f}  P={r['precision']:.4f}  "
              f"R={r['recall']:.4f}  F1={r['f1']:.4f}  CV-F1={r['cv_f1']:.4f}")
    return results


# ── 7. Top TF-IDF Features ────────────────────────────────────────────────────
def plot_top_features(vectorizer, models):
    lr = models["Logistic Regression"]["model"]
    feature_names = vectorizer.get_feature_names_out()
    coefs = lr.coef_[0]
    top_n = 20

    top_spam = pd.Series(coefs, index=feature_names).nlargest(top_n)
    top_ham  = pd.Series(coefs, index=feature_names).nsmallest(top_n)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.suptitle("Top TF-IDF Features (Logistic Regression Weights)",
                 fontsize=13, fontweight="bold")

    top_spam.sort_values().plot(kind="barh", ax=axes[0], color="#E74C3C", edgecolor="white")
    axes[0].set_title("Top Spam Indicators")
    axes[0].set_xlabel("Coefficient")

    top_ham.sort_values(ascending=False).plot(kind="barh", ax=axes[1],
                                               color="#2ECC71", edgecolor="white")
    axes[1].set_title("Top Ham Indicators")
    axes[1].set_xlabel("Coefficient")

    plt.tight_layout()
    path = f"{FIGURES_DIR}/03_top_features.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── 8. Confusion Matrices ─────────────────────────────────────────────────────
def plot_confusion_matrices(results, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")

    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name}\nF1={res['f1']:.3f}")

    plt.tight_layout()
    path = f"{FIGURES_DIR}/04_confusion_matrices.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  SMS Spam Classifier")
    print("=" * 55)

    df = load_data()

    print("\n[1/5] EDA plots ...")
    plot_eda(df)

    print("\n[2/5] Word clouds ...")
    plot_wordclouds(df)

    print("\n[3/5] Preprocessing (TF-IDF) ...")
    X_train, X_test, y_train, y_test, vectorizer = preprocess(df)
    print(f"  Vocab size: {X_train.shape[1]}  Train: {X_train.shape[0]}  Test: {X_test.shape[0]}")

    print("\n[4/5] Training & evaluating models ...")
    results = train_models(X_train, X_test, y_train, y_test)

    best = max(results, key=lambda n: results[n]["f1"])
    print(f"\n  Best model by F1: {best}")
    print(f"\n  Classification Report ({best}):")
    print(classification_report(y_test, results[best]["y_pred"],
                                target_names=["Ham", "Spam"]))

    print("[5/5] Saving remaining plots ...")
    plot_top_features(vectorizer, results)
    plot_confusion_matrices(results, y_test)

    print("\n" + "=" * 55)
    print("  Done. Figures saved to outputs/figures/")
    print("=" * 55)
