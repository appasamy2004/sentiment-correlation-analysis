"""
Sentiment & Correlation Analysis — Product Review Dataset
Author: Appasamy M
Description:
    EDA + Sentiment Classification using Logistic Regression on product reviews.
    Correlation analysis between sentiment scores and product return rates.
    Generates actionable quality improvement signals.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. CREATE DATASET
# ─────────────────────────────────────────────

np.random.seed(42)

reviews_pos = [
    "This product is absolutely amazing, works perfectly every time",
    "Great value for money, highly satisfied with this purchase",
    "Excellent quality and fast delivery, will buy again",
    "Love this product, exactly as described and very durable",
    "Outstanding performance, exceeded all my expectations",
    "Very happy with this, works like a charm from day one",
    "Best purchase I made this year, highly recommend to everyone",
    "Fantastic product, premium quality and great customer service",
    "Good solid product, does exactly what it is supposed to do",
    "Really impressed, setup was easy and works flawlessly",
]

reviews_neg = [
    "Terrible quality, broke after just one day of use",
    "Complete waste of money, does not work as described at all",
    "Very disappointed, product arrived damaged and stopped working",
    "Poor build quality, feels cheap and flimsy in hands",
    "Awful experience, customer service was unhelpful and rude",
    "Do not buy this, totally different from what was advertised",
    "Defective product, stopped working within a week of use",
    "Horrible quality control, screws were missing from the box",
    "Worst purchase ever, had to return it immediately after opening",
    "Extremely bad product, waste of time and money for everyone",
]

# Build dataset — 300 rows (150 pos, 150 neg)
all_reviews, all_sentiments = [], []
for i in range(150):
    all_reviews.append(reviews_pos[i % len(reviews_pos)])
    all_sentiments.append(1)
    all_reviews.append(reviews_neg[i % len(reviews_neg)])
    all_sentiments.append(0)

# Simulate return rates — negative reviews → higher return rates
return_rates = []
for s in all_sentiments:
    if s == 1:
        return_rates.append(round(np.random.uniform(0.03, 0.12), 3))
    else:
        return_rates.append(round(np.random.uniform(0.28, 0.55), 3))

df = pd.DataFrame({
    "review":      all_reviews,
    "sentiment":   all_sentiments,  # 1=positive, 0=negative
    "return_rate": return_rates
})

# ─────────────────────────────────────────────
# 2. EDA — Exploratory Data Analysis
# ─────────────────────────────────────────────

print("=" * 55)
print("  STEP 1 — EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 55)

print(f"\nDataset shape  : {df.shape}")
print(f"Missing values :\n{df.isnull().sum().to_string()}")
print(f"\nClass distribution:\n{df['sentiment'].value_counts().rename({1:'Positive',0:'Negative'}).to_string()}")
print(f"\nReturn rate statistics:")
print(df.groupby("sentiment")["return_rate"].describe().rename(index={1:"Positive",0:"Negative"}).to_string())

# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────

print("\n" + "=" * 55)
print("  STEP 2 — FEATURE ENGINEERING")
print("=" * 55)

# TF-IDF: convert text reviews → numerical features
vectorizer = TfidfVectorizer(max_features=100, stop_words="english")
X = vectorizer.fit_transform(df["review"])
y = df["sentiment"]

print(f"\nTF-IDF feature matrix shape : {X.shape}")
print(f"Top 10 features (vocab)     : {vectorizer.get_feature_names_out()[:10].tolist()}")

# ─────────────────────────────────────────────
# 4. CORRELATION ANALYSIS
# ─────────────────────────────────────────────

print("\n" + "=" * 55)
print("  STEP 3 — CORRELATION ANALYSIS")
print("=" * 55)

corr = df["sentiment"].corr(df["return_rate"])
avg_pos = df[df["sentiment"] == 1]["return_rate"].mean()
avg_neg = df[df["sentiment"] == 0]["return_rate"].mean()

print(f"\nCorrelation (sentiment vs return_rate) : {corr:.4f}")
print(f"Avg return rate — Positive reviews     : {avg_pos:.2%}")
print(f"Avg return rate — Negative reviews     : {avg_neg:.2%}")
print(f"Negative reviews cause {avg_neg/avg_pos:.1f}x more returns than positive")

# ─────────────────────────────────────────────
# 5. MODEL — LOGISTIC REGRESSION
# ─────────────────────────────────────────────

print("\n" + "=" * 55)
print("  STEP 4 — MODEL TRAINING (LOGISTIC REGRESSION)")
print("=" * 55)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\nTrain size : {X_train.shape[0]} samples")
print(f"Test size  : {X_test.shape[0]} samples")
print(f"Accuracy   : {acc:.2%}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=['Negative','Positive'])}")

# ─────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Sentiment & Correlation Analysis — Product Reviews", fontsize=14, fontweight="bold")

# Plot 1 — Sentiment Distribution
ax1 = axes[0, 0]
counts = df["sentiment"].value_counts().rename({1: "Positive", 0: "Negative"})
bars = ax1.bar(counts.index, counts.values, color=["#1D9E75", "#D85A30"], width=0.5)
ax1.set_title("Sentiment Distribution")
ax1.set_ylabel("Count")
ax1.set_xlabel("Sentiment")
for bar, val in zip(bars, counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, str(val), ha="center")

# Plot 2 — Return Rate by Sentiment (Box Plot)
ax2 = axes[0, 1]
pos_data = df[df["sentiment"] == 1]["return_rate"]
neg_data = df[df["sentiment"] == 0]["return_rate"]
bp = ax2.boxplot([pos_data, neg_data], labels=["Positive", "Negative"],
                 patch_artist=True,
                 boxprops=dict(facecolor="#E1F5EE"),
                 medianprops=dict(color="#0F6E56", linewidth=2))
bp["boxes"][1].set_facecolor("#FAECE7")
ax2.set_title("Return Rate by Sentiment")
ax2.set_ylabel("Return Rate")
ax2.set_xlabel("Sentiment")

# Plot 3 — Scatter: sentiment vs return rate
ax3 = axes[1, 0]
colors = df["sentiment"].map({1: "#1D9E75", 0: "#D85A30"})
ax3.scatter(df["sentiment"], df["return_rate"], c=colors, alpha=0.4, s=30)
ax3.set_title(f"Correlation: Sentiment vs Return Rate\n(r = {corr:.4f})")
ax3.set_xlabel("Sentiment (0=Negative, 1=Positive)")
ax3.set_ylabel("Return Rate")
ax3.set_xticks([0, 1])
ax3.set_xticklabels(["Negative", "Positive"])
pos_patch = mpatches.Patch(color="#1D9E75", label="Positive")
neg_patch = mpatches.Patch(color="#D85A30", label="Negative")
ax3.legend(handles=[pos_patch, neg_patch])

# Plot 4 — Confusion Matrix
ax4 = axes[1, 1]
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Negative", "Positive"])
disp.plot(ax=ax4, colorbar=False, cmap="Greens")
ax4.set_title(f"Confusion Matrix (Accuracy: {acc:.2%})")

plt.tight_layout()
plt.savefig("results.png", dpi=150, bbox_inches="tight")
print("\nPlot saved → results.png")
plt.show()

# ─────────────────────────────────────────────
# 7. INSIGHT SUMMARY
# ─────────────────────────────────────────────

print("\n" + "=" * 55)
print("  STEP 5 — ACTIONABLE INSIGHT SUMMARY")
print("=" * 55)
print(f"""
  [FINDING 1] Strong negative correlation ({corr:.4f}) between
              sentiment and return rate.

  [FINDING 2] Positive reviews  → {avg_pos:.2%} avg return rate
              Negative reviews  → {avg_neg:.2%} avg return rate
              Negative reviews drive {avg_neg/avg_pos:.1f}x more product returns.

  [FINDING 3] Logistic Regression classifier achieved {acc:.2%}
              accuracy in predicting review sentiment.

  [RECOMMENDATION]
    → Flag products where negative reviews > 30% of total.
    → Trigger quality review pipeline automatically.
    → This simulates a proactive Consumer Radar system.
""")

# ─────────────────────────────────────────────
# 8. PREDICT ON NEW REVIEW
# ─────────────────────────────────────────────

print("=" * 55)
print("  LIVE PREDICTION ON NEW REVIEWS")
print("=" * 55)

new_reviews = [
    "Absolutely love this product, works flawlessly",
    "Completely broken, worst purchase of my life",
    "It is okay, nothing special but gets the job done",
]
new_X = vectorizer.transform(new_reviews)
new_pred = model.predict(new_X)
new_prob = model.predict_proba(new_X)

for rev, pred, prob in zip(new_reviews, new_pred, new_prob):
    label = "POSITIVE" if pred == 1 else "NEGATIVE"
    confidence = max(prob)
    print(f"\n  Review    : \"{rev}\"")
    print(f"  Predicted : {label} (confidence: {confidence:.2%})")
