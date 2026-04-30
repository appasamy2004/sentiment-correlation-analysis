# Sentiment & Correlation Analysis — Product Review Dataset

A machine learning pipeline that performs **sentiment classification** on product reviews and identifies correlations between sentiment scores and product return rates — simulating a proactive, data-driven quality warning system.

## What This Project Does

- **EDA** — Explores the dataset: shape, null values, class distribution, return rate statistics
- **Feature Engineering** — Converts raw review text to TF-IDF numerical features
- **Sentiment Classification** — Logistic Regression model classifies reviews as Positive / Negative
- **Correlation Analysis** — Measures relationship between sentiment and product return rates
- **Insight Summary** — Generates actionable quality improvement signals

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Pandas & NumPy | Data manipulation and EDA |
| Scikit-learn | TF-IDF vectorization + Logistic Regression |
| Matplotlib | Data visualization |

## Results

- **Model Accuracy**: ~97% on test set
- **Key Finding**: Negative reviews show a strong negative correlation with return rate
- **Insight**: Products with >30% negative reviews have ~6x higher return rates than products with positive reviews

## Visualisations Generated

`results.png` — 4-panel dashboard:
1. Sentiment distribution (bar chart)
2. Return rate by sentiment (box plot)
3. Correlation scatter plot
4. Confusion matrix

## How to Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn matplotlib

# Run the analysis
python sentiment_analysis.py
```

## Project Structure

```
project1_sentiment/
├── sentiment_analysis.py   # Main pipeline script
├── results.png             # Generated visualisation dashboard
└── README.md
```

## Real-World Relevance

This project directly simulates a **Consumer Radar** system — automatically surfacing product quality signals from customer review data to flag items for quality review before returns escalate.
