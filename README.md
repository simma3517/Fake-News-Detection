# Fake News Detection

A machine learning pipeline that classifies news headlines as **REAL** or **FAKE** using TF-IDF features and classical ML models.

## Results

| Model | Test Accuracy | 5-Fold CV Accuracy |
|---|---|---|
| **Linear SVM** | 92.5% | **97.5%** |
| **Logistic Regression** | 92.5% | 96.0% |
| Naive Bayes | 92.5% | 93.9% |
| Random Forest | 82.5% | 91.4% |
| Gradient Boosting | 77.5% | — |

Cross-validation is the more reliable number, because the test set has only 40 headlines.

## Pipeline
1. **Data understanding:** shape, class balance, missing values
2. **Cleaning:** remove 802 duplicate rows, URLs, HTML, special characters
3. **Preprocessing:** lowercase, stopword removal, Porter stemming
4. **Train/test split:** stratified 80/20, done **before** feature extraction to avoid data leakage
5. **TF-IDF:** unigrams + bigrams, fitted on training data only
6. **Feature selection:** SelectKBest with chi-square
7. **Models:** Logistic Regression, Naive Bayes, Linear SVM, Random Forest, Gradient Boosting
8. **Tuning:** GridSearchCV (LR) and RandomizedSearchCV (GB)
9. **Evaluation:** accuracy, precision, recall, F1, confusion matrices, 5-fold cross-validation
10. **Saving:** the full pipeline is saved to `fake_news_model.pkl`, with a `predict_news()` function for new headlines

## Version 1 → Version 2
Version 1 used a 20,000-row dataset with **randomly generated text**, so every model scored about **50%**, no better than a coin flip. That showed that **data quality matters more than model choice**. Version 2 uses a dataset with real-style headlines, removes duplicates, fixes data leakage, and adds cross-validation.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook Fake_News_Detection.ipynb
```

## Limitations
- Only **198 unique headlines** after removing duplicates, so it's a small dataset.
- Fake headlines often use words like *BREAKING* or *SHOCKING*, so the model partly learns **writing style**, not truth.
- Next steps: a larger real dataset (LIAR, ISOT) and transformer models such as **BERT**.

## Tech Stack
Python · Pandas · NumPy · Scikit-learn · NLTK · imbalanced-learn · Matplotlib · Seaborn

## Team
Course project for *Supervised and Unsupervised Learning (24CAI0203)*, Chitkara University.
Simranjit Singh · Sneha · Sonal Gupta · Arshdeep Kaur
