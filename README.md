# Spam Email Detection Using Machine Learning

## Project Overview

This project uses machine learning and Natural Language Processing (NLP) techniques to classify messages as **Spam** or **Ham (Legitimate)**.

The objective is to automatically identify unwanted messages using text preprocessing, TF-IDF feature extraction and machine learning classification algorithms.

**Note:** The project uses the UCI SMS Spam Collection dataset, which contains SMS messages rather than email messages.

## Dataset

- **Dataset:** SMS Spam Collection
- **Source:** UCI Machine Learning Repository
- **Dataset Link:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Original downloaded records:** 5,572
- **Records after duplicate removal:** 5,169
- **Features:** Message and label
- **Target classes:** Ham and Spam

### Class Distribution After Duplicate Removal

| Category | Records |
|---|---:|
| Ham | 4,516 |
| Spam | 653 |
| Total | 5,169 |

## Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn

## Project Workflow

### 1. Data Loading and Exploration
- Downloaded and loaded the SMS Spam Collection dataset.
- Examined dataset dimensions, data types and missing values.
- Analyzed the distribution of spam and ham messages.

### 2. Data Cleaning
- Removed duplicate records.
- Encoded target labels:
  - Ham = 0
  - Spam = 1

### 3. Text Preprocessing
Applied the following NLP techniques:
- Lowercase conversion.
- Tokenization.
- Removal of punctuation and non-alphabetic characters.
- Stopword removal.
- Porter stemming.

### 4. TF-IDF Feature Extraction

Used `TfidfVectorizer` to convert text messages into numerical features.

Configuration:
- N-gram range: (1, 2)
- Minimum document frequency: 2
- Maximum document frequency: 0.95
- Sublinear term frequency: Enabled

Total vocabulary features generated: **5,389**

### 5. Train-Test Split

The dataset was divided using an 80:20 split.

| Dataset | Records |
|---|---:|
| Training | 4,135 |
| Testing | 1,034 |

Used stratified sampling to maintain the class distribution.

### 6. Model Training

Two machine learning algorithms were implemented:

1. Multinomial Naive Bayes
2. Linear Support Vector Machine (Linear SVM)

## Model Evaluation

Both models were evaluated using accuracy, precision, recall and F1-score.

| Metric | Multinomial Naive Bayes | Linear SVM |
|---|---:|---:|
| Accuracy | 96.90% | 98.26% |
| Spam Precision | 100% | 95.93% |
| Spam Recall | 75.57% | 90.08% |
| Spam F1-score | 86.09% | 92.91% |

