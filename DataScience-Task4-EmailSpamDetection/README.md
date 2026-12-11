@'
# Email Spam Detection with Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-NLP%20%26%20Classification-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![TF-IDF](https://img.shields.io/badge/NLP-TF--IDF%20Vectorizer-2B6CB0?style=for-the-badge)
![Status](https://img.shields.io/badge/OIBSIP-Task%204-2EA44F?style=for-the-badge)

> **Oasis Infobyte Data Science Internship (`OIBSIP`)** — Detecting spam vs. legitimate (`ham`) messages using TF-IDF text vectorization and supervised machine learning classifiers.

---

## Project Overview

This project builds a text classification pipeline in Python to separate unwanted spam messages from normal messages. It covers text preprocessing, exploratory length and class distribution analysis, TF-IDF feature extraction, model comparison, and keyword interpretability.

---

## Pipeline & Deliverables

| Stage | What Was Done | Output / Artifact |
| :--- | :--- | :--- |
| **1. Text Cleaning** | Removed duplicates/nulls, normalized case, stripped punctuation and extra whitespace | Cleaned text corpus |
| **2. Exploratory Analysis** | Checked class balance (`ham` vs. `spam`) and message character length distributions | `class_distribution.png`, `message_length_distribution.png` |
| **3. Feature Extraction** | Converted cleaned messages into TF-IDF vectors (`stop_words='english'`, top 3,000 features) | Sparse TF-IDF feature matrix |
| **4. Model Evaluation** | Trained **Multinomial Naive Bayes** and **Logistic Regression** on an 80/20 stratified split | `spam_confusion_matrices.png` & metrics report |
| **5. Keyword Analysis** | Extracted the highest-weighted spam indicator words from Naive Bayes log-odds | `top_spam_keywords.png` |

---

## Visual Highlights

### Class Balance & Message Length Spread
| Ham vs. Spam Count | Message Length Distribution |
| :---: | :---: |
| ![Ham vs. Spam Message Count](class_distribution.png) | ![Message Length Distribution](message_length_distribution.png) |

### Confusion Matrices & Top Spam Keywords
| Model Confusion Matrices | Top 15 Spam Indicator Words |
| :---: | :---: |
| ![Confusion Matrices](spam_confusion_matrices.png) | ![Top 15 Spam Words](top_spam_keywords.png) |

---

## Folder Contents

```text
DataScience-Task4-EmailSpamDetection/
├── spam_detection.py
├── class_distribution.png
├── message_length_distribution.png
├── spam_confusion_matrices.png
├── top_spam_keywords.png
└── README.md