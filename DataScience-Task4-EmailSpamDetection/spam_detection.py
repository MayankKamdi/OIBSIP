import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

plt.style.use("seaborn-v0_8-whitegrid")

# Always work inside the folder where this script lives
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# 1. Load dataset from this folder (handles latin-1 encoding used by spam.csv)
csv_files = glob.glob("*.csv")
if not csv_files:
    raise FileNotFoundError("Put 'spam.csv' inside DataScience-Task4-EmailSpamDetection first.")

df = pd.read_csv(csv_files[0], encoding="latin-1")
print("Loaded file:", csv_files[0])
print("Initial shape:", df.shape)

# Keep only the label and message columns
if "v1" in df.columns and "v2" in df.columns:
    df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
else:
    df = df.iloc[:, :2].copy()
    df.columns = ["label", "message"]

# 2. Clean text & labels
df = df.dropna().drop_duplicates().copy()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df = df[df["label"].isin(["ham", "spam"])].copy()
df["target"] = df["label"].map({"ham": 0, "spam": 1})


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["clean_message"] = df["message"].apply(clean_text)
df["msg_length"] = df["message"].astype(str).str.len()

print("\nShape after cleaning:", df.shape)
print("\nClass distribution:")
print(df["label"].value_counts())
print("\nAverage message length by class:")
print(df.groupby("label")["msg_length"].mean().round(1))

# 3. Exploratory Visualizations
plt.figure(figsize=(7, 4.5))
counts = df["label"].value_counts()
sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=["#2b6cb0", "#e53e3e"], legend=False)
plt.title("Ham vs. Spam Message Count")
plt.xlabel("Message Class")
plt.ylabel("Number of Messages")
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=200)
plt.close()

plt.figure(figsize=(8, 4.5))
sns.histplot(data=df, x="msg_length", hue="label", bins=40, kde=True, palette=["#2b6cb0", "#e53e3e"])
plt.title("Message Length Distribution: Ham vs. Spam")
plt.xlabel("Message Length (characters)")
plt.ylabel("Count")
plt.xlim(0, 400)
plt.tight_layout()
plt.savefig("message_length_distribution.png", dpi=200)
plt.close()

# 4. Train/Test Split (80/20) & TF-IDF Feature Extraction
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_message"], df["target"], test_size=0.2, random_state=42, stratify=df["target"]
)

vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5. Train & Evaluate Naive Bayes and Logistic Regression
models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

results = []
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for (name, model), ax in zip(models.items(), axes):
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    results.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1})

    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, target_names=["Ham", "Spam"]))

    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"], ax=ax)
    ax.set_title(f"{name}\nAccuracy: {acc:.2%}")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

plt.tight_layout()
plt.savefig("spam_confusion_matrices.png", dpi=200)
plt.close()

# 6. Top Spam Indicator Words (from Naive Bayes log probabilities)
nb_model = models["Multinomial Naive Bayes"]
feature_names = np.array(vectorizer.get_feature_names_out())
spam_log_ratio = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]
top_spam_idx = np.argsort(spam_log_ratio)[-15:]

plt.figure(figsize=(9, 5))
plt.barh(feature_names[top_spam_idx], spam_log_ratio[top_spam_idx], color="#dd6b20")
plt.title("Top 15 Words Most Associated with Spam")
plt.xlabel("Log-Odds Score (Spam vs. Ham)")
plt.tight_layout()
plt.savefig("top_spam_keywords.png", dpi=200)
plt.close()

# 7. Quick Live Prediction Check
sample_messages = [
    "Congratulations! You have won a FREE Rs. 10,000 gift voucher. Reply WIN now to claim!",
    "Hey, are we still meeting at the library at 4 pm to review the project?",
]
sample_clean = [clean_text(m) for m in sample_messages]
sample_preds = nb_model.predict(vectorizer.transform(sample_clean))

print("\n=== SAMPLE PREDICTIONS ===")
for msg, pred in zip(sample_messages, sample_preds):
    tag = "SPAM" if pred == 1 else "HAM"
    print(f"[{tag}] {msg}")

print("\nSaved charts: class_distribution.png, message_length_distribution.png, spam_confusion_matrices.png, top_spam_keywords.png")