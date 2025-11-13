import streamlit as st
import re
import pandas as pd
import nltk
import os
import pickle
import time
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Download required NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

# Streamlit setup
st.set_page_config(page_title="Fake News Detector", layout="centered")
st.title("📰 Fake News Detector (High Accuracy Version)")

MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

# -----------------------------
# Load Dataset
# -----------------------------
if not os.path.exists("train.csv"):
    st.error("❌ train.csv not found in this folder.")
    st.stop()

news_df = pd.read_csv('train.csv', encoding='latin1', low_memory=False)
news_df = news_df.loc[:, ~news_df.columns.str.contains('^Unnamed')]
news_df = news_df.fillna(' ')

# ✅ Expect columns: Serial number | Title | Text | Label
expected_cols = ['title', 'text', 'label']
if not all(col.lower() in [c.lower() for c in news_df.columns] for col in expected_cols):
    st.error("❌ CSV must contain: Serial number, Title, Text, and Label columns (label = 0/1).")
    st.stop()

# Normalize column names (to lowercase)
news_df.columns = [c.lower().strip() for c in news_df.columns]

# Combine title + text for full content
news_df['content'] = news_df['title'] + ' ' + news_df['text']

# -----------------------------
# Text Cleaning with Lemmatization
# -----------------------------
lemmatizer = WordNetLemmatizer()
def clean_text(content):
    content = re.sub('[^a-zA-Z]', ' ', content)
    content = content.lower().split()
    content = [lemmatizer.lemmatize(word) for word in content if word not in stopwords.words('english')]
    return ' '.join(content)

# -----------------------------
# Load or Train Model
# -----------------------------
if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    st.success("✅ Loading saved model and vectorizer...")
    model = pickle.load(open(MODEL_PATH, 'rb'))
    vector = pickle.load(open(VECTORIZER_PATH, 'rb'))
else:
    st.warning("⚙️ No saved model found — training new model (only first run)...")

    # ✅ Progress bar for cleaning
    progress = st.progress(0)
    status = st.empty()
    cleaned = []
    total = len(news_df)

    for i, text in enumerate(news_df['content']):
        cleaned.append(clean_text(text))
        if (i + 1) % 200 == 0 or (i + 1) == total:
            percent = int(((i + 1) / total) * 100)
            progress.progress(percent)
            status.text(f"🧹 Cleaning text... {i+1}/{total} ({percent}%)")
            time.sleep(0.01)

    news_df['content'] = cleaned
    progress.empty()
    status.text("✅ Preprocessing complete!")

    # -----------------------------
    # TF-IDF Vectorization (unigram + bigram)
    # -----------------------------
    vector = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X = vector.fit_transform(news_df['content'].values)
    y = news_df['label'].values  # already 0 or 1

    # -----------------------------
    # Split Data (70% train, 30% test)
    # -----------------------------
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    # -----------------------------
    # Train Random Forest Model
    # -----------------------------
    with st.spinner("⚙️ Training Random Forest model..."):
        model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        model.fit(X_train, Y_train)

    # -----------------------------
    # Save model + vectorizer
    # -----------------------------
    pickle.dump(model, open(MODEL_PATH, 'wb'))
    pickle.dump(vector, open(VECTORIZER_PATH, 'wb'))

    # -----------------------------
    # Evaluate Accuracy
    # -----------------------------
    y_pred = model.predict(X_test)
    acc = accuracy_score(Y_test, y_pred)
    st.success(f"✅ Model trained & saved successfully! 🎯 Accuracy: **{acc*100:.2f}%**")

    st.write("📊 **Classification Report:**")
    st.text(classification_report(Y_test, y_pred))

# -----------------------------
# Streamlit Prediction Section
# -----------------------------
st.subheader("Enter a news title and text to check:")
title_input = st.text_input("📰 Enter the news title:")
text_input = st.text_area("✍️ Enter the news text/article:")

if st.button("Predict"):
    input_text = title_input + ' ' + text_input
    if input_text.strip():
        input_data = vector.transform([input_text])
        pred = model.predict(input_data)[0]
        if pred == 0:
            st.error("🚨 The News is **Fake (Label = 0)**")
        else:
            st.success("✅ The News is **Real (Label = 1)**")
    else:
        st.warning("⚠️ Please enter both title and text first.")
