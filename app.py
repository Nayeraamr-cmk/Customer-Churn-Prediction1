import json
import pickle
import re
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
import torch
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "saved_models"

st.set_page_config(page_title="COVID Tweet Sentiment", page_icon="💬", layout="centered")
st.title("💬 COVID-19 Tweet Sentiment Analysis")
st.write("Enter a tweet and choose a trained model to predict its sentiment.")

@st.cache_resource
def load_common_files():
    with open(MODEL_DIR / "label_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    with open(MODEL_DIR / "keras_tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open(MODEL_DIR / "sequence_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    return encoder, tokenizer, config

@st.cache_resource
def load_keras_model(model_name):
    filename = "lstm_model.keras" if model_name == "BiLSTM" else "rnn_model.keras"
    path = MODEL_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Train the notebook and save the model first.")
    return tf.keras.models.load_model(path)

@st.cache_resource
def load_distilbert():
    path = MODEL_DIR / "distilbert_sentiment_model"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Fine-tune DistilBERT in the notebook first.")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()
    return tokenizer, model

# Keep the app preprocessing aligned with the notebook. Install the same packages
# (contractions, emoji, nltk) and download the WordNet/stopword resources.
@st.cache_resource
def preprocessing_resources():
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    import contractions
    import emoji
    try:
        stop_words = set(stopwords.words("english"))
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        stop_words = set(stopwords.words("english"))
    stop_words -= {"not", "no", "nor", "never"}
    return stop_words, WordNetLemmatizer(), contractions, emoji

def preprocess_text(text):
    stop_words, lemmatizer, contractions, emoji = preprocessing_resources()
    text = str(text).lower()
    text = contractions.fix(text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zA-Z_\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in stop_words and (len(t) > 1 or t in {"not", "no", "nor", "never"})]
    return " ".join(tokens)

try:
    label_encoder, keras_tokenizer, sequence_config = load_common_files()
except Exception as exc:
    st.error(f"Could not load shared model files: {exc}")
    st.info("Train the notebook first so the saved_models folder contains the tokenizer, label encoder, and sequence_config.json.")
    st.stop()

model_choice = st.selectbox("Choose a model", ["BiLSTM", "Simple RNN", "DistilBERT"])
tweet = st.text_area("Enter a tweet or any text", height=150,
                     placeholder="Example: I feel hopeful today because things are getting better.")
predict_clicked = st.button("Predict sentiment", type="primary", use_container_width=True)

if predict_clicked:
    if not tweet.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            with st.spinner("Analyzing text..."):
                if model_choice in ["BiLSTM", "Simple RNN"]:
                    cleaned = preprocess_text(tweet)
                    sequence = keras_tokenizer.texts_to_sequences([cleaned])
                    padded = pad_sequences(
                        sequence,
                        maxlen=int(sequence_config["max_len"]),
                        padding="post",
                        truncating="post"
                    )
                    model = load_keras_model(model_choice)
                    probabilities = model.predict(padded, verbose=0)[0]
                else:
                    bert_tokenizer, bert_model = load_distilbert()
                    inputs = bert_tokenizer(
                        tweet, return_tensors="pt", truncation=True,
                        padding="max_length", max_length=128
                    )
                    with torch.no_grad():
                        logits = bert_model(**inputs).logits
                        probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]

                predicted_index = int(np.argmax(probabilities))
                predicted_label = label_encoder.inverse_transform([predicted_index])[0]
                confidence = float(probabilities[predicted_index])

            st.subheader("Prediction")
            st.success(f"Predicted sentiment: **{predicted_label}**")
            st.metric("Confidence", f"{confidence:.2%}")
            st.subheader("Class probabilities")
            for label, probability in zip(label_encoder.classes_, probabilities):
                st.write(f"**{label}** — {float(probability):.2%}")
                st.progress(float(probability))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.caption("Check that the selected model has been trained and saved in saved_models/.")
