
import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import re
import html
import unicodedata

from tensorflow.keras.preprocessing.sequence import pad_sequences


with open("tokenizer.pkl","rb") as f:
    tokenizer=pickle.load(f)


model=tf.keras.models.load_model(
    "lstm_model.keras"
)

MAX_LEN=35


def clean_text(text):

    text=str(text)

    text=html.unescape(text)

    text=unicodedata.normalize(
        'NFKD',
        text
    )

    text=re.sub(
        r'http\\S+|www\\S+',
        '',
        text
    )

    text=re.sub(
        r'@\\w+',
        '',
        text
    )

    text=re.sub(
        r'[^a-zA-Z0-9$.,!?%:\\-\\s]',
        ' ',
        text
    )

    text=text.lower()

    text=re.sub(
        r'\\s+',
        ' ',
        text
    )

    return text.strip()


st.title(
"Financial News Sentiment Predictor"
)

st.write(
"Predict Bearish / Bullish / Neutral sentiment"
)

text=st.text_area(
"Enter financial tweet"
)


if st.button("Predict"):

    cleaned=clean_text(text)

    seq=tokenizer.texts_to_sequences(
        [cleaned]
    )

    padded=pad_sequences(
        seq,
        maxlen=MAX_LEN,
        padding='post'
    )


    pred=model.predict(
        padded,
        verbose=0
    )[0]


    labels=[
        "Bearish",
        "Bullish",
        "Neutral"
    ]


    sentiment=labels[
        np.argmax(pred)
    ]


    st.subheader(
        f"Prediction: {sentiment}"
    )


    chart={

        "Bearish":pred[0],
        "Bullish":pred[1],
        "Neutral":pred[2]

    }

    st.bar_chart(chart)
