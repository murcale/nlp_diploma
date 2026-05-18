import os

import fasttext
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import (
    MODEL_SENT, MODEL_SENT_BDS, MODEL_SENT_NB,
    MODEL_SENT_SVC, MODEL_SENT_FT, MODEL_TOPIC,
    RUBERT_NAME, RUBERT_MAX_LEN,
)
from preprocessing import extract_pos_bigrams
from sarcasm_rules import (
    sarcasm_is_triggered, latent_negative_override,
    has_positive, has_negative, positive_is_certain,
)
from training import (
    train_sentiment_only, train_sentiment_twit,
    train_sentiment_nb, train_sentiment_fasttext,
    train_sentiment_svc, train_topic_only,
)

# FastText
def fasttext_predict(model, text: str) -> tuple[int, float]:
    labels, probs = model.predict(text, k=1)
    return int(labels[0].replace("__label__", "")), float(probs[0])

# RuBERT topic

def bert_topic_predict(topic_pack: dict, text: str) -> tuple[str, float]:
    model     = topic_pack["model"]
    tokenizer = topic_pack["tokenizer"]
    id2label  = topic_pack["id2label"]

    enc = tokenizer(
        text, truncation=True, padding=True,
        max_length=RUBERT_MAX_LEN, return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**enc).logits
        proba  = F.softmax(logits, dim=-1)[0]

    confidence = float(proba.max())
    pred_id    = int(proba.argmax())
    topic      = id2label[pred_id]

    if confidence < 0.6:
        topic = "другое"

    return topic, confidence


def _load_bert_topic() -> dict:
    checkpoint = torch.load(MODEL_TOPIC, map_location="cpu", weights_only=False)
    id2label   = checkpoint["id2label"]

    model = AutoModelForSequenceClassification.from_pretrained(
        RUBERT_NAME, num_labels=len(id2label)
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(RUBERT_NAME)
    return {"model": model, "tokenizer": tokenizer, "id2label": id2label}

# Ансамблевое предсказание тональности
def ensemble_predict(models: dict, text: str) -> tuple[int, float]:
    _pos_certain  = positive_is_certain(text)
    _latent_neg   = latent_negative_override(text)

    w_svc, w_ft, w_old = (0.35, 0.45, 0.20) if len(text.split()) <= 5 else (0.45, 0.30, 0.25)

    df = pd.DataFrame([{"clean": text, "pos": extract_pos_bigrams(text)}])
    old_proba = models["old"]["model"].predict_proba(df)[0]
    svc_proba = models["SVC"]["model"].predict_proba([text])[0]

    ft_labels, ft_probs = models["FT"]["model"].predict(text, k=3)
    ft_proba = np.zeros(3)
    for lbl, p in zip(ft_labels, ft_probs):
        ft_proba[int(lbl.replace("__label__", ""))] = p
    ft_proba  = ft_proba ** 0.85
    ft_proba /= ft_proba.sum()
    ft_conf   = ft_proba.max()

    if has_positive(text) and has_negative(text) and ft_conf < 0.80:
        w_ft += 0.15; w_svc -= 0.10; w_old -= 0.05

    def entropy(p):
        return -np.sum(p * np.log(p + 1e-9))

    if entropy(old_proba) + entropy(svc_proba) > 1.4:
        w_ft += 0.10; w_svc -= 0.05; w_old -= 0.05

    if _pos_certain:
        raw_pos   = w_old * old_proba[1] + w_svc * svc_proba[1] + w_ft * ft_proba[1]
        boost     = max(raw_pos * 1.5, 0.70)
        remainder = max(1.0 - boost, 0.0)
        denom     = old_proba[0] + old_proba[2] + 1e-9
        boosted   = np.array([
            old_proba[0] / denom * remainder,
            boost,
            old_proba[2] / denom * remainder,
        ])
        boosted  /= boosted.sum()
        old_proba = 0.4 * old_proba + 0.6 * boosted
        svc_proba = 0.4 * svc_proba + 0.6 * boosted
        ft_proba  = 0.4 * ft_proba  + 0.6 * boosted

    if not _pos_certain and (sarcasm_is_triggered(text) or _latent_neg):
        raw_neg   = w_old * old_proba[2] + w_svc * svc_proba[2] + w_ft * ft_proba[2]
        boost     = max(raw_neg * 1.5, 0.55)
        remainder = max(1.0 - boost, 0.0)
        denom     = old_proba[0] + old_proba[1] + 1e-9
        boosted   = np.array([
            old_proba[0] / denom * remainder,
            old_proba[1] / denom * remainder,
            boost,
        ])
        boosted  /= boosted.sum()
        old_proba = 0.4 * old_proba + 0.6 * boosted
        svc_proba = 0.4 * svc_proba + 0.6 * boosted
        ft_proba  = 0.4 * ft_proba  + 0.6 * boosted

    w_ft  = max(w_ft,  0.25)
    w_svc = max(w_svc, 0.20)
    w_old = max(w_old, 0.15)
    total = w_ft + w_svc + w_old
    w_ft /= total; w_svc /= total; w_old /= total

    probs = w_old * old_proba + w_svc * svc_proba + w_ft * ft_proba
    probs /= probs.sum()
    pred_id = int(np.argmax(probs))
    return pred_id, float(probs[pred_id])

# Загрузка всех моделей
def load_models() -> tuple[dict, dict]:
    models = {}

    def _get(path, train_fn, key):
        if not os.path.exists(path):
            print(f"Модель не найдена: {path} — обучаю…")
            train_fn()
        models[key] = joblib.load(path)

    _get(MODEL_SENT,     train_sentiment_only,  "old")
    _get(MODEL_SENT_BDS, train_sentiment_twit,  "BDS")
    _get(MODEL_SENT_NB,  train_sentiment_nb,    "NB")
    _get(MODEL_SENT_SVC, train_sentiment_svc,   "SVC")

    ft_acc_path = "sentiment_fasttext_acc.joblib"
    if not os.path.exists(MODEL_SENT_FT):
        print(f"Модель не найдена: {MODEL_SENT_FT} — обучаю…")
        train_sentiment_fasttext()
    models["FT"] = {
        "model":    fasttext.load_model(MODEL_SENT_FT),
        "accuracy": joblib.load(ft_acc_path)["accuracy"],
    }

    if not os.path.exists(MODEL_TOPIC):
        print(f"Модель не найдена: {MODEL_TOPIC} — обучаю…")
        train_topic_only()
    topic_model = _load_bert_topic()

    return models, topic_model
