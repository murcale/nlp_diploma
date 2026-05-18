import time

import joblib
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import (
    MODEL_SENT, MODEL_SENT_BDS, MODEL_SENT_NB,
    MODEL_SENT_SVC, MODEL_SENT_FT, MODEL_TOPIC,
    RUBERT_NAME, RUBERT_MAX_LEN,
)
from preprocessing import preprocess, extract_pos_bigrams
from topics import TOPIC_DATA

#TF-IDF

def train_sentiment_twit():
    ds = load_dataset("MonoHime/ru_sentiment_dataset")
    df = pd.DataFrame(ds["train"])
    df = df[df["text"].str.contains("[а-яё]", regex=True, na=False)]
    df.rename(columns={"label": "sentiment"}, inplace=True)

    train_df, valid_df = train_test_split(
        df, test_size=0.2, random_state=53, stratify=df["sentiment"]
    )
    train_df["clean"] = train_df["text"].apply(preprocess)
    valid_df["clean"] = valid_df["text"].apply(preprocess)

    vect = FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_df=0.9, sublinear_tf=True)),
        ("c", TfidfVectorizer(analyzer="char", ngram_range=(2, 5))),
    ])
    X_train = vect.fit_transform(train_df["clean"])
    X_valid  = vect.transform(valid_df["clean"])
    y_train, y_valid = train_df["sentiment"].values, valid_df["sentiment"].values

    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights = dict(zip(np.unique(y_train), weights))

    clf = SGDClassifier(
        loss="log_loss", max_iter=1, learning_rate="invscaling",
        eta0=0.5, alpha=1e-8, power_t=0.25,
        n_jobs=-1, class_weight=class_weights, random_state=53,
    )

    history = []
    for ep in range(1, 101):
        clf.partial_fit(X_train, y_train, classes=[0, 1, 2])
        va_acc = accuracy_score(y_valid, clf.predict(X_valid))
        history.append(va_acc)
        print(f"[TF-IDF] Epoch {ep:03d} | val_acc = {va_acc:.4f}")

    print("=" * 50)
    print(f"TF-IDF accuracy: {va_acc:.4f}")
    print("=" * 50)

    pipe = Pipeline([("features", vect), ("clf", clf)])
    joblib.dump({"model": pipe, "accuracy": va_acc}, MODEL_SENT_BDS)
    joblib.dump(history, "history_tfidf.joblib")
    print("TF-IDF модель сохранена →", MODEL_SENT_BDS)

# Тональность: TF-IDF + POS-биграммы

def train_sentiment_only():
    ds = load_dataset("MonoHime/ru_sentiment_dataset")
    train_df = pd.DataFrame(ds["train"])[["text", "sentiment"]]
    valid_df = pd.DataFrame(ds["validation"])[["text", "sentiment"]]

    for df in (train_df, valid_df):
        df["clean"] = df["text"].apply(preprocess)
        df["pos"]   = df["clean"].apply(extract_pos_bigrams)

    vect = ColumnTransformer(
        transformers=[
            ("w",   TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_df=0.9, sublinear_tf=True), "clean"),
            ("c",   TfidfVectorizer(analyzer="char", ngram_range=(3, 4), min_df=20), "clean"),
            ("pos", TfidfVectorizer(min_df=10, max_features=20_000, binary=True), "pos"),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )

    t0 = time.time()
    print("TF-IDF + POS fit_transform…")
    X_train = vect.fit_transform(train_df)
    print(f"  done in {time.time() - t0:.1f}s, shape={X_train.shape}")
    X_valid = vect.transform(valid_df)

    y_train, y_valid = train_df["sentiment"].values, valid_df["sentiment"].values
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes, weights))

    clf = SGDClassifier(
        loss="log_loss", max_iter=1, learning_rate="invscaling",
        eta0=0.5, alpha=1e-8, power_t=0.25,
        n_jobs=-1, class_weight=class_weights, random_state=53,
    )

    history = []
    for ep in range(1, 101):
        clf.partial_fit(X_train, y_train, classes=[0, 1, 2])
        va_acc = accuracy_score(y_valid, clf.predict(X_valid))
        history.append(va_acc)
        print(f"[TF-IDF+POS] Epoch {ep:03d} | val_acc = {va_acc:.4f}")

    print("=" * 50)
    print(f"TF-IDF + POS accuracy: {va_acc:.4f}")
    print("=" * 50)

    pipe = Pipeline([("features", vect), ("clf", clf)])
    joblib.dump({"model": pipe, "accuracy": va_acc}, MODEL_SENT)
    joblib.dump(history, "history_tfidf_pos.joblib")
    print("TF-IDF+POS модель сохранена →", MODEL_SENT)

# Тональность: Naive Bayes
def train_sentiment_nb():
    ds = load_dataset("MonoHime/ru_sentiment_dataset")
    train_df = pd.DataFrame(ds["train"])
    valid_df = pd.DataFrame(ds["validation"])

    train_df["clean"] = train_df["text"].apply(preprocess)
    valid_df["clean"] = valid_df["text"].apply(preprocess)

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True)),
        ("clf",   MultinomialNB(alpha=0.1)),
    ])
    pipe.fit(train_df["clean"], train_df["sentiment"])
    va_acc = accuracy_score(valid_df["sentiment"], pipe.predict(valid_df["clean"]))

    joblib.dump({"model": pipe, "accuracy": va_acc}, MODEL_SENT_NB)
    print(f"Naive Bayes accuracy = {va_acc:.3f} → {MODEL_SENT_NB}")

# Тональность: FastText
def _save_fasttext_data(df: pd.DataFrame, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            f.write(f"__label__{row['sentiment']} {preprocess(row['text'])}\n")


def train_sentiment_fasttext():
    import fasttext

    ds = load_dataset("MonoHime/ru_sentiment_dataset")
    train_df = pd.DataFrame(ds["train"])
    valid_df = pd.DataFrame(ds["validation"])

    _save_fasttext_data(train_df, "ft_train.txt")
    _save_fasttext_data(valid_df, "ft_valid.txt")

    model = fasttext.train_supervised(
        input="ft_train.txt", lr=0.5, epoch=25, wordNgrams=2, dim=100, loss="softmax"
    )
    _, precision, _ = model.test("ft_valid.txt")
    model.save_model(MODEL_SENT_FT)

    joblib.dump({"accuracy": precision}, "sentiment_fasttext_acc.joblib")
    print(f"FastText accuracy = {precision:.3f} → {MODEL_SENT_FT}")


# Тональность: LinearSVC + TF-IDF
def train_sentiment_svc():
    ds = load_dataset("MonoHime/ru_sentiment_dataset")
    train_df = pd.DataFrame(ds["train"])
    valid_df = pd.DataFrame(ds["validation"])

    train_df["clean"] = train_df["text"].apply(preprocess)
    valid_df["clean"] = valid_df["text"].apply(preprocess)

    tfidf = TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_df=0.9, sublinear_tf=True)
    X_tr  = tfidf.fit_transform(train_df["clean"])
    X_val = tfidf.transform(valid_df["clean"])

    svc = LinearSVC(C=1.5, class_weight="balanced", random_state=53)
    svc.fit(X_tr, train_df["sentiment"])

    calibrator = CalibratedClassifierCV(svc, method="sigmoid", cv=5)
    calibrator.fit(X_tr, train_df["sentiment"])

    val_acc = accuracy_score(valid_df["sentiment"], calibrator.predict(X_val))
    print("=" * 50)
    print(f"LinearSVC accuracy: {val_acc:.4f}")
    print("=" * 50)

    pipe = Pipeline([("tfidf", tfidf), ("clf", calibrator)])
    joblib.dump({"model": pipe, "accuracy": val_acc}, MODEL_SENT_SVC)
    print(f"LinearSVC модель сохранена → {MODEL_SENT_SVC}")

# Тема: RuBERT (cointegrated/rubert-tiny2)
class _TopicDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.enc    = tokenizer(texts, truncation=True, padding=True,
                                max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()}, self.labels[i]


def train_topic_only():
    all_texts, all_labels = [], []
    for label, examples in TOPIC_DATA.items():
        all_texts.extend(examples)
        all_labels.extend([label] * len(examples))

    print(f"Топик-датасет: {len(all_texts)} примеров, "
          f"{len(TOPIC_DATA)} классов: {sorted(TOPIC_DATA.keys())}")

    classes  = sorted(set(all_labels))
    label2id = {l: i for i, l in enumerate(classes)}
    id2label = {i: l for l, i in label2id.items()}
    y = [label2id[l] for l in all_labels]

    tokenizer = AutoTokenizer.from_pretrained(RUBERT_NAME)

    X_tr, X_te, y_tr, y_te = train_test_split(
        all_texts, y, test_size=0.2, random_state=53, stratify=y
    )
    train_ds = _TopicDataset(X_tr, y_tr, tokenizer, RUBERT_MAX_LEN)
    test_ds  = _TopicDataset(X_te, y_te, tokenizer, RUBERT_MAX_LEN)
    train_dl = DataLoader(train_ds, batch_size=16, shuffle=True)
    test_dl  = DataLoader(test_ds,  batch_size=32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    model = AutoModelForSequenceClassification.from_pretrained(
        RUBERT_NAME, num_labels=len(classes)
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)

    for epoch in range(5):
        model.train()
        total_loss = 0.0
        for batch, labels in train_dl:
            batch  = {k: v.to(device) for k, v in batch.items()}
            labels = labels.to(device)
            out    = model(**batch, labels=labels)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += out.loss.item()

        model.eval()
        correct = 0
        with torch.no_grad():
            for batch, labels in test_dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                preds = model(**batch).logits.argmax(-1).cpu()
                correct += (preds == labels).sum().item()
        acc = correct / len(test_ds)
        print(f"Epoch {epoch + 1}/5 | loss={total_loss / len(train_dl):.4f} | val_acc={acc:.4f}")

    torch.save(
        {"model_state": model.state_dict(), "id2label": id2label, "label2id": label2id},
        MODEL_TOPIC,
        _use_new_zipfile_serialization=True,
    )
    print(f"Topic model accuracy: {acc:.4f}")
    print(f"RuBERT topic model сохранена → {MODEL_TOPIC}")