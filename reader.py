import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.metrics import classification_report

from preprocessing import preprocess, extract_pos_bigrams


def main():
    model_pack = joblib.load("sentiment_model.joblib")
    model      = model_pack["model"]

    ds       = load_dataset("MonoHime/ru_sentiment_dataset")
    valid_df = pd.DataFrame(ds["validation"])
    valid_df["clean"] = valid_df["text"].apply(preprocess)
    valid_df["pos"]   = valid_df["clean"].apply(extract_pos_bigrams)

    y_true = valid_df["sentiment"]
    y_pred = model.predict(valid_df[["clean", "pos"]])

    print(classification_report(y_true, y_pred))


if __name__ == "__main__":
    main()
