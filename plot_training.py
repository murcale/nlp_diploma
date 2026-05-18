import joblib
import matplotlib.pyplot as plt


def plot_training_history():
    hist_tfidf = joblib.load("history_tfidf.joblib")
    hist_pos   = joblib.load("history_tfidf_pos.joblib")

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(hist_tfidf) + 1), hist_tfidf,
             label="TF-IDF", linewidth=2)
    plt.plot(range(1, len(hist_pos) + 1), hist_pos,
             label="TF-IDF + POS", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("Validation Accuracy per Epoch")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_training_history()
