"""Plot helpers based on matplotlib."""
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

matplotlib.use("Agg")


def confusion_figure(y_true, y_pred, path):
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax)
    fig.savefig(path)
    plt.close(fig)


def accuracy_bars(names, values, path):
    fig, ax = plt.subplots()
    ax.bar(names, values)
    ax.set_ylim(0, 1)
    fig.savefig(path)
    plt.close(fig)
