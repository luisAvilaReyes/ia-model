import numpy as np
import pandas as pd
import json
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
import matplotlib.pyplot as plt
import seaborn as sns
import os


def evaluate_model(y_true, y_pred, y_prob=None, model_name="Model"):
    metrics = {
        "model": model_name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = round(roc_auc_score(y_true, y_prob), 4)
        except Exception:
            metrics["roc_auc"] = 0.0

    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    return metrics, cm


def plot_confusion_matrix(cm, model_name, save_path=None):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Desertor", "Desertor"],
                yticklabels=["No Desertor", "Desertor"])
    plt.title(f"Matriz de Confusión - {model_name}")
    plt.ylabel("Real")
    plt.xlabel("Predicción")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def save_results(metrics, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df = pd.DataFrame([metrics])
    df.to_csv(filepath, index=False)
    print(f"Resultados guardados en: {filepath}")
    return df


def compare_models(results_list):
    df = pd.DataFrame(results_list)
    df = df.set_index("model")
    print("\n" + "=" * 80)
    print("COMPARACIÓN DE MODELOS".center(80))
    print("=" * 80)
    print(df.to_string())
    print("=" * 80)
    return df