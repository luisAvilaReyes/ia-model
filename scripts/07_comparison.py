import os
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import roc_curve, roc_auc_score

sys.path.insert(0, os.path.join("D:", os.sep, "modelo-IA", "scripts"))
from preprocessing import load_and_split

RESULTS_DIR = os.path.join("D:", os.sep, "modelo-IA", "results")
MODEL_DIR = os.path.join("D:", os.sep, "modelo-IA", "models")
MODEL_FILES = [
    "rf_results.csv",
    "xgboost_results.csv",
    "mlp_results.csv",
    "stacking_results.csv",
    "adaboost_svm_results.csv",
]

METRICS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1-Score",
    "roc_auc": "ROC-AUC",
}
COLORS = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6", "#f39c12"]


def load_all_results():
    dfs = []
    for fname in MODEL_FILES:
        fp = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(fp):
            print(f"  ⚠ No encontrado: {fname}")
            continue
        df = pd.read_csv(fp)
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    combined = combined[["model"] + METRICS]
    return combined


def print_table(df):
    print("\n" + "=" * 90)
    print("TABLA COMPARATIVA DE MODELOS".center(90))
    print("=" * 90)
    print(df.to_string(index=False))
    print("=" * 90)


def print_ranking(df):
    ranked = df.sort_values("f1_score", ascending=False).reset_index(drop=True)
    ranked["rank"] = range(1, len(ranked) + 1)
    print("\n" + "=" * 90)
    print("RANKING FINAL (por F1-Score)".center(90))
    print("=" * 90)
    for _, row in ranked.iterrows():
        emoji = "[1]" if row["rank"] == 1 else "[2]" if row["rank"] == 2 else "[3]" if row["rank"] == 3 else "   "
        tie = ""
        if row["rank"] == 1:
            tied = ranked[ranked["f1_score"] == row["f1_score"]]
            if len(tied) > 1:
                tie = f" (empatado con {len(tied) - 1} modelo(s))"
        print(f"  {emoji} #{int(row['rank'])}: {row['model']:20s}  F1={row['f1_score']:.4f}{tie}")
    print("=" * 90)

    best_f1 = ranked["f1_score"].iloc[0]
    best_models = ranked[ranked["f1_score"] == best_f1]
    if len(best_models) > 1:
        best = best_models.sort_values("roc_auc", ascending=False).iloc[0]
        print(f"\n>> Mejor modelo (desempate por ROC-AUC): {best['model']} (F1={best['f1_score']}, AUC={best['roc_auc']})")
    else:
        best = best_models.iloc[0]
        print(f"\n>> Mejor modelo: {best['model']} (F1={best['f1_score']:.4f})")
    return ranked


def plot_comparison(df, save_path):
    x = np.arange(len(METRICS))
    width = 0.15
    n_models = len(df)

    fig, ax = plt.subplots(figsize=(14, 7))
    for i, (_, row) in enumerate(df.iterrows()):
        values = [row[m] for m in METRICS]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=row["model"], color=COLORS[i % len(COLORS)])
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=7, rotation=45)

    ax.set_ylabel("Score")
    ax.set_title("Comparación de Modelos - Predicción de Deserción Estudiantil", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS[m] for m in METRICS])
    ax.set_ylim(0, 1.15)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\nGráfico comparativo guardado en: {os.path.basename(save_path)}")


def plot_roc_curves(save_path):
    models_info = [
        ("Random Forest", "random_forest.pkl", COLORS[0]),
        ("XGBoost", "xgboost.pkl", COLORS[1]),
        ("MLP", "mlp.pkl", COLORS[2]),
        ("Stacking", "stacking.pkl", COLORS[3]),
        ("AdaBoost+SVM", "adaboost_svm.pkl", COLORS[4]),
    ]

    X_train, X_test, y_train, y_test, feature_names = load_and_split()

    fig, ax = plt.subplots(figsize=(10, 8))

    for name, fname, color in models_info:
        fp = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(fp):
            print(f"  Modelo no encontrado: {fname}")
            continue

        pipeline = joblib.load(fp)
        try:
            y_prob = pipeline.predict_proba(X_test)[:, 1]
        except AttributeError:
            y_prob = pipeline.decision_function(X_test)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color=color, lw=2.5, label=f"{name} (AUC={auc:.4f})")
        print(f"  {name:20s} ROC-AUC = {auc:.4f}")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Clasificador aleatorio")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Tasa de Falsos Positivos (FPR)", fontsize=12)
    ax.set_ylabel("Tasa de Verdaderos Positivos (TPR)", fontsize=12)
    ax.set_title("Curvas ROC - Comparación de Modelos", fontsize=14)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\nCurvas ROC guardadas en: {os.path.basename(save_path)}")


def main():
    print("=" * 90)
    print("COMPARACIÓN FINAL DE MODELOS".center(90))
    print("=" * 90)

    df = load_all_results()
    print_table(df)

    ranked = print_ranking(df)

    comparison_path = os.path.join(RESULTS_DIR, "comparison_table.csv")
    df.to_csv(comparison_path, index=False)
    print(f"\nTabla comparativa guardada en: comparison_table.csv")

    plot_comparison(df, os.path.join(RESULTS_DIR, "comparison_barplot.png"))

    print("\n" + "=" * 90)
    print("CURVAS ROC".center(90))
    print("=" * 90)
    plot_roc_curves(os.path.join(RESULTS_DIR, "comparison_roc_curves.png"))

    print("\n" + "=" * 90)
    print("COMPARACIÓN FINAL COMPLETADA".center(90))
    print("=" * 90)
    return df


if __name__ == "__main__":
    df = main()
