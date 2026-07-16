import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATA_PATH = os.path.join("D:", os.sep, "modelo-IA", "Educational_Management_Dataset.csv")
RESULTS_DIR = os.path.join("D:", os.sep, "modelo-IA", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_data(path):
    df = pd.read_csv(path)
    print(f"Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
    return df


def basic_info(df):
    print("\n" + "=" * 70)
    print("INFORMACIÓN BÁSICA DEL DATASET")
    print("=" * 70)
    print(f"Columnas: {list(df.columns)}")
    print(f"\nTipos de datos:\n{df.dtypes}")
    print(f"\nValores nulos por columna:\n{df.isnull().sum()}")
    print(f"\nDuplicados: {df.duplicated().sum()}")


def describe_stats(df):
    exclude_cols = ["Student_ID"]
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    print("\n" + "=" * 70)
    print("ESTADÍSTICAS DESCRIPTIVAS")
    print("=" * 70)
    stats = df[num_cols].describe(percentiles=[0.25, 0.5, 0.75]).T
    stats["range"] = stats["max"] - stats["min"]
    print(stats[["min", "max", "mean", "std", "50%", "range"]].to_string())


def target_distribution(df):
    print("\n" + "=" * 70)
    print("DISTRIBUCIÓN DE Dropout_Risk")
    print("=" * 70)
    counts = df["Dropout_Risk"].value_counts()
    pcts = df["Dropout_Risk"].value_counts(normalize=True) * 100
    for val in [0, 1]:
        label = "No desertor" if val == 0 else "Desertor"
        print(f"  {label} ({val}): {counts.get(val, 0):5d}  ({pcts.get(val, 0):.2f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#2ecc71", "#e74c3c"]
    counts.plot(kind="bar", ax=axes[0], color=colors, edgecolor="black")
    axes[0].set_title("Conteo de Dropout_Risk")
    axes[0].set_xticklabels(["No Desertor (0)", "Desertor (1)"], rotation=0)
    axes[0].set_ylabel("Cantidad")
    counts.plot(kind="pie", ax=axes[1], autopct="%1.1f%%", colors=colors,
                labels=["No Desertor", "Desertor"], startangle=90)
    axes[1].set_title("Proporción de Dropout_Risk")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "eda_target_distribution.png"), dpi=150)
    plt.close()


def correlation_analysis(df):
    exclude_cols = ["Student_ID"]
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    corr = df[num_cols].corr(method="pearson")

    print("\n" + "=" * 70)
    print("CORRELACIÓN CON Dropout_Risk")
    print("=" * 70)
    target_corr = corr["Dropout_Risk"].drop("Dropout_Risk").sort_values(key=abs, ascending=False)
    for feat, val in target_corr.items():
        print(f"  {feat:30s}  {val:+.4f}")

    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, linewidths=0.5)
    plt.title("Matriz de Correlación", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "eda_correlation_matrix.png"), dpi=150)
    plt.close()


def outlier_analysis(df):
    exclude_cols = ["Student_ID", "Dropout_Risk"]
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    print("\n" + "=" * 70)
    print("ANÁLISIS DE OUTLIERS (IQR)")
    print("=" * 70)
    total_outliers = 0
    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)].shape[0]
        pct = outliers / df.shape[0] * 100
        total_outliers += outliers
        if outliers > 0:
            print(f"  {col:30s}  outliers={outliers:>4d} ({pct:.2f}%)  límites=[{lower:.2f}, {upper:.2f}]")
    if total_outliers == 0:
        print("  No se detectaron outliers en ninguna feature numérica.")
    else:
        print(f"\n  Total outliers: {total_outliers}")


def feature_distributions(df):
    exclude_cols = ["Student_ID", "Dropout_Risk"]
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    n_cols = 4
    n_rows = int(np.ceil(len(num_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        ax = axes[i]
        sns.histplot(df[col], kde=True, bins=30, ax=ax, color="steelblue")
        ax.set_title(f"Distribución de {col}")
        ax.set_xlabel("")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "eda_feature_distributions.png"), dpi=150)
    plt.close()


def boxplots_by_target(df):
    exclude_cols = ["Student_ID", "Dropout_Risk"]
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    n_cols = 3
    n = int(np.ceil(len(num_cols) / n_cols))
    fig, axes = plt.subplots(n, n_cols, figsize=(16, 4 * n))
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        ax = axes[i]
        sns.boxplot(x="Dropout_Risk", y=col, data=df, ax=ax,
                    palette=["#2ecc71", "#e74c3c"])
        ax.set_title(f"{col} vs Dropout_Risk")
        ax.set_xticklabels(["No Desertor", "Desertor"])

    for idx in range(i + 1, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "eda_boxplots_by_target.png"), dpi=150)
    plt.close()


def main():
    df = load_data(DATA_PATH)
    basic_info(df)
    describe_stats(df)
    target_distribution(df)
    correlation_analysis(df)
    outlier_analysis(df)
    feature_distributions(df)
    boxplots_by_target(df)
    print(f"\n{'='*70}")
    print("EDA COMPLETADO. Gráficos guardados en: results/")
    print("=" * 70)
    return df


if __name__ == "__main__":
    df = main()