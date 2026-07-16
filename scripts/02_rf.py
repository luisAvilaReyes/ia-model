import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import RandomizedSearchCV

sys.path.insert(0, os.path.join("D:", os.sep, "modelo-IA", "scripts"))
from utils import evaluate_model, plot_confusion_matrix, save_results
from preprocessing import load_and_split

RESULTS_DIR = os.path.join("D:", os.sep, "modelo-IA", "results")
MODEL_DIR = os.path.join("D:", os.sep, "modelo-IA", "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def build_pipeline():
    return ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
        ("rf", RandomForestClassifier(random_state=42, n_jobs=-1)),
    ])


def get_param_grid():
    return {
        "rf__n_estimators": [100, 200, 300, 500],
        "rf__max_depth": [5, 10, 15, None],
        "rf__min_samples_split": [2, 5, 10],
        "rf__min_samples_leaf": [1, 2, 4],
        "rf__class_weight": ["balanced", "balanced_subsample"],
    }


def plot_feature_importance(model, feature_names, save_path):
    rf_model = model.named_steps["rf"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(indices)), importances[indices], align="center", color="steelblue")
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel("Importancia")
    plt.title("Importancia de Features - Random Forest")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\nFeature importance guardado en: {save_path}")
    for i in indices:
        print(f"  {feature_names[i]:30s} {importances[i]:.4f}")
    return importances, indices


def main():
    print("=" * 70)
    print("RANDOM FOREST - PIPELINE COMPLETO CON CV Y TUNING")
    print("=" * 70)

    X_train, X_test, y_train, y_test, feature_names = load_and_split()

    pipeline = build_pipeline()
    param_dist = get_param_grid()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=20,
        cv=cv,
        scoring="f1",
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )

    print("\nIniciando RandomizedSearchCV con Stratified 5-Fold CV...")
    search.fit(X_train, y_train)

    print(f"\nMejores hiperparámetros encontrados:")
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")
    print(f"Mejor F1 (CV): {search.best_score_:.4f}")

    with open(os.path.join(RESULTS_DIR, "rf_best_params.json"), "w") as f:
        json.dump(search.best_params_, f, indent=2, default=str)
    print(f"Mejores params guardados en: rf_best_params.json")

    best_model = search.best_estimator_
    joblib.dump(best_model, os.path.join(MODEL_DIR, "random_forest.pkl"))
    print(f"\nModelo final guardado en: random_forest.pkl")

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics, cm = evaluate_model(y_test, y_pred, y_prob, model_name="Random Forest")

    print(f"\nMétricas en TEST:")
    for k, v in metrics.items():
        if k not in ("model", "confusion_matrix"):
            print(f"  {k:15s}: {v}")

    plot_confusion_matrix(
        cm, "Random Forest",
        save_path=os.path.join(RESULTS_DIR, "rf_confusion_matrix.png"),
    )

    plot_feature_importance(
        best_model, feature_names,
        save_path=os.path.join(RESULTS_DIR, "rf_feature_importance.png"),
    )

    save_results(metrics, os.path.join(RESULTS_DIR, "rf_results.csv"))

    print("\n" + "=" * 70)
    print("RANDOM FOREST COMPLETADO")
    print("=" * 70)
    return best_model, metrics


if __name__ == "__main__":
    model, metrics = main()
