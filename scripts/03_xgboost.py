import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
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
        ("xgb", XGBClassifier(
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
            importance_type="gain",
        )),
    ])


def get_param_grid():
    return {
        "xgb__n_estimators": [100, 200, 300],
        "xgb__max_depth": [3, 5, 7, 10],
        "xgb__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "xgb__subsample": [0.7, 0.8, 1.0],
        "xgb__colsample_bytree": [0.7, 0.8, 1.0],
        "xgb__scale_pos_weight": [1, 10, 20],
        "xgb__reg_alpha": [0, 0.1, 1],
        "xgb__reg_lambda": [0, 0.1, 1],
    }


def plot_feature_importance(model, feature_names, save_path):
    xgb_model = model.named_steps["xgb"]
    importances = xgb_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(indices)), importances[indices], align="center", color="steelblue")
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel("Importancia (gain)")
    plt.title("Importancia de Features - XGBoost")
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
    print("XGBOOST - PIPELINE COMPLETO CON CV Y TUNING")
    print("=" * 70)

    X_train, X_test, y_train, y_test, feature_names = load_and_split()

    pipeline = build_pipeline()
    param_dist = get_param_grid()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=30,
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

    with open(os.path.join(RESULTS_DIR, "xgboost_best_params.json"), "w") as f:
        json.dump(search.best_params_, f, indent=2, default=str)
    print(f"Mejores params guardados en: xgboost_best_params.json")

    best_model = search.best_estimator_
    joblib.dump(best_model, os.path.join(MODEL_DIR, "xgboost.pkl"))
    print(f"\nModelo final guardado en: xgboost.pkl")

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics, cm = evaluate_model(y_test, y_pred, y_prob, model_name="XGBoost")

    print(f"\nMétricas en TEST:")
    for k, v in metrics.items():
        if k not in ("model", "confusion_matrix"):
            print(f"  {k:15s}: {v}")

    plot_confusion_matrix(
        cm, "XGBoost",
        save_path=os.path.join(RESULTS_DIR, "xgboost_confusion_matrix.png"),
    )

    plot_feature_importance(
        best_model, feature_names,
        save_path=os.path.join(RESULTS_DIR, "xgboost_feature_importance.png"),
    )

    save_results(metrics, os.path.join(RESULTS_DIR, "xgboost_results.csv"))

    print("\n" + "=" * 70)
    print("XGBOOST COMPLETADO")
    print("=" * 70)
    return best_model, metrics


if __name__ == "__main__":
    model, metrics = main()
