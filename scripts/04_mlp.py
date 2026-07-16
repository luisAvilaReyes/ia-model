import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import shap

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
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
        ("mlp", MLPClassifier(random_state=42)),
    ])


def get_param_grid():
    return {
        "mlp__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64), (256,)],
        "mlp__activation": ["relu", "tanh"],
        "mlp__alpha": [0.0001, 0.001, 0.01],
        "mlp__learning_rate_init": [0.001, 0.01],
        "mlp__max_iter": [300, 500],
    }


def plot_shap_analysis(model, X_test, feature_names, save_dir):
    scaler = model.named_steps["scaler"]
    mlp = model.named_steps["mlp"]

    X_test_scaled = scaler.transform(X_test)
    X_test_df = pd.DataFrame(X_test_scaled, columns=feature_names)

    X_sample = X_test_df.sample(n=min(100, len(X_test_df)), random_state=42)
    X_background = X_test_df.sample(n=min(100, len(X_test_df)), random_state=42)

    explainer = shap.KernelExplainer(mlp.predict_proba, X_background)
    shap_values = explainer.shap_values(X_sample, nsamples=100)

    shap_values_class1 = shap_values[:, :, 1]

    shap.summary_plot(shap_values_class1, X_sample, feature_names=feature_names, show=False)
    plt.savefig(os.path.join(save_dir, "mlp_shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSHAP summary plot guardado en: mlp_shap_summary.png")

    shap.summary_plot(shap_values_class1, X_sample, feature_names=feature_names, plot_type="bar", show=False)
    plt.savefig(os.path.join(save_dir, "mlp_shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP bar plot guardado en: mlp_shap_bar.png")

    mean_shap = np.abs(shap_values_class1).mean(axis=0)
    indices = np.argsort(mean_shap)[::-1]
    print("\nSHAP feature importance (mean |SHAP|):")
    for i in indices:
        print(f"  {feature_names[i]:30s} {mean_shap[i]:.4f}")

    return shap_values


def main():
    print("=" * 70)
    print("MLP (PERCEPTRÓN MULTICAPA) - PIPELINE COMPLETO CON CV Y TUNING")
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

    with open(os.path.join(RESULTS_DIR, "mlp_best_params.json"), "w") as f:
        json.dump(search.best_params_, f, indent=2, default=str)
    print(f"Mejores params guardados en: mlp_best_params.json")

    best_model = search.best_estimator_
    joblib.dump(best_model, os.path.join(MODEL_DIR, "mlp.pkl"))
    print(f"\nModelo final guardado en: mlp.pkl")

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics, cm = evaluate_model(y_test, y_pred, y_prob, model_name="MLP")

    print(f"\nMétricas en TEST:")
    for k, v in metrics.items():
        if k not in ("model", "confusion_matrix"):
            print(f"  {k:15s}: {v}")

    plot_confusion_matrix(
        cm, "MLP",
        save_path=os.path.join(RESULTS_DIR, "mlp_confusion_matrix.png"),
    )

    plot_shap_analysis(
        best_model, X_test, feature_names,
        save_dir=RESULTS_DIR,
    )

    save_results(metrics, os.path.join(RESULTS_DIR, "mlp_results.csv"))

    print("\n" + "=" * 70)
    print("MLP COMPLETADO")
    print("=" * 70)
    return best_model, metrics


if __name__ == "__main__":
    model, metrics = main()
