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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from xgboost import XGBClassifier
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


def load_best_params():
    with open(os.path.join(RESULTS_DIR, "xgboost_best_params.json"), "r") as f:
        xgb_params_raw = json.load(f)
    with open(os.path.join(RESULTS_DIR, "mlp_best_params.json"), "r") as f:
        mlp_params_raw = json.load(f)

    xgb_params = {k.replace("xgb__", ""): v for k, v in xgb_params_raw.items()}
    mlp_params = {k.replace("mlp__", ""): v for k, v in mlp_params_raw.items()}

    if "hidden_layer_sizes" in mlp_params:
        mlp_params["hidden_layer_sizes"] = tuple(mlp_params["hidden_layer_sizes"])

    return xgb_params, mlp_params


def build_pipeline():
    xgb_params, mlp_params = load_best_params()

    xgb_model = XGBClassifier(
        **xgb_params,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss",
        importance_type="gain",
    )
    mlp_model = MLPClassifier(**mlp_params, random_state=42)

    stacking = StackingClassifier(
        estimators=[("xgb", xgb_model), ("mlp", mlp_model)],
        final_estimator=LogisticRegression(random_state=42),
        passthrough=False,
        cv=5,
        n_jobs=-1,
    )

    return ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
        ("stacking", stacking),
    ])


def get_param_grid():
    return {
        "stacking__final_estimator__C": [0.1, 1, 10],
        "stacking__passthrough": [True, False],
    }


def plot_shap_analysis(model, X_test, feature_names, save_dir):
    scaler = model.named_steps["scaler"]
    stacking = model.named_steps["stacking"]

    X_test_scaled = scaler.transform(X_test)
    X_test_df = pd.DataFrame(X_test_scaled, columns=feature_names)

    X_sample = X_test_df.sample(n=min(100, len(X_test_df)), random_state=42)
    X_background = X_test_df.sample(n=min(100, len(X_test_df)), random_state=42)

    explainer = shap.KernelExplainer(stacking.predict_proba, X_background)
    shap_values = explainer.shap_values(X_sample, nsamples=100)

    shap_values_class1 = shap_values[:, :, 1]

    shap.summary_plot(shap_values_class1, X_sample, feature_names=feature_names, show=False)
    plt.savefig(os.path.join(save_dir, "stacking_shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSHAP summary plot guardado en: stacking_shap_summary.png")

    shap.summary_plot(shap_values_class1, X_sample, feature_names=feature_names, plot_type="bar", show=False)
    plt.savefig(os.path.join(save_dir, "stacking_shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP bar plot guardado en: stacking_shap_bar.png")

    mean_shap = np.abs(shap_values_class1).mean(axis=0)
    indices = np.argsort(mean_shap)[::-1]
    print("\nSHAP feature importance (mean |SHAP|):")
    for i in indices:
        print(f"  {feature_names[i]:30s} {mean_shap[i]:.4f}")

    return shap_values


def main():
    print("=" * 70)
    print("STACKING (XGBoost + MLP) - PIPELINE COMPLETO CON CV Y TUNING")
    print("=" * 70)

    X_train, X_test, y_train, y_test, feature_names = load_and_split()

    pipeline = build_pipeline()
    param_dist = get_param_grid()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=6,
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

    with open(os.path.join(RESULTS_DIR, "stacking_best_params.json"), "w") as f:
        json.dump(search.best_params_, f, indent=2, default=str)
    print(f"Mejores params guardados en: stacking_best_params.json")

    best_model = search.best_estimator_
    joblib.dump(best_model, os.path.join(MODEL_DIR, "stacking.pkl"))
    print(f"\nModelo final guardado en: stacking.pkl")

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics, cm = evaluate_model(y_test, y_pred, y_prob, model_name="Stacking")

    print(f"\nMétricas en TEST:")
    for k, v in metrics.items():
        if k not in ("model", "confusion_matrix"):
            print(f"  {k:15s}: {v}")

    plot_confusion_matrix(
        cm, "Stacking (XGB+MLP)",
        save_path=os.path.join(RESULTS_DIR, "stacking_confusion_matrix.png"),
    )

    plot_shap_analysis(
        best_model, X_test, feature_names,
        save_dir=RESULTS_DIR,
    )

    save_results(metrics, os.path.join(RESULTS_DIR, "stacking_results.csv"))

    print("\n" + "=" * 70)
    print("STACKING COMPLETADO")
    print("=" * 70)
    return best_model, metrics


if __name__ == "__main__":
    model, metrics = main()