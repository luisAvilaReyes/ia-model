# Plan de Implementación de Modelos

## Estructura del Proyecto

```
D:\modelo-IA\
├── Educational_Management_Dataset.csv    # Dataset original
├── scripts\
│   ├── 01_eda.py                        # Análisis Exploratorio de Datos ✅
│   ├── preprocessing.py                  # Carga y división de datos ✅
│   ├── utils.py                          # Funciones de evaluación y utilerías ✅
│   ├── 02_rf.py                          # Random Forest (RF)              ✅
│   ├── 03_xgboost.py                     # XGBoost                        ✅
│   ├── 04_mlp.py                         # MLP (Perceptrón Multicapa)     ✅
│   ├── 05_stacking.py                    # Stacking (XGBoost + MLP)       ✅
│   ├── 06_adaboost_svm.py                # AdaBoost + SVM                 ✅
│   └── 07_comparison.py                  # Comparación final              ✅
├── models\                               # Modelos entrenados (.pkl)
├── results\                              # Resultados, gráficos, CSVs
└── docs\                                 # Documentación
    ├── objetivo.md
    ├── dataset.md
    ├── metodologia.md
    └── plan_implementacion.md
```

---

## Orden de Ejecución

| # | Script | Modelo | Tiempo estimado |
|:-:|--------|--------|:---------------:|
| 1 | `01_eda.py` | EDA | ✅ Completado |
| 2 | `02_rf.py` | Random Forest | ✅ Completado |
| 3 | `03_xgboost.py` | XGBoost | ✅ Completado |
| 4 | `04_mlp.py` | MLP | ~4 min | ✅ Completado |
| 5 | `05_stacking.py` | Stacking (XGB+MLP) | ~2 min | ✅ Completado |
| 6 | `06_adaboost_svm.py` | AdaBoost + SVM | ~5 min | ✅ Completado |
| 7 | `07_comparison.py` | Comparación final | <1 seg | ✅ Completado |

**Tiempo total real**: ~20 minutos

---

## Grids de Hiperparámetros por Modelo

### 1. Random Forest (n_iter=20)

| Parámetro | Valores |
|-----------|---------|
| `n_estimators` | 100, 200, 300, 500 |
| `max_depth` | 5, 10, 15, None |
| `min_samples_split` | 2, 5, 10 |
| `min_samples_leaf` | 1, 2, 4 |
| `class_weight` | balanced, balanced_subsample |

✅ **Completado**. Mejores params: `{n_estimators:200, max_depth:5, min_samples_split:5, min_samples_leaf:1, class_weight:balanced}`
Mejor F1 en CV: 0.9772 | F1 en test: 0.9697

### 2. XGBoost (n_iter=30)

| Parámetro | Valores |
|-----------|---------|
| `n_estimators` | 100, 200, 300 |
| `max_depth` | 3, 5, 7, 10 |
| `learning_rate` | 0.01, 0.05, 0.1, 0.2 |
| `subsample` | 0.7, 0.8, 1.0 |
| `colsample_bytree` | 0.7, 0.8, 1.0 |
| `scale_pos_weight` | 1, 10, 20 |
| `reg_alpha` | 0, 0.1, 1 |
| `reg_lambda` | 0, 0.1, 1 |

✅ **Completado**. Mejores params: `{n_estimators:300, max_depth:5, learning_rate:0.2, subsample:0.8, colsample_bytree:0.8, scale_pos_weight:20, reg_alpha:1, reg_lambda:0}`
Mejor F1 en CV: 0.9926 | F1 en test: 0.9697

### 3. MLP (n_iter=20)

| Parámetro | Valores |
|-----------|---------|
| `hidden_layer_sizes` | (64,), (128,), (64,32), (128,64), (256,) |
| `activation` | relu, tanh |
| `alpha` | 0.0001, 0.001, 0.01 |
| `learning_rate_init` | 0.001, 0.01 |
| `max_iter` | 300, 500 |

✅ **Completado**. Mejores params: `{max_iter:300, learning_rate_init:0.01, hidden_layer_sizes:(128,), alpha:0.001, activation:relu}`
Mejor F1 en CV: 0.8559 | F1 en test: 0.6286
> **Nota**: MLP no tiene `feature_importances_` nativa. Se usó **SHAP** (`KernelExplainer`) para analizar la importancia de features.

### 4. Stacking XGBoost + MLP

| Aspecto | Detalle |
|---------|---------|
| Base estimators | XGBoost + MLP con mejores params encontrados |
| Meta-estimador | LogisticRegression (C optimizado con RandomizedSearchCV: [0.1, 1, 10]) |
| `passthrough` | True, False |

✅ **Completado**. Mejores params: `{stacking__passthrough: False, stacking__final_estimator__C: 0.1}`
Mejor F1 en CV: 0.9926 | F1 en test: 0.9697
> **Nota**: Stacking no tiene `feature_importances_` nativa. Se usó **SHAP** (`KernelExplainer`) para analizar la importancia de features.

### 5. AdaBoost + SVM — RBF (n_iter=10)

| Parámetro | Valores |
|-----------|---------|
| `estimator__C` | 0.1, 1, 10 |
| `estimator__gamma` | scale, auto |
| `n_estimators` | 50, 100, 200 |
| `learning_rate` | 0.5, 1.0, 1.5 |
| **Nota** | Se evalúa con kernel RBF. AdaBoost+SVM no logra buen rendimiento en este problema (F1=0.4051) porque SVM es un clasificador demasiado fuerte para AdaBoost. Se intentó kernel linear con C débil (F1=0.1504) pero fue peor. |

✅ **Completado**. Mejores params: `{n_estimators:200, learning_rate:1.5, estimator__gamma:scale, estimator__C:10}`
Mejor F1 en CV: 0.4537 | F1 en test: 0.4051

---

## Archivos Generados por Cada Modelo

Cada modelo genera los siguientes archivos en `results/` y `models/`:

```
results/
├── rf_results.csv              # Métricas en test
├── rf_best_params.json          # Mejores hiperparámetros
├── rf_confusion_matrix.png      # Matriz de confusión
├── rf_feature_importance.png    # Importancia de features
├── xgboost_results.csv
├── xgboost_best_params.json
├── xgboost_confusion_matrix.png
├── xgboost_feature_importance.png
├── mlp_results.csv
├── mlp_best_params.json
├── mlp_confusion_matrix.png
├── mlp_shap_summary.png           # SHAP summary plot (beeswarm)
├── mlp_shap_bar.png               # SHAP bar plot (importancia global)
├── stacking_results.csv
├── stacking_best_params.json
├── stacking_confusion_matrix.png
├── stacking_shap_summary.png           # SHAP summary plot (beeswarm)
├── stacking_shap_bar.png               # SHAP bar plot (importancia global)
├── adaboost_svm_results.csv
├── adaboost_svm_best_params.json
├── adaboost_svm_confusion_matrix.png
├── comparison_table.csv         # Tabla comparativa final
└── comparison_barplot.png       # Gráfico comparativo

models/
├── random_forest.pkl            # Pipeline completo (Scaler+SMOTE+RF)
├── xgboost.pkl
├── mlp.pkl
├── stacking.pkl
└── adaboost_svm.pkl
```

## Comparación Final (07_comparison.py)

- Lee todos los `*_results.csv`
- Genera tabla comparativa con todos los modelos
- Identifica el mejor modelo por F1-Score
- Genera gráfico de barras agrupadas
- Ranking final
