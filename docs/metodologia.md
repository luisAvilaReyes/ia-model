# Metodología para el Desarrollo de Modelos

Esta metodología se aplica de manera idéntica a cada uno de los 5 modelos para garantizar una comparación objetiva.

---

## Pipeline General

```
Dataset (2000 registros)
    │
    ├── 1. División Hold-Out (80/20) estratificada
    │      Train: 1600 | Test: 400
    │
    ├── 2. RandomizedSearchCV con Stratified 5-Fold CV
    │      ┌──────────────────────────────────────────┐
    │      │  Fold_i:                                 │
    │      │   ├── StandardScaler (fit en train_i)    │
    │      │   ├── SMOTE (solo en train_i)            │
    │      │   └── Modelo (entrenar + evaluar val_i)  │
    │      └──────────────────────────────────────────┘
    │      Scoring: F1 promedio de 5 folds
    │
    ├── 3. Entrenamiento final
    │      Pipeline: Scaler → SMOTE → Modelo (mejores params)
    │      Fit en TODO el train
    │
    └── 4. Evaluación en Test
           Accuracy, Precision, Recall, F1, ROC-AUC, CM
```

## Pasos Detallados

### Paso 1: División de Datos
- **Técnica**: Hold-Out estratificado
- **Proporción**: 80% entrenamiento, 20% prueba
- **Estratificación**: Basada en `Dropout_Risk` para mantener proporción de clases
- **Resultado**: Train (1532 no desertores, 68 desertores) | Test (383 no desertores, 17 desertores)

### Paso 2: Preprocesamiento (dentro de cada fold del CV)
Se utiliza un **pipeline de imblearn** que combina:

1. **StandardScaler**: Estandarización (z-score: `(x − μ) / σ`) aplicada dentro de cada fold para evitar fuga de datos.
2. **SMOTE**: Generación de muestras sintéticas de la clase minoritaria solo sobre el fold de entrenamiento (no sobre validación), balanceando las clases al 50%.
3. **Modelo**: Clasificador correspondiente.

> **Nota**: El uso de `ImbPipeline` (imblearn) en lugar de `Pipeline` (sklearn) es fundamental para que SMOTE se aplique correctamente dentro de cada fold del CV sin contaminar el conjunto de validación.

### Paso 3: Optimización de Hiperparámetros
- **Método**: `RandomizedSearchCV`
- **Validación**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Métrica**: F1-Score (promedio de 5 folds)
- **Número de iteraciones**: 10–30 según el modelo (los más lentos como SVC usan menos)
- **Grid**: Definido específicamente para cada modelo (ver plan de implementación)

### Paso 4: Entrenamiento Final
- Se entrena el **pipeline completo** (Scaler + SMOTE + Modelo) con los mejores hiperparámetros sobre la **totalidad del conjunto de entrenamiento** (1600 registros).
- Se guarda el modelo final como `.pkl` en `models/`.

### Paso 5: Evaluación en Test
- El pipeline final predice sobre los 400 registros de prueba (datos **nunca vistos** durante el entrenamiento ni CV).
- El scaler transforma los datos de test usando los parámetros aprendidos del train (sin re-ajustar).
- **No se aplica SMOTE** en test.
- Métricas calculadas: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Matriz de Confusión.

### Paso 6: Importancia de Features
- Modelos con importancia nativa (RF, XGBoost): se extrae `feature_importances_` del estimador entrenado.
- Modelos sin importancia nativa (MLP): se utiliza **SHAP** (`KernelExplainer`) para calcular contribuciones de cada feature usando el clasificador extraído del pipeline (`named_steps["mlp"]`).

## Métricas de Evaluación

| Métrica | Fórmula | Prioridad |
|---------|---------|:---------:|
| **F1-Score** | `2 × (Precision × Recall) / (Precision + Recall)` | 🥇 Principal |
| **Recall** | `TP / (TP + FN)` | 🥈 Secundaria |
| **Precision** | `TP / (TP + FP)` | 🥉 |
| **Accuracy** | `(TP + TN) / (TP + TN + FP + FN)` | Informativa |
| **ROC-AUC** | Área bajo la curva ROC | Informativa |

## Consideraciones Técnicas

- **Seed de reproducibilidad**: `random_state=42` en todos los componentes.
- **Pipeline imblearn**: Asegura que SMOTE y Scaler se apliquen dentro de cada fold del CV, evitando fuga de datos (data leakage).
- **Paralelización**: `n_jobs=-1` para aprovechar todos los núcleos de CPU.
- **Guardado de resultados**: Métricas en CSV, mejores params en JSON, modelo en PKL, gráficos en PNG.
