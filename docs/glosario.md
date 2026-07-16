# Glosario de Términos

## Generales

| Término | Definición |
|---------|------------|
| **Deserción estudiantil** | Abandono del sistema educativo antes de completar los estudios. Variable objetivo del proyecto (`Dropout_Risk`). |
| **Clasificación binaria** | Problema de ML donde la variable objetivo tiene dos clases posibles (0/1). |
| **Clase mayoritaria** | Clase con más instancias en un dataset desbalanceado (No desertor: 95.75%). |
| **Clase minoritaria** | Clase con menos instancias (Desertor: 4.25%). |

## Preprocesamiento

| Término | Definición |
|---------|------------|
| **StandardScaler** | Técnica de estandarización que transforma los datos a media 0 y desviación estándar 1: `(x − μ) / σ`. |
| **SMOTE** | Synthetic Minority Over-sampling Technique. Genera muestras sintéticas de la clase minoritaria interpolando entre ejemplos existentes. |
| **Data Leakage** (fuga de datos) | Cuando información del conjunto de prueba o validación se filtra al entrenamiento, dando métricas artificialmente optimistas. |

## Validación y Optimización

| Término | Definición |
|---------|------------|
| **Hold-Out** | Técnica de división del dataset en dos subconjuntos: entrenamiento y prueba. |
| **Muestreo estratificado** | División que preserva la proporción de clases en cada partición. |
| **K-Fold Cross Validation** | Técnica que divide los datos en k folds, entrena en k−1 y valida en 1, repitiendo k veces. |
| **Stratified K-Fold** | K-Fold que mantiene la distribución de clases en cada fold. |
| **RandomizedSearchCV** | Búsqueda aleatoria de hiperparámetros con validación cruzada. Prueba n combinaciones aleatorias del grid. |
| **GridSearchCV** | Búsqueda exhaustiva de hiperparámetros (prueba todas las combinaciones). |

## Modelos

| Término | Definición |
|---------|------------|
| **Random Forest (RF)** | Ensemble de árboles de decisión que promedia predicciones para reducir sobreajuste. |
| **XGBoost** | Gradient boosting optimizado, construye árboles secuenciales corrigiendo errores del anterior. |
| **MLP (Multi-Layer Perceptron)** | Red neuronal feedforward con una o más capas ocultas. |
| **Stacking** | Ensemble que combina múltiples modelos base mediante un meta-estimador. |
| **AdaBoost** | Adaptive Boosting: combina clasificadores débiles (ej: SVM) ponderando instancias mal clasificadas. |
| **SVM (Support Vector Machine)** | Clasificador que encuentra el hiperplano óptimo de separación entre clases. |

## Métricas de Evaluación

| Término | Definición |
|---------|------------|
| **TP** (True Positives) | Desertores correctamente identificados. |
| **TN** (True Negatives) | No desertores correctamente identificados. |
| **FP** (False Positives) | No desertores clasificados erróneamente como desertores (falsa alarma). |
| **FN** (False Negatives) | Desertores que el modelo no detectó (el error más crítico). |
| **Accuracy** | `(TP + TN) / Total`. Proporción de predicciones correctas. |
| **Precision** | `TP / (TP + FP)`. De los que predijo como desertores, cuantos realmente lo eran. |
| **Recall (Sensibilidad)** | `TP / (TP + FN)`. De los desertores reales, cuantos detectó. |
| **F1-Score** | Media armónica de Precision y Recall. Métrica principal del proyecto. |
| **ROC-AUC** | Área bajo la curva ROC. Mide la capacidad de separación del modelo. |

## Interpretabilidad

| Término | Definición |
|---------|------------|
| **SHAP** (SHapley Additive exPlanations) | Método basado en teoría de juegos que asigna a cada feature un valor de contribución a la predicción. Se usa en MLP (vía `KernelExplainer`) para determinar importancia de features. |

## Etapas del Pipeline (ImbPipeline)

| Etapa | Descripción |
|-------|-------------|
| `scaler` | StandardScaler: estandariza features a media 0, std 1. |
| `smote` | SMOTE: balancea clases generando muestras sintéticas. |
| `rf` / `xgb` / `mlp` / etc. | Clasificador correspondiente. |
