# Objetivo del Proyecto

## Objetivo General

Desarrollar y comparar **5 modelos de Machine Learning** para la predicción de la **deserción estudiantil** (`Dropout_Risk`) utilizando un conjunto de datos de gestión educativa, con el fin de determinar cuál modelo ofrece el mejor rendimiento en términos de precisión, recall, F1-score y ROC-AUC.

## Objetivos Específicos

1. Realizar un **Análisis Exploratorio de Datos (EDA)** para comprender la distribución, correlaciones y calidad de los datos.
2. Aplicar técnicas de **preprocesamiento**: estandarización (StandardScaler) y balanceo de clases (SMOTE).
3. Implementar y optimizar **5 modelos** de clasificación:
   - Random Forest (RF)
   - XGBoost
   - Perceptrón Multicapa (MLP)
   - Stacking: XGBoost + MLP
   - AdaBoost + SVM
4. Realizar **optimización de hiperparámetros** mediante RandomizedSearchCV con validación cruzada estratificada de 5 folds.
5. Evaluar y **comparar objetivamente** los 5 modelos bajo las mismas condiciones (mismo split, mismo pipeline, mismas métricas).
6. Identificar el **mejor modelo** para la predicción de deserción estudiantil.

## Pregunta de Investigación

¿Qué modelo de Machine Learning (RF, XGBoost, MLP, XGBoost+MLP, AdaBoost+SVM) presenta el mejor rendimiento en la predicción de deserción estudiantil, dado un dataset desbalanceado con solo 4.25% de casos positivos?

## Criterio de Éxito

El mejor modelo se seleccionará priorizando **F1-Score** como métrica principal (balance entre precisión y recall), seguido de **Recall** (capacidad de detectar desertores reales) y **ROC-AUC**.
