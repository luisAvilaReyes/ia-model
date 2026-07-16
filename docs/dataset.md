# Descripción del Dataset

## Información General

| Ítem | Valor |
|------|-------|
| **Nombre** | Educational Management Dataset |
| **Archivo** | `Educational_Management_Dataset.csv` |
| **Registros** | 2000 estudiantes |
| **Variables** | 12 columnas (11 predictivas + 1 objetivo) |
| **Período** | No especificado (corte transversal / snapshot) |
| **Problema** | Clasificación binaria (deserción estudiantil) |

## Variables

| Variable | Tipo | Escala | Descripción |
|----------|------|--------|-------------|
| `Student_ID` | Categórica (nominal) | — | Identificador único del estudiante (se elimina) |
| `Age` | Numérica (discreta) | 17–25 | Edad del estudiante |
| `GPA` | Numérica (continua) | 0–10 | Promedio de notas (Grade Point Average) |
| `Attendance_Rate` | Numérica (continua) | 0–100 | Tasa de asistencia (%) |
| `Assignment_Avg` | Numérica (continua) | 0–100 | Promedio de calificaciones en tareas |
| `Exam_Score` | Numérica (continua) | 0–100 | Calificación en exámenes |
| `LMS_Login_Frequency` | Numérica (discreta) | 1–24 | Frecuencia de inicio de sesión en LMS |
| `Video_Engagement_Time` | Numérica (continua) | 0–15 | Tiempo de visualización de videos (horas) |
| `Forum_Interactions` | Numérica (discreta) | 0–19 | Número de interacciones en foros |
| `Engagement_Score` | Numérica (continua) | 0–1 | Puntaje de compromiso del estudiante |
| `Stress_Level_Index` | Numérica (continua) | 0–1 | Índice de nivel de estrés |
| `Dropout_Risk` | Numérica (binaria) | 0 / 1 | **Variable objetivo**: 0 = No desertor, 1 = Desertor |

## Distribución de la Variable Objetivo

| Clase | Cantidad | Porcentaje |
|-------|:--------:|:----------:|
| No desertor (0) | 1915 | 95.75% |
| Desertor (1) | 85 | 4.25% |

**Problema: Fuerte desbalanceo** — la clase minoritaria representa solo el 4.25%.

## Calidad de Datos

| Aspecto | Resultado |
|---------|-----------|
| Valores nulos | 0 en todas las columnas |
| Duplicados | 0 |
| Outliers (IQR) | 0 en variables continuas |

## Correlaciones con Dropout_Risk (Pearson)

| Variable | Correlación |
|----------|:-----------:|
| GPA | −0.2622 |
| Engagement_Score | −0.2399 |
| Attendance_Rate | −0.2124 |
| Forum_Interactions | +0.0449 |
| Age | +0.0318 |
| Video_Engagement_Time | −0.0315 |
| Assignment_Avg | −0.0229 |
| Stress_Level_Index | +0.0177 |
| Exam_Score | −0.0041 |
| LMS_Login_Frequency | −0.0014 |
