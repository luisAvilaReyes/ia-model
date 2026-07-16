import pandas as pd
import os
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join("D:", os.sep, "modelo-IA", "Educational_Management_Dataset.csv")


def load_and_split(path=DATA_PATH, test_size=0.2, random_state=42):
    df = pd.read_csv(path)
    print(f"Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")

    X = df.drop(columns=["Student_ID", "Dropout_Risk"])
    y = df["Dropout_Risk"]
    feature_names = list(X.columns)

    print(f"Features ({len(feature_names)}): {feature_names}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"\nSplit: Train={X_train.shape[0]}, Test={X_test.shape[0]}")
    print(f"Train target: {y_train.value_counts().to_dict()}")
    print(f"Test target:  {y_test.value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, features = load_and_split()
