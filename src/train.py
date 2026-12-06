
import os
import pandas as pd
import joblib
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

# Nine selected features
features = [
    "G1",
    "G2",
    "studytime",
    "failures",
    "absences",
    "health",
    "internet",
    "schoolsup",
    "famsup"
]

X = df[features]
y = df["G3"]

numerical = [
    "G1",
    "G2",
    "studytime",
    "failures",
    "absences",
    "health"
]

categorical = [
    "internet",
    "schoolsup",
    "famsup"
]

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numerical),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

# Compare models using the same test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42
    )
}

results = []

# Baseline
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

print("Baseline MAE:",
      round(mean_absolute_error(y_test, baseline_pred), 3))
print("Baseline R2:",
      round(r2_score(y_test, baseline_pred), 3))

best_name = None
best_model = None
best_mae = float("inf")

for name, regressor in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    results.append((name, mae, r2))

    print(f"\n{name}")
    print("MAE:", round(mae, 3))
    print("R2:", round(r2, 3))

    if mae < best_mae:
        best_mae = mae
        best_name = name
        best_model = pipeline

# Save the best model
os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/student_model.pkl")

# Log experiment
with mlflow.start_run():
    mlflow.log_param("features", ",".join(features))
    mlflow.log_param("best_model", best_name)
    mlflow.log_metric("best_mae", best_mae)

    best_r2 = next(r for n, m, r in results if n == best_name)
    mlflow.log_metric("best_r2", best_r2)

print("\nBest model:", best_name)
print("Best MAE:", round(best_mae, 3))
print("Best R2:", round(best_r2, 3))
print("Model saved successfully!")
