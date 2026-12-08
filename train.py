
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\n===================================")
print("       TRAFFIC VISION AI")
print("       MODEL TRAINING STARTED")
print("===================================\n")

# 1. Load dataset
data = pd.read_csv("dataset.csv")

print("Dataset loaded successfully!")
print("Original dataset shape:", data.shape)

# 2. Check required columns
required_columns = [
    "date_time",
    "traffic_volume",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "holiday",
    "weather_main"
]

missing_columns = [
    col for col in required_columns if col not in data.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

# 3. Clean data
data["date_time"] = pd.to_datetime(
    data["date_time"], errors="coerce"
)

data["traffic_volume"] = pd.to_numeric(
    data["traffic_volume"], errors="coerce"
)

data = data.dropna(
    subset=["date_time", "traffic_volume"]
).copy()

# 4. Create traffic categories
def classify_traffic(volume):
    if volume < 3000:
        return "Low"
    elif volume < 6000:
        return "Medium"
    else:
        return "High"

data["traffic_level"] = data["traffic_volume"].apply(
    classify_traffic
)

# 5. Extract time features
data["hour"] = data["date_time"].dt.hour
data["day_of_week"] = data["date_time"].dt.dayofweek
data["month"] = data["date_time"].dt.month
data["is_weekend"] = (
    data["day_of_week"] >= 5
).astype(int)

# 6. Select model features
numeric_features = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all"
]

categorical_features = [
    "holiday",
    "weather_main"
]

feature_columns = numeric_features + categorical_features

X = data[feature_columns].copy()
y = data["traffic_level"]

# Convert numeric columns safely
for col in numeric_features:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# Clean categorical columns
for col in categorical_features:
    X[col] = X[col].fillna("Unknown").astype(str)

print("\nTraffic category distribution:")
print(y.value_counts())

# 7. Split chronologically
data_order = data.sort_values("date_time").index
X = X.loc[data_order]
y = y.loc[data_order]

split_index = int(len(X) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

if y_train.nunique() < 2 or y_test.nunique() < 2:
    raise ValueError(
        "Not enough traffic categories in training or testing data."
    )

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 8. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 9. Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

# 10. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===================================")
print("         MODEL RESULTS")
print("===================================")

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=["Low", "Medium", "High"]
))

# 11. Save trained model
joblib.dump(model, "traffic_model.pkl")

print("\n===================================")
print("MODEL SAVED SUCCESSFULLY!")
print("File: traffic_model.pkl")
print("===================================")
