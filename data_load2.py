import pandas as pd

# Load dataset
df = pd.read_csv("diabetes.csv")

# Print first 5 rows to check
print(df.head())
import pandas as pd
from sklearn.preprocessing import StandardScaler

# -------------------------------
# Step 1: Pima Dataset Load
# -------------------------------
df = pd.read_csv("diabetes.csv")
print(df.head())  # check first rows

# -------------------------------
# Step 1b: Pima Dataset Cleaning / Preprocessing
# -------------------------------
# Check missing values
print(df.isnull().sum())

# Features & Labels
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Check missing values
print(df.isnull().sum())

# Check data types
print(df.info())

# Check first & last rows
print(df.head())
print(df.tail())
# -------------------------------
# Pima Dataset Train/Test, Model Training & Evaluation
# -------------------------------

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ---- Step 1: Train/Test Split ----
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# ---- Step 2: Model Training ----
model = RandomForestClassifier()
model.fit(X_train, y_train)
print("Model training complete.")

# ---- Step 3: Evaluation ----
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("Confusion Matrix:\n", cm)

# ---- Step 4: Prediction Function (for Web) ----
def predict_diabetes(input_data):
    """
    input_data: list of 8 numeric features (same order as Pima dataset)
    """
    input_scaled = scaler.transform([input_data])
    prediction = model.predict(input_scaled)
    return prediction[0]

# Example test prediction (optional)
# sample_input = [5,116,74,0,0,25.6,0.201,30]  # replace with actual values
# print("Sample Prediction:", predict_diabetes(sample_input))
print(df.isnull().sum())
print(df.info())
print(df.head())
print(df.tail())
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Model training complete.")
print("Model Accuracy:", accuracy)
print("Confusion Matrix:\n", cm)
