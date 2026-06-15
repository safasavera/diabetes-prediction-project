# ------------------------------------------
# Diabetes Prediction Script (Semi-Structured Data)
# ------------------------------------------
# File: predict_diabetes.py
# ------------------------------------------

import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# ------------------------------------------
# 1. Load Saved Model and Vectorizer
# ------------------------------------------
model_path = r"C:\Users\PMLS\Desktop\Diabetes_Prediction_Project\model2.pkl"
vectorizer_path = r"C:\Users\PMLS\Desktop\Diabetes_Prediction_Project\vectorizer.pkl"  # Correct vectorizer

# Load model
with open(model_path, "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open(vectorizer_path, "rb") as f:
    vectorizer = pickle.load(f)

print("✅ Model and Vectorizer Loaded Successfully!")

# ------------------------------------------
# 2. Load Input CSV File
# ------------------------------------------
input_file = r"C:\Users\PMLS\Desktop\Diabetes_Prediction_Project\semi_structured_dataset.csv"

df = pd.read_csv(input_file)
print("\n📄 Input Data Loaded Successfully!")
print(df.head(3))

# Ensure text column name matches your dataset
text_column = 'text'

# ------------------------------------------
# 3. Preprocess and Transform Text
# ------------------------------------------
X_new = vectorizer.transform(df[text_column])

# ------------------------------------------
# 4. Make Predictions
# ------------------------------------------
predictions = model.predict(X_new)
df['predicted_label'] = predictions

print("\n📊 Predictions Completed!")
print(df[['text', 'predicted_label']].head(10))  # show first 10 predictions

# ------------------------------------------
# 5. Save Predictions to CSV
# ------------------------------------------
output_file = r"C:\Users\PMLS\Desktop\Diabetes_Prediction_Project\predictions.csv"
df.to_csv(output_file, index=False)
print(f"\n💾 Predictions saved to: {output_file}")
