import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# --- Pima Indian Dataset ---
df = pd.read_csv("diabetes.csv")
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model1 = RandomForestClassifier()
model1.fit(X_train, y_train)

pickle.dump(model1, open("model1.pkl", "wb"))
print("model1.pkl saved successfully!")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv("semi_structured_data.csv")

X = df['text']
y = df['label']

# Convert text to features
vectorizer = TfidfVectorizer(max_features=500)
X_vect = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_vect, y, test_size=0.2, random_state=42)

# Train model
model2 = RandomForestClassifier()
model2.fit(X_train, y_train)

# Save model and vectorizer
pickle.dump(model2, open("model2.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("model2.pkl and vectorizer.pkl saved successfully!")
