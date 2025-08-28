import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv("data/disease_symptoms.csv")

# Features (X) and Labels (y)
X = data.drop("disease", axis=1)
y = data["disease"]

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save trained model
with open("disease_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as disease_model.pkl")
