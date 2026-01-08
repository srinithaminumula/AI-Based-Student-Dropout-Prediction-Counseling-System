import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

file_path = r"C:/Users/shrav/OneDrive/Documents/srinitha/Personal projects/AI-Based Student Dropout Prediction & Counseling System/dataset.csv"
data = pd.read_csv(file_path)

X = data.drop("Dropout", axis=1)
y = data["Dropout"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved successfully!")
