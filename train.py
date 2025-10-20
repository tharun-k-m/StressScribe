import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import feature

df = pd.read_csv("features.csv")

# Check for label col
if 'label' not in df.columns:
    raise ValueError(" 'label' column missing! Please include a label (0=relaxed, 1=stressed) for each session.")

# Check for required features
missing_cols = [col for col in feature.FEATURE_COLUMNS if col not in df.columns]
if missing_cols:
    raise ValueError(f"Missing feature columns in features.csv: {missing_cols}")

X = df[feature.FEATURE_COLUMNS]
y = df['label']

# data sample spliting for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Training
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)

# Testing model
y_pred = model.predict(X_test)
print("\n Model Training Complete!")
print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "stress_model.pkl")
print("\n Model saved as 'stress_model.pkl'")