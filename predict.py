import pandas as pd
import joblib
import feature 

# loding model
try:
    model = joblib.load("stress_model.pkl")
    print(" Model loaded successfully!")
except FileNotFoundError:
    print(" Model 'stress_model.pkl' not found. Please run train.py first.")
    exit()

# collecting data
keystroke_file = "keystrokes.csv"
mouse_file = "mouse.csv"

# extracting features
features = feature.extract_features(keystroke_file, mouse_file, label=None)

if features.empty:
    print(" No features extracted. Cannot predict.")
    exit()

# selecting colums for prediction
X = features[feature.FEATURE_COLUMNS]

# predction
prediction = model.predict(X)[0] 
# Predict_proba returns [proba_class_0, proba_class_1]. We index the predicted class's probability.
prob = model.predict_proba(X)[0][prediction]

status = "😌 Relaxed" if prediction == 0 else "😣 Stressed"

print(f"\n🧠 Predicted State: {status}")
print(f"Confidence: {prob*100:.2f}%")

# === Optional: Save to log ===
features['predicted_label'] = prediction
features.to_csv("last_prediction.csv", index=False)
print("\n📄 Saved results to 'last_prediction.csv'")