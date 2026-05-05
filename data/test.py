import joblib

model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

text = ["Your account has been suspended. Click here to verify."]

transformed = vectorizer.transform(text)

prediction = model.predict(transformed)[0]
confidence = model.predict_proba(transformed)[0].max()

print("Prediction:", "PHISHING" if prediction == 1 else "SAFE")
print("Confidence:", confidence)