import joblib
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

model = joblib.load(MODEL_PATH)

new_data = pd.DataFrame({
    "size": [70],
    "rooms": [3]
})

prediction = model.predict(new_data)
print("🏠 Predicted price:", prediction[0])
