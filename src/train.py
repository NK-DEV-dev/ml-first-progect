import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib
import os

# читаем данные
df = pd.read_csv("data/data.csv")

X = df[["size", "rooms"]]
y = df["price"]

# train / test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# обучаем модель
model = LinearRegression()
model.fit(X_train, y_train)

# сохраняем модель В КОРЕНЬ ПРОЕКТА
model_path = os.path.join(os.getcwd(), "model.pkl")
joblib.dump(model, model_path)

print("✅ Model trained and saved!")
print("📁 Saved to:", model_path)


