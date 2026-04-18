import os
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from preprocess import load_data, preprocess_data, split_data

# 1. Load data
df = load_data("data/insurance.csv")

# 2. Preprocess
df = preprocess_data(df)

# 3. Split
X_train, X_test, y_train, y_test = split_data(df)

# 4. Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Predict
preds = model.predict(X_test)

# 6. Evaluate
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print("MAE:", mae)
print("R2 Score:", r2)

# 7. Save model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "app", "model.pkl")

joblib.dump(model, model_path)
print("Model saved at:", model_path)
