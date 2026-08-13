import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/energydata_complete.csv")

print("Dataset loaded successfully!")

# Convert date into datetime
df["date"] = pd.to_datetime(df["date"])

# Create useful time features
df["hour"] = df["date"].dt.hour
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month

# Select features for our first model
features = [
    "lights",
    "T1",
    "RH_1",
    "T_out",
    "RH_out",
    "Windspeed"
]

X = df[features]
y = df["Appliances"]

print("\nFeatures used:")
print(features)

print("\nTarget:")
print("Appliances")

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Make predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2  :", round(r2, 4))

# Save model
joblib.dump(model, "model/energy_model.pkl")

# Save feature names
joblib.dump(features, "model/features.pkl")

print("\nModel saved successfully!")
print("Location: model/energy_model.pkl")