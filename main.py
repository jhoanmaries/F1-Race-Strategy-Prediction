import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

file_path = r"C:\Users\ASUS ViVoBook\Downloads\F1 Race Strategy Predictor\data\race_results.csv"
df = pd.read_csv(file_path)

le_driver = LabelEncoder()
df["driver_encoded"] = le_driver.fit_transform(df["driverName"])

le_constructor = LabelEncoder()
df["constructor_encoded"] = le_constructor.fit_transform(df["constructorName"])

features = ["grid", "driver_encoded", "constructor_encoded"]
target = "position"

X = df[features]
y = df[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train,y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: {mae:.2f}")
print(f"R^2 Score: {r2:.2f}")

example = pd.DataFrame({
    'grid': [1],
    'driver_encoded': [le_driver.transform(['Lewis Hamilton'])[0]],
    'constructor_encoded': [le_constructor.transform(['Mercedes'])[0]]
})
predicted_position = model.predict(example)[0]
print(f"Predicted finishing position for Lewis Hamilton on pole: {predicted_position:.2f}")