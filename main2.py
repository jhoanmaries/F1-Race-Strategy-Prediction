import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

file_path = r"C:\Users\ASUS ViVoBook\Downloads\F1 Race Strategy Predictor\data\race_results.csv"
df = pd.read_csv(file_path)

df = df.dropna(subset=["position", "grid", "averageSpeed"])

le_driver = LabelEncoder()
df["driver_encoded"] = le_driver.fit_transform(df["driverName"])

le_constructor = LabelEncoder()
df["constructor_encoded"] = le_constructor.fit_transform(df["constructorName"])

features = ["grid", "driver_encoded", "constructor_encoded", "averageSpeed"]
target = "position"

X = df[features]
y = df[target].astype(int)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X,y)

print("F1 Race Strategy Predicor")
while True:
    driver_name = input("Enter driver name: ")
    if driver_name.lower() == "exit":
        break
    constructor_name = input("Enter F1 Team: ")
    grid_position = int(input("Enter Starting Grid Position: "))
    
    if driver_name not in le_driver.classes_ or constructor_name not in le_constructor.classes_:
        print("Driver or Constructor does not exist")
        continue

    driver_data = df[df["driverName"] == driver_name]
    avg_speed = driver_data["averageSpeed"].mean()

    f1_predict = pd.DataFrame({
        "grid": [grid_position],
        "driver_encoded": [le_driver.transform([driver_name])[0]],
        "constructor_encoded": [le_constructor.transform([constructor_name])[0]],
        "averageSpeed": [avg_speed]
    }) 

    predicted_position = model.predict(f1_predict)[0]
    print(f"Predicted finishing position: {predicted_position:.2f}\n")