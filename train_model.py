import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv("college_energy.csv")

# Use the correct column names for training features
X = df[["Students", "Computers", "AC_Units", "Lab_Equipment", "Area_sqft"]]
y = df["Monthly_Energy_Consumption_kWh"]

# Train the model
model = LinearRegression()
model.fit(X, y)

# Save the trained model
with open("energy_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as 'energy_model.pkl'")
