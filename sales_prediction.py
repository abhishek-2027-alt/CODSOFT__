import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt

df = pd.read_csv("advertising (1).csv")

print("\n--- Data Snapshot ---")
print(df.head(), "\n")

X = df.drop("Sales", axis=1)
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("How good was the guess?")
print("R² Score:", round(r2_score(y_test, y_pred), 3))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))

plt.figure(figsize=(7, 4))
plt.scatter(y_test, y_pred, color="tomato", alpha=0.7, label="Predicted vs Actual")
plt.plot([y.min(), y.max()], [y.min(), y.max()], "b--", lw=2, label="Perfect Fit")
plt.title("Sales Prediction Reality Check", fontsize=13)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.legend()
plt.tight_layout()
plt.show()

new_campaign = pd.DataFrame({
    "TV": [230.0],
    "Radio": [37.8],
    "Newspaper": [69.2]
})

future_guess = model.predict(new_campaign)
print("\nPredicted sales for a future campaign:", float(future_guess[0]))
