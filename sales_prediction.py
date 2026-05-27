import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# =========================================
# Step 1: Load Dataset
# =========================================

df = pd.read_csv("advertising.csv")

# Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# =========================================
# Step 2: Dataset Information
# =========================================

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# =========================================
# Step 3: Data Visualization
# =========================================

sns.pairplot(df)
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="Blues")
plt.title("Correlation Heatmap")
plt.show()

# =========================================
# Step 4: Define Features and Target
# =========================================

# Features
X = df[['TV', 'Radio', 'Newspaper']]

# Target Variable
y = df['Sales']

# =========================================
# Step 5: Split Dataset
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# =========================================
# Step 6: Train Model
# =========================================

model = LinearRegression()

model.fit(X_train, y_train)

# =========================================
# Step 7: Make Predictions
# =========================================

y_pred = model.predict(X_test)

# =========================================
# Step 8: Evaluate Model
# =========================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")

print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)

# =========================================
# Step 9: Compare Actual vs Predicted
# =========================================

comparison = pd.DataFrame({
    'Actual Sales': y_test,
    'Predicted Sales': y_pred
})

print("\nActual vs Predicted Sales:")
print(comparison.head())

# =========================================
# Step 10: Visualization
# =========================================

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.show()

# =========================================
# Step 11: Predict New Sales
# =========================================

# Example:
# TV = 230
# Radio = 37
# Newspaper = 69

new_data = [[230, 37, 69]]

prediction = model.predict(new_data)

print("\nPredicted Sales for New Advertising Data:")
print(prediction)

# =========================================
# End of Project
# =========================================
