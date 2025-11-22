import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from mpl_toolkits.mplot3d import Axes3D

# Data
data = {
    'Hours_Studied': [
        0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5,
        5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5,
        10.0, 10.5, 11.0, 11.5, 12.0, 0.8, 2.2, 3.8, 5.2, 6.8,
        7.2, 4.1, 8.3, 9.7, 1.8, 2.9, 3.3, 4.7, 5.9, 6.1,
        7.9, 8.8, 10.2, 11.3, 0.3, 12.0, 11.7, 9.1, 2.6, 1.2
    ],
    'Exam_Scores': [
        47, 49, 52, 50, 60, 58, 56, 58, 72, 69,
        70, 71, 69, 76, 78, 74, 73, 75, 76, 80,
        84, 89, 96, 97, 100, 54, 55, 60, 68, 75,
        78, 66, 76, 80, 56, 58, 57, 69, 72, 73,
        82, 81, 92, 99, 44, 100, 95, 82, 58, 53
    ],
    'sleeping_hours': [
        6.0, 5.5, 6.0, 5.0, 7.0, 6.5, 5.0, 4.5, 8.0, 7.5,
        6.5, 6.0, 5.5, 7.0, 6.0, 5.0, 4.0, 3.5, 3.0, 4.5,
        5.0, 6.0, 7.0, 7.5, 8.0, 6.8, 5.2, 4.9, 6.1, 5.8,
        6.3, 7.1, 4.2, 3.7, 6.0, 5.4, 4.8, 6.6, 5.9, 6.2,
        7.3, 5.7, 6.9, 7.8, 4.0, 8.5, 6.4, 5.1, 5.6, 6.0
    ]
}

df = pd.DataFrame(data)

# Features (X) and Target (y)
X = df[['Hours_Studied', 'sleeping_hours']]
y = df['Exam_Scores']

# Train the model
model = LinearRegression()
model.fit(X, y)

# Predictions
predicted_scores = model.predict(X)
print("Predicted Exam Scores:", predicted_scores)

# User input (robust)
try:
    user_hours_studied = float(input("Enter the number of hours studied: "))
    user_hours_slept = float(input("Enter the number of hours slept: "))
except ValueError:
    print("Please enter numeric values for hours.")
    raise

# Predict (use explicit 2D array)
predicted_score = model.predict(
    np.array([[user_hours_studied, user_hours_slept]]))
print(
    f"Predicted Exam Score for ({user_hours_studied}h studied, {user_hours_slept}h slept): {predicted_score[0]:.2f}")

# 3D Plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Scatter plot of actual data
ax.scatter(df['Hours_Studied'], df['sleeping_hours'],
           y, color='blue', label='Actual Scores')

# Create grid for regression plane
hours_range = np.linspace(df['Hours_Studied'].min(),
                          df['Hours_Studied'].max(), 10)
sleep_range = np.linspace(df['sleeping_hours'].min(),
                          df['sleeping_hours'].max(), 10)
hours_grid, sleep_grid = np.meshgrid(hours_range, sleep_range)
pred_grid = model.predict(np.c_[hours_grid.ravel(), sleep_grid.ravel()])
pred_grid = pred_grid.reshape(hours_grid.shape)

# Plot regression plane
ax.plot_surface(hours_grid, sleep_grid, pred_grid, alpha=0.5, color='red')

# Labels
ax.set_xlabel('Hours Studied')
ax.set_ylabel('Hours Slept')
ax.set_zlabel('Exam Score')
ax.legend()

plt.show()


# calculating R squared value
r_squared = model.score(X, y)
print(f"R-squared value of the model: {r_squared:.4f}")
