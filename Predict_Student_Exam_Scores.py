import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from mpl_toolkits.mplot3d import Axes3D

# Data
data = {
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Exam_Scores': [50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
    'sleeping_hours': [7, 6, 5, 8, 7, 6, 5, 4, 3, 2]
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

# User input
user_hours_studied = float(input("Enter the number of hours studied: "))
user_hours_sleeped = float(input("Enter the number of hours slept: "))
predicted_score = model.predict([[user_hours_studied, user_hours_sleeped]])
print(f"Predicted Exam Score for ({user_hours_studied}h studied, {user_hours_sleeped}h slept): {predicted_score[0]:.2f}")

# 3D Plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Scatter plot of actual data
ax.scatter(df['Hours_Studied'], df['sleeping_hours'], y, color='blue', label='Actual Scores')

# Create grid for regression plane
hours_range = np.linspace(df['Hours_Studied'].min(), df['Hours_Studied'].max(), 10)
sleep_range = np.linspace(df['sleeping_hours'].min(), df['sleeping_hours'].max(), 10)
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
