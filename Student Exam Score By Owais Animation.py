# Muhammad Owais Raza Qadri
# Task-1_Student Exam Score Prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score


np.random.seed(42)
num_students = 200
hours_studied = np.random.uniform(1, 10, num_students)
sleep_hours = np.random.normal(7, 1, num_students)
participation = np.random.randint(1, 11, num_students)


base_scores = 30 + 4.5 * hours_studied + 2.5 * sleep_hours + 1.2 * participation
noise = np.random.normal(0, 5, num_students)
scores = np.clip(base_scores + noise, 0, 100) 


df = pd.DataFrame({
    'Hours_Studied': hours_studied,
    'Sleep_Hours': sleep_hours,
    'Participation': participation,
    'Score': scores
})

print("=== Synthetic Dataset Generated ===")
print(df.head())
print("\nDataset shape:", df.shape)


plt.figure(figsize=(15, 10))


plt.subplot(2, 2, 1)
sns.histplot(df['Score'], kde=True, bins=20)
plt.title('Score Distribution')


plt.subplot(2, 2, 2)
sns.scatterplot(x='Hours_Studied', y='Score', data=df)
plt.title('Study Hours vs Score')


plt.subplot(2, 2, 3)
sns.scatterplot(x='Sleep_Hours', y='Score', data=df)
plt.title('Sleep Hours vs Score')


plt.subplot(2, 2, 4)
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlation')

plt.tight_layout()
plt.savefig('data_visualization.png')
plt.show()


X = df[['Hours_Studied']]
y = df['Score']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


print("\n=== Linear Regression (Single Feature) ===")
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)


lr_mse = mean_squared_error(y_test, y_pred)
lr_r2 = r2_score(y_test, y_pred)
print(f"MSE: {lr_mse:.2f}, R²: {lr_r2:.2f}")
print(f"Equation: Score = {lr.intercept_:.2f} + {lr.coef_[0]:.2f}*Hours_Studied")


plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted')
plt.xlabel('Study Hours')
plt.ylabel('Score')
plt.title('Linear Regression Prediction')
plt.legend()
plt.savefig('linear_regression.png')
plt.show()


print("\n=== Polynomial Regression (Degree=2) ===")
poly = PolynomialFeatures(degree=2)
X_poly_train = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)

pr = LinearRegression()
pr.fit(X_poly_train, y_train)
y_pred_poly = pr.predict(X_poly_test)

poly_mse = mean_squared_error(y_test, y_pred_poly)
poly_r2 = r2_score(y_test, y_pred_poly)
print(f"MSE: {poly_mse:.2f}, R²: {poly_r2:.2f}")

plt.scatter(X_test, y_test, color='blue', label='Actual')
sorted_vals = X_test.sort_values('Hours_Studied')
X_poly_sorted = poly.transform(sorted_vals)
y_poly_sorted = pr.predict(X_poly_sorted)
plt.plot(sorted_vals, y_poly_sorted, color='green', linewidth=2, label='Polynomial Fit')
plt.xlabel('Study Hours')
plt.ylabel('Score')
plt.title('Polynomial Regression (Degree=2)')
plt.legend()
plt.savefig('polynomial_regression.png')
plt.show()

print("\n=== Multi-Feature Linear Regression ===")
X_multi = df[['Hours_Studied', 'Sleep_Hours', 'Participation']]
X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
    X_multi, y, test_size=0.2, random_state=42
)

lr_multi = LinearRegression()
lr_multi.fit(X_train_multi, y_train_multi)
y_pred_multi = lr_multi.predict(X_test_multi)

multi_mse = mean_squared_error(y_test_multi, y_pred_multi)
multi_r2 = r2_score(y_test_multi, y_pred_multi)
print(f"MSE: {multi_mse:.2f}, R²: {multi_r2:.2f}")
print("Coefficients:")
for feature, coef in zip(X_multi.columns, lr_multi.coef_):
    print(f"{feature}: {coef:.2f}")

results = pd.DataFrame({
    'Model': ['Linear (1 Feature)', 'Polynomial (Degree=2)', 'Multi-Feature'],
    'MSE': [lr_mse, poly_mse, multi_mse],
    'R² Score': [lr_r2, poly_r2, multi_r2]
})

print("\n=== Model Comparison ===")
print(results)

results.to_csv('model_comparison.csv', index=False)
print("\nResults saved to 'model_comparison.csv'")