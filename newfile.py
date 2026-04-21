import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt


area = np.array([500, 700, 900, 1100, 1300]).reshape(-1, 1)
price = np.array([50, 65, 80, 95, 110])


model = LinearRegression()

model.fit(area, price)
user_area = 1000
predicted_price = model.predict([[user_area]])


print("\nPredicted price for", user_area, "sq.ft:", predicted_price[0], "lakhs")
print("\nSlope (m):", model.coef_[0])
print("Intercept (b):", model.intercept_)
plt.scatter(area, price, color='blue', label='Actual Data')
plt.plot(area, model.predict(area), color='red', label='Regression Line')
plt.xlabel("Area (sq.ft)")
plt.ylabel("Price (lakhs)")
plt.title("House Price Prediction")
plt.legend()
plt.show()