import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = pd.read_csv("student_scores.csv")

X = data[['Hours']]
y = data['Score']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

model = LinearRegression()
model.fit(X_train, y_train)

hours = float(input("Enter study hours: "))
result = model.predict([[hours]])

print("Predicted score:", result[0])

plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Hours studied")
plt.ylabel("Score")
plt.show()
