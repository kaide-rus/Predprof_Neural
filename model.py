from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from random import *
import numpy as np
from keras import *


# data = pd.read_csv('data.csv')
# x = data[["area", "bedrooms", "age"]]
# y = data["price"]

# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# print(f'Размер обучающей выборки: {x_train.shape}')

# #Regression

# model = LinearRegression()
# model.fit(x_train, y_train)
# y_pred = model.predict(x_test)
# mse = mean_squared_error(y_test, y_pred)
# print(f"Среднеквадратичная ошибка: {mse}")

# coefficients = model.coef_
# intercept = model.intercept_

# for f, coef in zip(x.columns, coefficients):
#     print(f'{f}: {coef}')
# print(f'Свободный член: {intercept}')

# # Classifications

# n_rows = 800

# data = {
#     'area': np.random.choice([100, 200, 300, 400, 500], n_rows, p=[0.2, 0.2, 0.2, 0.2, 0.2]),
#     'bedrooms': np.random.choice([2, 3, 4, 5, 6], n_rows, p=[0.2, 0.2, 0.2, 0.2, 0.2]),
#     'age': np.random.choice([10, 20, 30, 40, 50], n_rows, p=[0.2, 0.2, 0.2, 0.2, 0.2]),
#     'category': np.random.choice(["Standart", "Luxury", "Affordable"], n_rows, p=[0.4, 0.3, 0.3])
# }

# df = pd.DataFrame(data)

# x = df[["area", "bedrooms", "age"]]
# y = df[['category']]

# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# model = DecisionTreeClassifier()

# model.fit(x_train, y_train)

# y_pred = model.predict(x_test)

# print(f"Прогнозируемые категории: {y_pred}")

# accuracy = accuracy_score(y_test, y_pred)
# print(f'Точность модели: {accuracy}')

# plt.figure(figsize=(10, 8))
# plot_tree(model, feature_names=['area', 'bedrooms', 'age'], class_names=model.classes_, filled=True)
# plt.show()

# # Classification

# data = pd.read_csv('data.csv')

# x = data[["area", "bedrooms", "age"]]

# interia = []
# for k in range(1, 11):
#     kmeans = KMeans(n_clusters=k, random_state=42)
#     kmeans.fit(x)
#     interia.append(kmeans.inertia_)
# plt.figure(figsize=(8, 5))
# plt.plot(range(1, 11), interia, marker='o')
# plt.ylabel("Interia")
# plt.show()

# klst = 3 # смотрим по графику
# kmeans = KMeans(n_clusters=klst, random_state=42)
# data['cluster'] = kmeans.fit_predict(x)
# print(data)

# import seaborn as sns
# plt.figure(figsize=(8, 5))
# sns.scatterplot(x=data['area'], y=data["age"], hue=data['cluster'], palette='viridis', s=100)
# plt.ylabel("Старость")
# plt.xlabel('Площадь')
# plt.show()

# TensorFlow

np.random.seed(42)
age = np.random.randint(18, 50, size=100)
income = np.random.randint(20000, 100000, size=100)

labels = np.array([1 if (a > 30 and i > 50000) else 0 for a, i in zip(age, income)])

data = pd.DataFrame({"age": age, "income": income, "label": labels})

print(data.head())

x = data[['age', 'income']].values
y = data['label'].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

import tensorflow as tf
from keras import Sequential
from keras.layers import Dense

# Model

model = Sequential([
    Dense(16, input_dim=2, activation='relu'),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy']) # 2) mean_squared_error -- для задач с одним центром, binary_crossentory -- для задач бинарного поиска данных, categorial_crossentory -- для задач с большим количеством категорий
print(model.summary())

# Studying

history = model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=50, batch_size=8)
loss, accuracy = model.evaluate(x_test, y_test)
print(f'Точность модели: {accuracy:.2f}')
predictions = model.predict(x_test)
predict_labels = (predictions > 0.5).astype(int)

comprasion = pd.DataFrame({"Actual": y_test, "Predicted":predict_labels.flatten()})
print(comprasion.head())

# Дофига данных если (время доставки от факторов)

# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import mean_absolute_error, mean_squared_error

# model - RandomForestClassifier(random_state=42)
# model.fit(x_train, y_train)

# y_pred = model.predict(x_test)
# mae = mean_absolute_error(y_test, y_pred)
# mse = mean_squared_error(y_test, y_pred)

# import joblib
# joblib.dump(model, 'model.joblib')