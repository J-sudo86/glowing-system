import sklearn
import numpy 
import pandas

data = pandas.read_csv("titanic.csv")

x_data = data[["Pclass", "Sex", "Age"]]
y_data = data[["Survived"]]

print(data.isnull().sum())

print(numpy.median(data["Age"]))

x_data["Sex"] = x_data["Sex"].map({"male": 0, "female": 1})

print(x_data)

x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x_data, y_data, test_size=0.2)

model = sklearn.linear_model.LogisticRegression()

model.fit(x_train, y_train)

predict_y = model.predict(x_test)

print(sklearn.metrics.accuracy_score(y_test, predict_y))

dummy_data = [[3, 1, 26]]
predict_y = model.predict(dummy_data)

print(predict_y)
