import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


data = {
    "Age": [25, 35, 45, 30, 50, 28, 60, 42, 38, 55],
    "BMI": [22, 28, 31, 24, 33, 23, 35, 29, 27, 34],
    "BloodSugar": [90, 130, 160, 100, 180, 95, 200, 145, 120, 190],
    "Diabetes": [0, 1, 1, 0, 1, 0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)
x = df[["Age", "BMI", "BloodSugar"]]
y = df["Diabetes"]
x_train , x_test , y_train , y_test = train_test_split(x,y,test_size=2 , random_state=42)

model = LogisticRegression()
model.fit(x_train,y_train)

pred = model.predict(x_test)
print(pred)

