from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import pandas as pd
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
X_train = train[['Feature1','Feature2','Feature3']]
y_train = train['Label']
X_test = test[['Feature1','Feature2','Feature3']]
y_test = test['Label']
svm = SVC(kernel='linear')
svm.fit(X_train,y_train)
y_pred = svm.predict(X_test)
accuracy = accuracy_score(y_test,y_pred)
print(f"acc:{accuracy*100:.2f}%")
print(f"未标准化 - 超平面方程:")
print(f"  w1*x1 + w2*x2 + w3*x3 + b = 0")
print(f"  系数: {svm.coef_}")
print(f"  截距: {svm.intercept_}")

