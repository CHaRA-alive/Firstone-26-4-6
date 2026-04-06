import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
X_train = train[['Feature1', 'Feature2', 'Feature3']]
y_train = train['Label']
X_test = test[['Feature1', 'Feature2', 'Feature3']]
y_test = test['Label']
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
svm2 = SVC(kernel='linear')
svm2.fit(X_train_scaled, y_train)
y_pred2 = svm2.predict(X_test_scaled)
acc2 = accuracy_score(y_test, y_pred2)
print(f"\n标准化后准确率: {acc2*100:.2f}%")
print(f"标准化 - 超平面方程:")
print(f"  系数: {svm2.coef_}")
print(f"  截距: {svm2.intercept_}")



