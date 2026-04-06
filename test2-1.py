import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
train = pd.read_csv('data/train.csv')#读数据
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111,projection = '3d')
label_0 = train[train['Label'] == 0]
label_1 = train[train['Label'] == 1]
ax.scatter(label_0['Feature1'],
           label_0['Feature2'],
           label_0['Feature3'],
           c = 'blue',
           label ='Label',
           marker = 'o',
           s=20, 
           alpha=0.8)
ax.scatter(label_1['Feature1'],
           label_1['Feature2'], 
           label_1['Feature3'], 
           c='red', 
           label='Label 1', 
           marker='o',
           s=20, 
           alpha=0.8)
ax.set_xlabel('Feature1')
ax.set_ylabel('Feature2')
ax.set_zlabel('Feature3')
ax.set_title('Plot')
ax.legend()
plt.show()