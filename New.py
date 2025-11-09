import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets, linear_model
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
np.set_printoptions(precision=2)


X = np.array([
    [30000, 90000],
    [33000, 86000],
    [67000, 49000],
    [37000, 24000],
    [91000, 74000],
    [69000, 93000],
    [82000, 104000]
])

y = np.array([0, 0, 1, 0, 1, 1, 1])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.4, random_state=42)

scaler = StandardScaler()
X_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.fit_transform(X_test)



sgdr = SGDRegressor(max_iter=1000)
sgdr.fit(X_norm, y_train)
print(sgdr)
print(f"number of iterations completed: {sgdr.n_iter_}, number of weight updates: {sgdr.t_}")
y_pred = sgdr.predict(X_norm)
y_test_pred = sgdr.predict(X_test_norm)

print("Prediction:", y_pred)
print("Actual:", y_test)


# plot predictions and targets vs original features
fig,ax=plt.subplots(1,2,figsize=(12,3),sharey=True)
for i in range(len(ax)):
    ax[i].scatter(X_test_norm[:,i],y_test, label = 'target')
    # ax[i].set_xlabel(X_features[i])
    ax[i].scatter(X_test_norm[:,i],y_test_pred, label = 'predict')
ax[0].set_ylabel("Price"); ax[0].legend();
fig.suptitle("target versus prediction using z-score normalized model on test dataset")
plt.show()
