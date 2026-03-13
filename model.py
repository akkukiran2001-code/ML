# -*- coding: utf-8 -*-
import os
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.neighbors import KNeighborsClassifier

# helper to load data from the dataset directory regardless of cwd
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, 'dataset')

def _load(name):
    path = os.path.join(DATA_DIR, name)
    return pd.read_csv(path)

# --------------------------
# SIMPLE LINEAR REGRESSION
# --------------------------

slr_data = _load('score_updatedslr.csv')
X_slr = slr_data[['Hours']]
y_slr = slr_data['Scores']

slr_model = LinearRegression()
slr_model.fit(X_slr, y_slr)

# --------------------------
# MULTIPLE LINEAR REGRESSION
# --------------------------

mlr_data = _load('kc_house_dataMLR.csv')
X_mlr = mlr_data[['sqft_living', 'bedrooms']]
y_mlr = mlr_data['price']

mlr_model = LinearRegression()
mlr_model.fit(X_mlr, y_mlr)

# --------------------------
# POLYNOMIAL REGRESSION
# --------------------------

poly_data = _load('manufacturingPR.csv')
X_poly = poly_data[['Temperature (°C)']]
y_poly = poly_data['Quality Rating']

poly = PolynomialFeatures(degree=2)
X_poly_transformed = poly.fit_transform(X_poly)

poly_model = LinearRegression()
poly_model.fit(X_poly_transformed, y_poly)

# --------------------------
# LOGISTIC REGRESSION
# --------------------------

log_data = _load('Social_Network_Adslogisticrlogistic.csv')
X_log = log_data[['Age', 'EstimatedSalary']]
y_log = log_data['Purchased']

log_model = LogisticRegression()
log_model.fit(X_log, y_log)

# --------------------------
# KNN
# --------------------------

knn_data = _load('diabetesknn.csv')
X_knn = knn_data.drop('Outcome', axis=1)
y_knn = knn_data['Outcome']

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_knn, y_knn)
