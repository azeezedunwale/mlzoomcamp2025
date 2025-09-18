#!/usr/bin/env python
# coding: utf-8


# Libraries
import pickle

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score

# Parameters
C = 10
output_file = f"model_{C}.bin"

# Data Preparation
df = pd.read_csv('survey lung cancer.csv')
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
values = {1: 'no', 2: 'yes'}
other_cat_col = ['smoking', 'yellow_fingers', 'anxiety',
       'peer_pressure', 'chronic_disease', 'fatigue', 'allergy', 'wheezing',
       'alcohol_consuming', 'coughing', 'shortness_of_breath',
       'swallowing_difficulty', 'chest_pain']
for c in other_cat_col:
    df[c] = df[c].map(values)

df.lung_cancer = df.lung_cancer.str.lower()

# Split the data in to train and test data
df_train, df_test = train_test_split(df, test_size=0.2, random_state=1)

# Target variable
y_train = df_train.lung_cancer.values
y_test = df_test.lung_cancer.values

del df_train['lung_cancer']
del df_test['lung_cancer']


patient = {
    'gender': 'M',
     'age': 70,
     'smoking': 'no',
     'yellow_fingers': 'yes',
     'anxiety': 'no',
     'peer_pressure': 'yes',
     'chronic_disease': 'no',
     'fatigue': 'yes',
     'allergy': 'yes',
     'wheezing': 'yes',
     'alcohol_consuming': 'yes',
     'coughing': 'yes',
     'shortness_of_breath': 'no',
     'swallowing_difficulty': 'no',
     'chest_pain': 'no'
}

# Training function
def train(df_train, y_train, C=1):
    df_train = df_train.to_dict(orient='records')
    dv = DictVectorizer(sparse=False)
    X_train = dv.fit_transform(df_train)
    model = SVC(kernel="poly", C=C, gamma=0.001, probability=True, random_state=1)
    model.fit(X_train, y_train)
    
    return dv, model

# Prediction function
def predict(df, dv, model):
    df_dict = df.to_dict(orient='records')
    X = dv.transform(df_dict)
    y_pred = model.predict_proba(X)[:, 1]
    
    return y_pred

# Model training & Testing
print("Training and Testing the model")
dv, model = train(df_train, y_train, C=C)
y_pred = predict(df_test, dv, model)
auc = roc_auc_score(y_test, y_pred)
print('Test AUC: ', auc)

# Save the model

output_file


with open(output_file, 'wb') as f_out:
    pickle.dump((dv, model), f_out)

print("Model saved to: ", output_file)





