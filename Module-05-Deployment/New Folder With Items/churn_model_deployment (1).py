#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Pickle to save our model
import pickle


# # Bring our churn predition model for deployment

# ### Training churn model

# In[2]:


df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
df.columns = df.columns.str.lower().str.replace(' ', '_')

categorical_columns = list(df.dtypes[df.dtypes == 'object'].index)

for c in categorical_columns:
    df[c] = df[c].str.lower().str.replace(' ', '_')

df.totalcharges = pd.to_numeric(df.totalcharges, errors='coerce')
df.totalcharges = df.totalcharges.fillna(0)

df.churn = (df.churn == 'yes').astype(int)


# In[3]:


df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)


# In[4]:


numerical = ['tenure', 'monthlycharges', 'totalcharges']

categorical = [
    'gender',
    'seniorcitizen',
    'partner',
    'dependents',
    'phoneservice',
    'multiplelines',
    'internetservice',
    'onlinesecurity',
    'onlinebackup',
    'deviceprotection',
    'techsupport',
    'streamingtv',
    'streamingmovies',
    'contract',
    'paperlessbilling',
    'paymentmethod',
]


# In[5]:


def train(df_train, y_train, C=1.0):
    dicts = df_train[categorical + numerical].to_dict(orient='records')

    dv = DictVectorizer(sparse=False)
    X_train = dv.fit_transform(dicts)

    model = LogisticRegression(C=C, max_iter=1000)
    model.fit(X_train, y_train)
    
    return dv, model


# In[6]:


def predict(df, dv, model):
    dicts = df[categorical + numerical].to_dict(orient='records')

    X = dv.transform(dicts)
    y_pred = model.predict_proba(X)[:, 1]

    return y_pred


# In[7]:


C = 1.0
n_splits = 5


# In[8]:


kfold = KFold(n_splits=n_splits, shuffle=True, random_state=1)

scores = []

for train_idx, val_idx in kfold.split(df_full_train):
    df_train = df_full_train.iloc[train_idx]
    df_val = df_full_train.iloc[val_idx]

    y_train = df_train.churn.values
    y_val = df_val.churn.values

    dv, model = train(df_train, y_train, C=C)
    y_pred = predict(df_val, dv, model)

    auc = roc_auc_score(y_val, y_pred)
    scores.append(auc)

print('C=%s %.3f +- %.3f' % (C, np.mean(scores), np.std(scores)))


# In[9]:


scores


# In[10]:


dv, model = train(df_full_train, df_full_train.churn.values, C=1.0)
y_pred = predict(df_test, dv, model)

y_test = df_test.churn.values
auc = roc_auc_score(y_test, y_pred)
auc


# ## Saving our model

# In[11]:


# Our file name
output_file = f'model_C=%s.bin' % C
output_file


# In[12]:


# Our file name in another better way
output_file = f'model_C={C}.bin'
output_file


# In[13]:


# Saving our model

f_out = open(output_file, 'wb') 
pickle.dump((dv, model), f_out)

# Close the file to ensure that it has the content and other services can use
f_out.close()


# In[14]:


# use with statement to save model insetad in order to ensure the file is close all the time

with open(output_file, 'wb') as f_out: 
    pickle.dump((dv, model), f_out)


# ### Loading the model

# We restart the kernel to stimulate starting afresh

# In[1]:


# Pickle to save our model
import pickle


# In[2]:


# Create our input variable
input_file = 'model_C=1.0.bin'


# In[3]:


# Load model (chage 'wb' to 'rb', f_out to f_in, change dump to load)
with open(input_file, 'rb') as f_in: 
    dv, model = pickle.load(f_in)


# In[4]:


dv, model


# In[5]:


# Test the model with sample customer

customer = {
    'gender': 'female',
    'seniorcitizen': 0,
    'partner': 'yes',
    'dependents': 'no',
    'phoneservice': 'no',
    'multiplelines': 'no_phone_service',
    'internetservice': 'dsl',
    'onlinesecurity': 'no',
    'onlinebackup': 'yes',
    'deviceprotection': 'no',
    'techsupport': 'no',
    'streamingtv': 'no',
    'streamingmovies': 'no',
    'contract': 'month-to-month',
    'paperlessbilling': 'yes',
    'paymentmethod': 'electronic_check',
    'tenure': 1,
    'monthlycharges': 29.85,
    'totalcharges': 29.85
}


# In[6]:


# Encode the customer info to get feature matrix
dv.transform([customer])


# In[7]:


# Assign X the feature matrix variable
X = dv.transform([customer])


# In[8]:


# Predict X
model.predict_proba(X)


# We are interest in the second column probabilty i.e 0.63635842

# In[9]:


# Probability that the customer will churn 
model.predict_proba(X)[0, 1]


# In[10]:


# We assign the probability to y_pred
y_pred = model.predict_proba(X)[0, 1]


# ## Download the notebook as python file

# In[ ]:




