#!/usr/bin/env python
# coding: utf-8

import requests

url = 'http://localhost:9696/predict'

patient = {
    "gender": "M",
     "age": 70,
     "smoking": "no",
     "yellow_fingers": "yes",
     "anxiety": "no",
     "peer_pressure": "yes",
     "chronic_disease": "no",
     "fatigue": "yes",
     "allergy": "yes",
     "wheezing": "yes",
     "alcohol_consuming": "yes",
     "coughing": "yes",
     "shortness_of_breath": "no",
     "swallowing_difficulty": "no",
     "chest_pain": "'no'"
}

response = requests.post(url, json=patient).json()
print(response)

if response['cancer'] == True:
    print('Refer patient for treatment')
else:
    print('Patient is okay')




