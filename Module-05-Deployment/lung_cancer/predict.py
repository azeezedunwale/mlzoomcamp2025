
# Loading the model

import pickle
from flask import Flask
from flask import request
from flask import jsonify

svc_file = 'model_10.bin'

with open(svc_file, 'rb') as f_in:
    dv, model = pickle.load(f_in)

print(dv, model)

app = Flask('cancer')

@app.route('/predict', methods=['POST'])

def predict():
    patient = request.get_json()

    X = dv.transform([patient])
    y_pred = model.predict_proba(X)[0, 1]
    cancer = y_pred >= 0.5

    result = {
        'cancer_probability': float(y_pred),
        'cancer': bool(cancer)
    }
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=9696)