import flask
from flask import request, jsonify, render_template
import joblib
import numpy as np
import json # file format
import pickle # for loading and saving the model
import os # for communicating with invornment variables 

app=flask.Flask(__name__)
model =joblib.load(open('titanic_model.pkl','rb')) # loading the model rb means read binary

with open(os.path.join(os.path.dirname(__file__), 'titanic_model.pkl'), 'rb') as f:
    model_columns = joblib.load(f)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # form ofr user input
        pclass = int(request.form.get('pclass'))
        sex = int(request.form.get('sex'))
        age = float(request.form.get('age'))
        sibsp = int(request.form.get('sibsp'))
        parch = int(request.form.get('parch'))
        fare = float(request.form.get('fare'))

        # create a feautur array for prediction
        fearures = np.array([pclass, sex, age, sibsp, parch, fare])

        # make prediction
        prediction = model.predict([fearures])[0]
        probability = model.predict_proba([fearures])[0][1]
        confidence = round(probability*100,2) # confidence is the percentage of the predicted class, we multiply by 100 to get the percentage and we take the max of the two probabilities to get the confidence of the prediction

        # determine the result
        if prediction == 1:
            prediction_text = 'Survived'
            result_class = 'success'
        else:
            prediction_text = 'Not Survived'
            result_class = 'danger/not survived'

        confidence_text = f'Confidence: {confidence:.2f}%'


        return render_template('index.html', prediction_text=prediction_text, confidence_text=confidence_text, result_class=result_class)
    except Exception as e:
        return render_template('index.html', error_message=str(e))


if __name__ == '__main__':
    app.run(debug=True)
  




