from flask import Flask, render_template, request
import pickle
import numpy as np



app = Flask(__name__)

# load the trained model
model = pickle.load(open("disease_model.pkl", "rb"))
def yes_no_to_int(value):
    return 1 if value.strip().lower() == "yes" else 0
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    fever = yes_no_to_int(request.form['fever'])
    cough = yes_no_to_int(request.form['cough'])
    fatigue = yes_no_to_int(request.form['fatigue'])
    headache = yes_no_to_int(request.form['headache'])
    nausea = yes_no_to_int(request.form['nausea'])

    # make prediction
    prediction = model.predict([[fever, cough, fatigue, headache, nausea]])[0]
    return f"The predicted disease is: {prediction}"


if __name__ == "__main__":
    app.run(debug=True)
