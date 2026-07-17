from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

app = Flask(__name__)

# Load the trained model
model = joblib.load('diabetes_model.joblib')

# Load the raw data to fit the transformers
try:
    raw_df = pd.read_csv("diabetes_prediction_dataset.csv")
except FileNotFoundError:
    # Handle the case where the CSV is not found.
    # You might want to log this or have a fallback.
    print("Error: 'diabetes_prediction_dataset.csv' not found. Preprocessing might fail.")
    raw_df = pd.DataFrame() # Create an empty dataframe to avoid crashing the app


# Define the columns
numeric_cols = ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 'blood_glucose_level']
categorical_cols = ['gender', 'smoking_history']
input_cols = categorical_cols + numeric_cols # Reordered to match the form


# Fit the transformers on the raw data
imputer = SimpleImputer(strategy='mean').fit(raw_df[numeric_cols]) if not raw_df.empty else None
scaler = MinMaxScaler().fit(raw_df[numeric_cols]) if not raw_df.empty else None
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore').fit(raw_df[categorical_cols]) if not raw_df.empty else None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Get the input from the form
        gender = request.form['gender']
        age = float(request.form['age'])
        hypertension = int(request.form['hypertension'])
        heart_disease = int(request.form['heart_disease'])
        smoking_history = request.form['smoking_history']
        bmi = float(request.form['bmi'])
        HbA1c_level = float(request.form['HbA1c_level'])
        blood_glucose_level = int(request.form['blood_glucose_level'])

        # Create a dataframe from the input
        input_data = pd.DataFrame({
            'gender': [gender],
            'age': [age],
            'hypertension': [hypertension],
            'heart_disease': [heart_disease],
            'smoking_history': [smoking_history],
            'bmi': [bmi],
            'HbA1c_level': [HbA1c_level],
            'blood_glucose_level': [blood_glucose_level]
        })


        if not raw_df.empty:
            # Preprocess the input data
            input_data[numeric_cols] = imputer.transform(input_data[numeric_cols])
            input_data[numeric_cols] = scaler.transform(input_data[numeric_cols])
            
            encoded_cols = list(encoder.get_feature_names_out(categorical_cols))
            input_data[encoded_cols] = encoder.transform(input_data[categorical_cols])
            
            # Select the final features for prediction
            final_input = input_data[numeric_cols + encoded_cols]
        else:
            # If the CSV was not found, we can't preprocess, so we can't predict
            return render_template('index.html', prediction='Error: Could not load data for preprocessing.')


        # Make prediction
        prediction_result = model.predict(final_input)[0]

        if prediction_result == 1:
            prediction = 'Diabetic'
        else:
            prediction = 'Not Diabetic'

        return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
