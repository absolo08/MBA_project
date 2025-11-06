from flask import Flask, render_template, request
import numpy as np
from joblib import load

app = Flask(__name__)

# ---- Load your trained model ----
model = load("model_rf.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Collect features in the correct order
        features = [
            float(request.form.get('pre_score')),
            float(request.form.get('Age_in_years')),
            float(request.form.get('Percentage_in_10_Class')),
            float(request.form.get('Percentage_in_12_Class')),
            float(request.form.get('Percentage_in_Under_Graduate')),
            float(request.form.get('percentage_MBA')),
            float(request.form.get('Gender_Male')),
            float(request.form.get('STATE_East_Zone')),
            float(request.form.get('STATE_North_East')),
            float(request.form.get('STATE_North_Zone')),
            float(request.form.get('STATE_South_Zone')),
            float(request.form.get('STATE_West_Zone')),
            float(request.form.get('Previous_Degree_Commerce')),
            float(request.form.get('Previous_Degree_Engineering')),
            float(request.form.get('Previous_Degree_Management')),
            float(request.form.get('Previous_Degree_Science')),
            float(request.form.get('Marital_status_Single')),
            float(request.form.get('Place_you_belong_to_Semi_Urban')),
            float(request.form.get('Place_you_belong_to_Urban')),
            float(request.form.get('perceived_Job_Skill_prefered_skills')),
            float(request.form.get('perceived_Job_Skill_required_skills')),
            float(request.form.get('Specialization_HR')),
            float(request.form.get('Specialization_LOS')),
            float(request.form.get('Specialization_Marketing'))
        ]

        # Convert to numpy array
        input_data = np.array([features])

        # Make prediction
        prediction = model.predict(input_data)[0]

        return render_template('index.html', prediction_text=f'Predicted Post Score: {round(prediction, 2)}')

if __name__ == '__main__':
    app.run(debug=True)
