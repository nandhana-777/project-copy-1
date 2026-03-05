from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# Load trained models
model_class = joblib.load("model.pkl")  # Classification
model_reg = joblib.load("modelreg.pkl") # Regression

# Load dataset for autofill
df = pd.read_csv("solar_power_merged.csv")
df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
df['hour'] = df['DATE_TIME'].dt.hour
df['month'] = df['DATE_TIME'].dt.month
df['day'] = df['DATE_TIME'].dt.day
df['dayofweek'] = df['DATE_TIME'].dt.dayofweek

def get_random_row_data():
    try:
        # Get a random row
        row = df.sample(1).iloc[0]
        
        # We need lags for the power forecast
        # Mocking lags based on the selected row since they aren't explicit in CSV
        return {
            'row_index': int(row.name),
            'ambient_temp': float(row['AMBIENT_TEMPERATURE']),
            'module_temp': float(row['MODULE_TEMPERATURE']),
            'irradiation': float(row['IRRADIATION']),
            'hour': int(row['hour']),
            'month': int(row['month']),
            'day': int(row['day']),
            'dayofweek': int(row['dayofweek']),
            'lag_1': round(float(row['AC_POWER']) * 0.95, 2),
            'lag_2': round(float(row['AC_POWER']) * 0.98, 2),
            'lag_3': round(float(row['AC_POWER']) * 1.02, 2),
            'lag_4': round(float(row['AC_POWER']) * 0.96, 2),
            'lag_irrad': round(float(row['IRRADIATION']) * 0.99, 4)
        }
    except Exception:
        return {}

@app.route('/')
def home():
    # Pre-populate with a random row from the dataset
    autofill_data = get_random_row_data()
    return render_template("index.html", autofill_data=autofill_data)

@app.route('/about')
def about():
    return render_template("about.html")

@app.route('/support')
def support():
    return render_template("support.html")

@app.route('/predict_status', methods=['POST'])
def predict_status():
    try:
        # 5 Features for Classification
        ambient_temp = float(request.form['ambient_temp'])
        module_temp = float(request.form['module_temp'])
        hour = int(request.form['hour'])
        month = int(request.form['month'])
        dayofweek = int(request.form['dayofweek'])

        features = ['AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'hour', 'month', 'dayofweek']
        input_df = pd.DataFrame([[ambient_temp, module_temp, hour, month, dayofweek]], columns=features)

        prediction = model_class.predict(input_df)[0]
        prob = model_class.predict_proba(input_df)[0][1]

        result = "⚠️ Grid Failure Likely!" if prediction == 1 else "✅ Grid Operating Normally."
        
        return render_template("index.html", 
                               prediction=result, 
                               probability=f"{prob:.2f}",
                               prediction_type="classification",
                               autofill_data={'row_index': request.form.get('row_index')})

    except Exception as e:
        return render_template("index.html", prediction=f"Error: {e}")

@app.route('/predict_power', methods=['POST'])
def predict_power():
    try:
        # 12 Features for Regression
        data = {
            'AMBIENT_TEMPERATURE': float(request.form['ambient_temp']),
            'MODULE_TEMPERATURE': float(request.form['module_temp']),
            'IRRADIATION': float(request.form['irradiation']),
            'lag_1': float(request.form['lag_1']),
            'lag_2': float(request.form['lag_2']),
            'lag_3': float(request.form['lag_3']),
            'lag_4': float(request.form['lag_4']),
            'lag': float(request.form['lag_irrad']), # Mapped to lag_irrad in form
            'day': int(request.form['day']),
            'hour': int(request.form['hour']),
            'month': int(request.form['month'])
        }
        
        # Calculate derived feature
        lags = [data['lag_1'], data['lag_2'], data['lag_3'], data['lag_4']]
        data['ROLLING_AVG_1H'] = sum(lags) / 4

        # Important: Order must match model training
        cols = ['AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION', 
                'lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag', 'ROLLING_AVG_1H', 
                'day', 'hour', 'month']
        
        input_df = pd.DataFrame([[data[c] for c in cols]], columns=cols)
        prediction = model_reg.predict(input_df)[0]

        return render_template("index.html", 
                               prediction=f"{prediction:.2f}", 
                               prediction_type="regression",
                               autofill_data={'row_index': request.form.get('row_index')})

    except Exception as e:
        return render_template("index.html", prediction=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)
