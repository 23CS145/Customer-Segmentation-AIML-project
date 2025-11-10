from flask import Flask, render_template, request, redirect, url_for
import joblib
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = joblib.load("customer_segmentation_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        age = float(request.form['age'])
        income = float(request.form['income'])
        spending_score = float(request.form['spending_score'])

        # Scale input
        input_data = scaler.transform(np.array([[age, income, spending_score]]))
        cluster = model.predict(input_data)[0]

        # Behavior mapping
        cluster_info = {
            0: ("Cautious Spenders", "High Income, Low Spending"),
            1: ("Impulsive Shoppers", "Low Income, High Spending"),
            2: ("Average Customers", "Moderate Income, Moderate Spending"),
            3: ("Premium Loyal Buyers", "High Income, High Spending"),
            4: ("Price-Sensitive Customers", "Low Income, Low Spending")
        }

        behavior_name, behavior_desc = cluster_info.get(cluster, ("Unknown Segment", "No data available"))

        # Store the result temporarily in query params (so it disappears on refresh)
        return redirect(url_for('home', 
                                cluster_number=cluster, 
                                behavior_name=behavior_name, 
                                behavior_description=behavior_desc))

    except Exception as e:
        print(f" Error: {str(e)}")
        return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True)
