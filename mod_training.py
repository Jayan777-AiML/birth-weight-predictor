from flask import Flask, request, jsonify
import pandas as pd
import pickle

app = Flask(__name__)


## define your endpoint
@app.route("/predict", methods=['POST'])  
def get_prediction():
    baby_data = request.get_json()

    # Convert into dataframe
    baby_df = pd.DataFrame(baby_data)

    # Load machine learning trained model
    with open("model/model.pkl", 'rb') as obj:
        model = pickle.load(obj)

    # Make prediction
    prediction = model.predict(baby_df)
    prediction = round(float(prediction[0]), 2)

    # Return as JSON
    response = {'prediction': prediction}
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True)
