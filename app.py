from flask import Flask, request, render_template
import pandas as pd
import pickle

app = Flask(__name__)

def get_cleaned_data(form_data):
    """
    Extract and clean user input data from the form.
    """
    gestation = float(form_data['gestation'])
    parity = int(form_data['parity'])
    age = float(form_data['age'])
    height = float(form_data['height'])
    weight = float(form_data['weight'])
    smoke = float(form_data['smoke'])

    cleaned_data = {
        "gestation": [gestation],
        "parity": [parity],
        "age": [age],
        "height": [height],
        "weight": [weight],
        "smoke": [smoke]
    }

    return cleaned_data

@app.route('/', methods=['GET'])
def home():
    """
    Renders the home page with the input form.
    """
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def get_prediction():
    """
    Handles prediction requests, loads the model,
    performs prediction, and renders the result.
    """
    try:
        # get data from form
        baby_data_form = request.form
        baby_data_cleaned = get_cleaned_data(baby_data_form)

        # convert to dataframe with correct feature names
        baby_df = pd.DataFrame(baby_data_cleaned)

        # load the trained machine learning model
        with open("model.pkl", 'rb') as obj:
            model = pickle.load(obj)

        # make prediction
        prediction = model.predict(baby_df)
        prediction = round(float(prediction), 2)

        # render response with prediction
        return render_template("index.html", prediction=prediction)

    except Exception as e:
        # print error to logs for debugging
        print(f"[ERROR] An exception occurred in /predict: {e}")
        return render_template(
            "index.html",
            prediction="An error occurred during prediction. Please check the logs."
        )

if __name__ == '__main__':
    app.run(debug=True)
