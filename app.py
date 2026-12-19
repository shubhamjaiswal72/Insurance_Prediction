
# import os
#import joblib
# import pandas as pd

# from flask import Flask, request, jsonify , render_template
# from flask_cors import CORS

# # Initialize Flask application
# app = Flask(__name__)

# # Enable communication with frontend
# CORS(app)

# # Model file path
# MODEL_PATH = os.path.join(
#     os.path.dirname(os.path.abspath(__file__)),
#     "Insurence_prediction.pkl"
# )

# # Load trained ML model
# try:
#     model = joblib.load(MODEL_PATH)
#     print("Insurence prediction model loaded successfully!")

# except Exception as e:
#     print("Error loading model:", e)
#     model = None


# # Home route
# @app.route("/", methods=["GET"])
# def home():
#     return jsonify({
#         "message": "Insurence Prediction API is running!",
#         "status": "success"
#     })


# # Model information
# @app.route("/model-info", methods=["GET"])
# def model_info():

#     if model is None:
#     #     return jsonify({"error": "Model not loaded"}), 500

#     # features = getattr(model, "feature_names_in_", None)

#     # return jsonify({
#     #     "model": type(model).__name__,
#     #     "features": features.tolist() if features is not None else None
#         return render_template("index.html")
    


# # Prediction route
# @app.route("/predict", methods=["POST"])
# def predict():

#     try:
#         if model is None:
#             return jsonify({
#                 "error": "Model is not loaded"
#             }), 500

#         # Receive user input
#         data = request.get_json(silent=True)

#         if not isinstance(data, dict) or not data:
#             return jsonify({
#                 "error": "Please provide valid JSON input"
#             }), 400

#         # Get expected feature names
#         features = getattr(model, "feature_names_in_", None)

#         if features is not None:

#             expected_features = features.tolist()

#             missing_features = [
#                 feature for feature in expected_features
#                 if feature not in data
#             ]

#             if missing_features:
#                 return jsonify({
#                     "error": "Missing required features",
#                     "missing_features": missing_features
#                 }), 400

#             # Preserve training feature order
#             input_data = pd.DataFrame(
#                 [[data[feature] for feature in expected_features]],
#                 columns=expected_features
#             )

#         else:
#             # If model has no feature names, input order must
#             # match the exact training feature order.
#             return jsonify({
#                 "error": (
#                     "Model feature names are unavailable. "
#                     "Configure the training feature order first."
#                 )
#             }), 400

#         # Generate prediction
#         prediction = model.predict(input_data)

#         # Return prediction
#         return jsonify({
#             "status": "success",
#             "predicted_insurance_cost": float(prediction[0])
#         })

#     except (ValueError, TypeError) as e:
#         return jsonify({
#             "error": str(e)
#         }), 400

#     except Exception as e:
#         return jsonify({
#             "error": str(e)
#         }), 500


# # Run application
# if __name__ == "__main__":
#     app.run(
#         host="0.0.0.0",
#         port=5000,
#         debug=True
#     )





# # app.py

# import os
# import joblib
# import pandas as pd

# from flask import Flask, request, jsonify, render_template

# BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# app = Flask(
#     __name__,
#     template_folder=os.path.join(BASE_DIR, "templates")
# )

# MODEL_PATH = os.path.join(BASE_DIR, "Insurence_prediction.pkl")

# # Fallback column order (used only if the model has no feature_names_in_)
# DEFAULT_FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
# NUMERIC_FEATURES = ["age", "bmi", "children"]

# try:
#     model = joblib.load(MODEL_PATH)
#     print("Insurence prediction model loaded successfully!")
# except Exception as e:
#     print("Error loading model:", e)
#     model = None


# @app.route("/")
# def home():
#     return render_template("index.html")


# @app.route("/model-info")
# def model_info():
#     if model is None:
#         return jsonify({"error": "Model not loaded"}), 500

#     features = getattr(model, "feature_names_in_", None)

#     return jsonify({
#         "model": type(model).__name__,
#         "features": features.tolist() if features is not None else None
#     })


# @app.route("/predict", methods=["POST"])
# def predict():
#     try:
#         if model is None:
#             return jsonify({"error": "Model not loaded"}), 500

#         # Read JSON sent by fetch() in index.html
#         data = request.get_json(silent=True)
#         if not data:
#             return jsonify({"error": "No JSON data received"}), 400
#         # Make field names case-insensitive
#         data = {k.lower(): v for k, v in data.items()}

#         # Use the model's own feature order if available
#         features = getattr(model, "feature_names_in_", None)
#         expected_features = features.tolist() if features is not None else DEFAULT_FEATURES

#         # Check for missing fields
#         missing = [f for f in expected_features if f not in data]
#         if missing:
#             return jsonify({"error": f"Missing fields: {missing}"}), 400

#         # Build a one-row DataFrame in the correct column order
#         input_data = pd.DataFrame(
#             [[data[f] for f in expected_features]],
#             columns=expected_features
#         )

#         # Convert numeric columns
#         for col in NUMERIC_FEATURES:
#             if col in input_data.columns:
#                 input_data[col] = pd.to_numeric(input_data[col])

#         prediction = model.predict(input_data)
#         output = float(prediction[0])

#         # Key name must match what index.html reads
#         return jsonify({"predicted_insurance_cost": round(output, 2)})

#     except Exception as e:
#         return jsonify({"error": f"Prediction error: {str(e)}"}), 500


# if __name__ == "__main__":
#     app.run(debug=True, port=5000)


import os
import glob
import joblib
import pandas as pd

from flask import Flask, request, jsonify, render_template

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates")
)

# Find the model file automatically (any .pkl next to app.py)
pkl_files = glob.glob(os.path.join(BASE_DIR, "*.pkl"))
MODEL_PATH = pkl_files[0] if pkl_files else None

model = None
if MODEL_PATH is None:
    print("Error: no .pkl file found in", BASE_DIR)
else:
    try:
        model = joblib.load(MODEL_PATH)
        print("Insurance prediction model loaded successfully from:", MODEL_PATH)
    except Exception as e:
        print("Error loading model:", e)


def build_feature_pool(data):
    """Turn the raw form values into every encoded column the model might use."""
    age = float(data["age"])
    bmi = float(data["bmi"])
    children = int(float(data["children"]))
    sex = str(data["sex"]).strip().lower()
    smoker = str(data["smoker"]).strip().lower()
    region = str(data["region"]).strip().lower()

    pool = {
        # raw numeric values
        "age": age,
        "bmi": bmi,
        "children": children,

        # sex
        "is_female": int(sex == "female"),
        "is_male": int(sex == "male"),
        "sex_female": int(sex == "female"),
        "sex_male": int(sex == "male"),

        # smoker
        "is_smoker": int(smoker == "yes"),
        "smoker_yes": int(smoker == "yes"),
        "smoker_no": int(smoker == "no"),

        # BMI categories
        "bmi_category_underweight": int(bmi < 18.5),
        "bmi_category_normal": int(18.5 <= bmi < 25),
        "bmi_category_overweight": int(25 <= bmi < 30),
        "bmi_category_obese": int(bmi >= 30),
    }

    # region one-hot columns
    for r in ["northeast", "northwest", "southeast", "southwest"]:
        pool[f"region_{r}"] = int(region == r)

    # raw categorical values (in case the model is a full pipeline)
    pool["sex"] = sex
    pool["smoker"] = smoker
    pool["region"] = region

    return pool


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/model-info")
def model_info():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    features = getattr(model, "feature_names_in_", None)

    return jsonify({
        "model": type(model).__name__,
        "features": features.tolist() if features is not None else None
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if model is None:
            return jsonify({"error": "Model not loaded"}), 500

        data = request.get_json(silent=True)
        if not data:
            return jsonify({"error": "No JSON data received"}), 400

        features = getattr(model, "feature_names_in_", None)
        if features is None:
            return jsonify({"error": "Model has no feature names"}), 500
        expected_features = features.tolist()

        # Case-insensitive lookup table
        pool = {k.lower(): v for k, v in build_feature_pool(data).items()}

        unknown = [f for f in expected_features if f.lower() not in pool]
        if unknown:
            return jsonify({
                "error": f"Don't know how to build these model features: {unknown}"
            }), 400

        input_data = pd.DataFrame(
            [[pool[f.lower()] for f in expected_features]],
            columns=expected_features
        )

        prediction = model.predict(input_data)
        output = float(prediction[0])

        return jsonify({"predicted_insurance_cost": round(output, 2)})

    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)