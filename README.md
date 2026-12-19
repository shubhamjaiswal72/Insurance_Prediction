# Insurance Cost Predictor

A Flask web app that estimates medical insurance charges from a person's details using a trained machine learning regression model.

**Live demo:** https://insurance-prediction1.onrender.com/

> The app runs on Render's free plan, so the first visit after a period of inactivity can take about a minute to load.

## Features

- Simple web form for entering personal details
- Predicts estimated insurance charges using a saved ML model (`.pkl`)
- Converts form inputs into the encoded features the model was trained on
- JSON API endpoint (`/predict`) and a model inspection endpoint (`/model-info`)
- Input validation with clear error messages
- Responsive layout for desktop and mobile

## Inputs

| Field | Description |
|-------|-------------|
| Age | Age of the person |
| BMI | Body mass index |
| Children | Number of children covered by insurance |
| Sex | Male or Female |
| Smoking status | Yes or No |
| Region | Northeast, Northwest, Southeast or Southwest |

## Tech Stack

- Python
- Flask
- pandas
- scikit-learn
- joblib
- Gunicorn (production server)
- HTML, CSS and JavaScript
- Deployed on Render

## Project Structure

```
Insurance_Prediction/
├── app.py                     # Flask application
├── Insurence_prediction.pkl   # Trained ML model
├── requirements.txt           # Python dependencies
├── .gitignore
└── templates/
    └── index.html             # Web interface
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/shubhamjaiswal72/Insurance_Prediction.git
cd Insurance_Prediction
```

### 2. Create and activate a virtual environment

```bash
python -m venv myenv

# Windows
myenv\Scripts\activate

# macOS / Linux
source myenv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the app

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## API

### `POST /predict`

Request body (JSON):

```json
{
  "age": 33,
  "bmi": 24.5,
  "children": 1,
  "sex": "female",
  "smoker": "no",
  "region": "northwest"
}
```

Response:

```json
{
  "predicted_insurance_cost": 5000.00
}
```

### `GET /model-info`

Returns the model type and the feature names it expects.

## How It Works

1. The user fills in the form on the web page.
2. The browser sends the values as JSON to `/predict`.
3. `app.py` converts them into the model's encoded features (for example `is_female`, `is_smoker`, `region_*` and `bmi_category_*`).
4. The model predicts the charges and the result is shown on the page.

## Deployment on Render

1. Push the project to GitHub.
2. On Render, create a new **Web Service** and connect the repository.
3. Use these settings:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
4. Deploy. Render redeploys automatically on every push to `main`.

`requirements.txt` must include `gunicorn` and a `scikit-learn` version that matches the one used to train the model.

## Notes

- The model file must be in the same folder as `app.py`.
- The `templates` folder must be named exactly `templates`.
- Predictions are estimates for learning purposes and are not real insurance quotes.

## Author

Shubham Jaiswal

## License

Add a license of your choice, for example MIT.
