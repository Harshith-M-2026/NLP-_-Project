# AgriSense AI – Crop Predictor & Multilingual Agricultural Assistant

A Flask web application with:
- Random Forest crop classification using seven inputs: N, P, K, temperature, humidity, pH and rainfall.
- Top-three crop suggestions with model probability scores.
- A multilingual agricultural FAQ chatbot with 30 prepared topic answers, English/Kannada/Telugu language detection, translation and basic follow-up context.
- Responsive HTML, CSS and JavaScript interface.

## Project structure

```text
AgriSense_AI_Crop_Predictor/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── crop_recommendation.csv
├── models/
│   └── crop_random_forest.joblib
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

## Requirements

- Python 3.10 or newer
- Internet connection for first-time package installation and for online translation (Kannada/Telugu translation uses GoogleTranslator via deep-translator).
- Chrome, Edge or Firefox

## Run on Windows (PowerShell)

Open PowerShell in this project folder:

```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
python app.py
```

The app attempts to open **http://127.0.0.1:5000** in a separate browser window automatically. If it does not, open that address manually. Keep the terminal open while using the website. To stop the server, press `Ctrl+C`.

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\\Scripts\\Activate.ps1
```

## Run on macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
python app.py
```

Open **http://127.0.0.1:5000**.

## Model and confidence

`train_model.py` trains a RandomForestClassifier and saves the fitted model to `models/crop_random_forest.joblib`. The web app displays the three largest `predict_proba` values. These values are model scores, not guaranteed probabilities of crop success or yield.

## Dataset notice

The included `data/crop_recommendation.csv` is a **synthetic demonstration dataset** generated from approximate crop-specific input profiles for this runnable project. It is not a verified field dataset and must not be used as the basis for real planting, fertilizer, pesticide or irrigation decisions. Replace it with a validated local dataset and retrain before any real-world use.

## Chatbot notice

The chatbot is a lightweight keyword/FAQ prototype, not a large language model. It detects English, Kannada or Telugu (Kannada and Telugu are detected using their Unicode scripts), translates non-English questions to English for FAQ matching, and translates the answer back into the same language used by the user. Kannada and Telugu translation requires internet access and may occasionally be inaccurate. If the online translation service is unavailable, the app may fall back to the original text. Conversation history is kept in the browser page and sent to the local Flask API; the current FAQ response logic does not yet use previous turns to reason contextually.

## Troubleshooting

- `No module named flask` or another package missing: activate `.venv` and run `pip install -r requirements.txt`.
- Port 5000 is busy: change `port=5000` at the bottom of `app.py` to `port=5001`, then open `http://127.0.0.1:5001`.
- Translation not working: check internet access. English FAQ responses continue to work offline.
- If you edit the CSV, rerun `python train_model.py`.
