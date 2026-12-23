from pathlib import Path
import re
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "crop_random_forest.joblib"
DATA_PATH = ROOT / "data" / "crop_recommendation.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

app = Flask(__name__)

def load_model():
    if not MODEL_PATH.exists():
        # First run convenience: train automatically if the model file is absent.
        from train_model import main
        main()
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"]

model = load_model()

def predict_top_crops(values):
    frame = pd.DataFrame([values], columns=FEATURES)
    probabilities = model.predict_proba(frame)[0]
    ranked = sorted(zip(model.classes_, probabilities), key=lambda item: item[1], reverse=True)[:3]
    return [{"crop": str(crop).replace("_", " ").title(),
             "confidence": round(float(score) * 100, 1)} for crop, score in ranked]


FAQ_INTENTS = [
    {
        "id": "black_soil", "keywords": ["black soil", "black cotton soil", "soil for cotton"],
        "answer": "Black soil can suit cotton, soybean, sorghum, chickpea and some oilseeds, depending on rainfall, drainage and the local variety. Test the soil and check local agricultural recommendations before choosing a crop."
    },
    {
        "id": "soil_fertility", "keywords": ["improve soil fertility", "increase soil fertility", "soil fertility", "make soil fertile"],
        "answer": "Improve soil fertility by testing the soil, adding well-decomposed compost or farmyard manure, growing cover crops or legumes, rotating crops and applying nutrients only at the soil-test-recommended dose."
    },
    {
        "id": "soil_ph", "keywords": ["ideal soil ph", "soil ph", "ph for farming", "pH value"],
        "answer": "Many crops grow well around pH 6.0–7.5, but the ideal range depends on the crop. Test your field soil; apply lime or other amendments only according to the test result and local agricultural advice."
    },
    {
        "id": "rice_soil", "keywords": ["soil for rice", "soil for paddy", "rice soil", "paddy soil", "soil for growing rice", "soil best for rice", "soil is best for growing rice", "best soil for growing rice"],
        "answer": "Rice is commonly grown in clayey or clay-loam soils that retain water, with suitable drainage and a reliable water supply. Select a variety and field-water method suited to your local season and soil."
    },
    {
        "id": "soil_nutrients", "keywords": ["identify soil nutrients", "soil nutrient", "nutrients in soil", "soil test"],
        "answer": "A laboratory soil test is the most reliable way to identify soil nutrients. It can report pH and available nutrients such as nitrogen, phosphorus and potassium; follow the lab's crop-specific recommendations."
    },
    {
        "id": "rainy_crops", "keywords": ["rainy season", "rain season", "monsoon crop", "crops in rainy"],
        "answer": "Depending on rainfall, soil and local season, options may include rice, maize, millets, pulses or oilseeds. Check your district's sowing calendar and choose a crop that matches available water and drainage."
    },
    {
        "id": "low_water_crop", "keywords": ["less water", "low water", "less irrigation", "drought tolerant crop", "water requirement low"],
        "answer": "Millets such as ragi and sorghum, and some pulses such as chickpea or pigeon pea, can be more water-efficient than many other crops. Suitability still depends on soil, rainfall, season and variety."
    },
    {
        "id": "red_soil", "keywords": ["red soil", "crop for red soil", "crops in red"],
        "answer": "Groundnut, ragi, millets, pulses and some oilseeds may suit well-managed red soils. Check soil depth, acidity, fertility and rainfall, and use a soil test to guide amendments."
    },
    {
        "id": "summer_crops", "keywords": ["summer crops", "crops in summer", "summer season", "summer farming", "crops grow well in summer"],
        "answer": "Summer crop choices depend strongly on irrigation and local temperatures. With assured water, some regions grow vegetables, maize or short-duration pulses; where water is limited, choose locally recommended short-duration or drought-tolerant crops."
    },
    {
        "id": "profitable_crop", "keywords": ["profitable crop", "profit crop", "best crop for my farm", "crop for my farmland", "high income crop"],
        "answer": "A profitable crop depends on your district, soil test, water, season, input costs, market access and current prices. Compare local market demand and cultivation costs before deciding; share your location, soil and water availability for a more useful shortlist."
    },
    {
        "id": "rice_fertilizer", "keywords": ["fertilizer for rice", "fertiliser for rice", "fertilizer for paddy", "manure for rice", "best fertilizer for rice", "best fertiliser for rice", "fertilizer is best for rice", "fertiliser is best for rice"],
        "answer": "For rice, use a soil-test-based nutrient plan and follow the local agricultural department's recommendation for the variety and season. Nitrogen is often split across crop growth stages; avoid applying the full dose at once or exceeding the recommended rate."
    },
    {
        "id": "npk", "keywords": ["npk fertilizer", "npk fertiliser", "use of npk", "what is npk", "nitrogen phosphorus potassium"],
        "answer": "NPK stands for nitrogen, phosphorus and potassium. Nitrogen supports leafy growth, phosphorus supports roots and energy transfer, and potassium supports water regulation and crop health. The correct ratio and dose depend on the crop and soil test."
    },
    {
        "id": "nitrogen", "keywords": ["increase nitrogen", "nitrogen in soil", "nitrogen deficiency", "soil nitrogen"],
        "answer": "Improve soil nitrogen through suitable legumes or green manures, compost and recommended nitrogen fertilizer. Apply fertilizer in the right amount and at the right growth stage; a soil test or crop diagnosis helps avoid excess use."
    },
    {
        "id": "organic_manure", "keywords": ["organic manure", "benefits of manure", "farmyard manure", "compost benefits", "benefits of organic manure"],
        "answer": "Well-decomposed organic manure adds organic matter, improves soil structure and water-holding capacity, and supports soil organisms. Its nutrient content varies, so combine it with soil testing and balanced nutrient management."
    },
    {
        "id": "fertilizer_timing", "keywords": ["when apply fertilizer", "when to apply fertilizer", "when should i apply fertilizer", "fertilizer timing", "fertiliser timing", "apply manure"],
        "answer": "Fertilizer timing depends on the crop and its growth stage. Follow the crop-specific schedule from your local agriculture office or soil-test report; split applications where recommended and avoid application just before heavy rain."
    },
    {
        "id": "general_fertilizer", "keywords": ["fertilizer", "fertiliser", "manure", "chemical fertilizer"],
        "answer": "Choose fertilizer according to the crop, soil-test result and growth stage. Use balanced nutrients at the recommended dose, split applications when advised and avoid adding fertilizer without knowing the crop's needs."
    },
    {
        "id": "alternative_crop", "keywords": ["suggest another crop", "another crop", "different crop", "other crop"],
        "answer": "I can suggest an alternative crop, but the best choice depends on your district, soil type, season, irrigation availability and market access. Share these details so I can narrow down suitable options."
    },
    {
        "id": "pest_control", "keywords": ["control pests", "pest control", "insect control", "crop pests", "pests in crops"],
        "answer": "Use integrated pest management: inspect fields regularly, identify the pest correctly, remove heavily affected plant parts when appropriate, conserve beneficial insects and use traps or biological controls. Use only locally approved pesticides when necessary and follow the label."
    },
    {
        "id": "plant_disease", "keywords": ["identify plant disease", "plant disease", "crop disease", "disease in plant", "leaf disease"],
        "answer": "Check which plant parts are affected, the pattern of spots or wilting, recent weather and whether pests are present. Take clear photos and consult a local agriculture officer or plant clinic before treatment; symptoms alone may not identify the disease reliably."
    },
    {
        "id": "yellow_leaves", "keywords": ["leaves turning yellow", "yellow leaves", "leaves are yellow", "leaf yellowing"],
        "answer": "Yellow leaves can result from overwatering, poor drainage, nutrient deficiency, pests or disease. Check soil moisture and the pattern of yellowing, inspect the underside of leaves and use a soil or plant diagnosis before applying fertilizer or pesticide."
    },
    {
        "id": "fungal", "keywords": ["fungal infection", "fungal disease", "fungus in crop", "fungal"],
        "answer": "Reduce fungal disease risk by using healthy seed, suitable spacing, good field drainage, crop rotation and removing infected residues where advised. Identify the disease first; use only a locally approved fungicide at the labelled dose if recommended."
    },
    {
        "id": "drying_crop", "keywords": ["crop is drying", "plant is drying", "plants drying", "crop drying", "wilting"],
        "answer": "A drying or wilting crop may be affected by water stress, waterlogging, root damage, pests or disease. Check soil moisture and drainage, inspect stems and roots, and seek local diagnosis before choosing a treatment."
    },
    {
        "id": "increase_yield", "keywords": ["increase crop production", "increase crop yield", "improve yield", "more production", "higher yield"],
        "answer": "Improve yield by choosing a locally adapted variety, sowing at the recommended time, testing soil, using quality seed, maintaining suitable plant spacing, managing water carefully and monitoring weeds, pests and diseases."
    },
    {
        "id": "drip", "keywords": ["drip irrigation", "benefits of drip", "drip system"],
        "answer": "Drip irrigation delivers water near plant roots, can reduce evaporation and runoff, and helps apply water more precisely. It is especially useful for suitable row and horticultural crops, but needs correct design, filtration and maintenance."
    },
    {
        "id": "tomato_water", "keywords": ["tomato plant water", "water for tomato", "how much water tomato", "tomato irrigation", "water does a tomato plant need", "tomato plant need"],
        "answer": "Tomato needs consistent soil moisture, but the exact water amount depends on plant age, soil, weather and irrigation method. Water near the root zone, avoid waterlogging and adjust irrigation using soil moisture and local crop guidance."
    },
    {
        "id": "crop_rotation", "keywords": ["crop rotation", "what is rotation", "rotate crops"],
        "answer": "Crop rotation means growing different crop types in sequence on the same field across seasons. Rotating cereals with legumes can help break some pest and disease cycles and improve soil management; choose a rotation suited to your region."
    },
    {
        "id": "organic_farming", "keywords": ["organic farming", "benefits of organic", "organic agriculture"],
        "answer": "Organic farming emphasizes compost and other permitted organic inputs, crop rotation, biodiversity and biological pest management. It can improve soil organic matter, but requires careful nutrient planning, pest monitoring and compliance with applicable certification rules."
    },
    {
        "id": "heavy_rain", "keywords": ["heavy rainfall", "heavy rain", "excess rain", "protect crops from rain", "flooding"],
        "answer": "Before heavy rain, clear safe field drains, secure stored inputs and harvest mature produce when practical. After rain, remove standing water where possible, avoid walking on saturated soil and inspect crops for lodging, erosion and disease."
    },
    {
        "id": "reduce_cost", "keywords": ["reduce farming costs", "lower farming cost", "reduce agriculture cost", "farming expenses"],
        "answer": "Control costs by testing soil before buying inputs, using quality seed at the recommended rate, applying balanced nutrients, using water efficiently, monitoring pests before treatment and comparing local input and market prices."
    },
    {
        "id": "drought", "keywords": ["drought conditions", "drought", "dry conditions", "water scarcity", "less rainfall"],
        "answer": "Under drought risk, consider locally recommended millets, pulses or other short-duration and drought-tolerant varieties. Use moisture conservation, mulching and timely sowing where suitable, and follow district advisories."
    },
    {
        "id": "soil_moisture", "keywords": ["maintain soil moisture", "soil moisture", "keep soil moist", "moisture in soil"],
        "answer": "Maintain soil moisture with organic mulch, crop residue cover, timely weed control, adding organic matter and efficient irrigation. Avoid over-irrigation and use field drainage to prevent waterlogging."
    },
    {
        "id": "before_sowing", "keywords": ["before sowing", "before planting", "precautions before sowing", "prepare for sowing", "seed sowing"],
        "answer": "Before sowing, check the local sowing window and weather, test soil, select a suitable variety, use clean quality seed, prepare a well-drained seedbed and follow recommended seed treatment and spacing guidance."
    },
]

DEFAULT_ANSWER = ("I can help with crop selection, soil health, irrigation, fertilizers, pests, plant diseases and farm practices. "
                  "Please describe your crop, soil, season or problem. For field-specific advice, share your district and consult your local agriculture office.")
FOLLOW_UP_PHRASES = ["what about", "tell me more", "explain more", "and then", "why", "how about", "another one", "suggest another", "more details"]


def detect_language(text):
    """Detect Kannada and Telugu by Unicode script; otherwise use langdetect."""
    if re.search(r"[\u0C80-\u0CFF]", text):
        return "kn"
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "te"
    try:
        from langdetect import detect
        code = detect(text)
        return code if code in ("en", "kn", "te") else "en"
    except Exception:
        return "en"


def translate_text(text, target, source="auto"):
    """Translate text while preserving the requested reply language."""
    if not text or target == source or (source == "auto" and target == "en"):
        return text
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source=source, target=target).translate(text)
    except Exception:
        return text


def find_intent(english_text):
    """Find the best matching prepared FAQ intent using phrase matching."""
    lowered = re.sub(r"[^a-z0-9. ]+", " ", english_text.lower())
    lowered = re.sub(r"\s+", " ", lowered).strip()
    best_intent, best_score = None, 0
    for intent in FAQ_INTENTS:
        score = 0
        for phrase in intent["keywords"]:
            phrase_norm = phrase.lower()
            if phrase_norm in lowered:
                score = max(score, len(phrase_norm.split()) * 3 + len(phrase_norm) / 30)
        if score > best_score:
            best_intent, best_score = intent, score
    return best_intent


def agricultural_answer(english_text, history=None):
    intent = find_intent(english_text)
    if intent:
        return intent["answer"], intent["id"]

    # Basic context support: for a short follow-up, reuse the previous topic and
    # explain that the user can ask a more specific question about that topic.
    message = english_text.lower().strip()
    is_follow_up = len(message.split()) <= 7 or any(p in message for p in FOLLOW_UP_PHRASES)
    if is_follow_up and isinstance(history, list):
        previous_user = next((item.get("text", "") for item in reversed(history)
                              if isinstance(item, dict) and item.get("role") == "user"), "")
        if previous_user:
            previous_english = previous_user
            previous_language = detect_language(previous_user)
            if previous_language in ("kn", "te"):
                previous_english = translate_text(previous_user, "en", source=previous_language)
            previous_intent = find_intent(previous_english)
            if previous_intent:
                return ("We were discussing " + previous_intent["id"].replace("_", " ") + ". "
                        + previous_intent["answer"] + " If you share the crop name and your location, I can make the guidance more specific."), previous_intent["id"]
    return DEFAULT_ANSWER, None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True)
        values = [float(payload[key]) for key in FEATURES]
        # Guard against clearly invalid inputs; these are broad input sanity limits, not agronomic advice.
        limits = {
            "N": (0, 300), "P": (0, 300), "K": (0, 300),
            "temperature": (-5, 60), "humidity": (0, 100),
            "ph": (0, 14), "rainfall": (0, 1000)
        }
        for key, value in zip(FEATURES, values):
            low, high = limits[key]
            if not low <= value <= high:
                return jsonify({"error": f"{key} must be between {low} and {high}."}), 400
        return jsonify({"predictions": predict_top_crops(values)})
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Please enter valid numbers in all seven fields."}), 400

@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        payload = request.get_json(force=True)
        message = str(payload.get("message", "")).strip()
        history = payload.get("history", [])
        if not message:
            return jsonify({"error": "Please type a question."}), 400

        # Determine the user's input language first. Kannada/Telugu are detected
        # directly from their Unicode scripts for better accuracy on short messages.
        language = detect_language(message)

        # The FAQ engine works in English, so translate the user's question first.
        english_message = (
            translate_text(message, "en", source=language)
            if language in ("kn", "te") else message
        )

        # Generate an agricultural answer in English.
        answer_en, matched_topic = agricultural_answer(english_message, history)

        # Translate the answer back into exactly the language detected from the input.
        answer = (
            translate_text(answer_en, language, source="en")
            if language in ("kn", "te") else answer_en
        )

        # Keep the last few exchanges in the browser conversation history.
        updated_history = (history[-8:] if isinstance(history, list) else []) + [
            {"role": "user", "text": message},
            {"role": "assistant", "text": answer}
        ]
        return jsonify({
            "answer": answer,
            "language": language,
            "language_name": {"en": "English", "kn": "Kannada", "te": "Telugu"}.get(language, "English"),
            "history": updated_history,
            "topic": matched_topic
        })
    except Exception as exc:
        return jsonify({"error": "Chat service could not process that message. Please try again."}), 500

if __name__ == "__main__":
    import webbrowser
    from threading import Timer

    url = "http://127.0.0.1:5000"
    Timer(1.5, lambda: webbrowser.open_new(url)).start()
    app.run(debug=True, host="127.0.0.1", port=5000, use_reloader=False)
