from flask import Flask, render_template, request, session, redirect, url_for
import pandas as pd
import os
import random
from openai import OpenAI

# Load .env file if present (requires: pip install python-dotenv)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; set XAI_API_KEY as an environment variable manually

app = Flask(__name__)
# Use a strong secret key via environment variable; falls back to a default for local dev
app.secret_key = os.getenv("FLASK_SECRET_KEY", "oracle-dev-secret-change-in-production")

# =========================
# DIAGNOSIS CONFIG
# =========================
SIMILARITY_THRESHOLD = 45.0  # 45% similarity threshold to stop early

# =========================
# BUILD DISEASE → SYMPTOM MAP
# Reads Training.csv once at startup.
# Collects only symptoms where value = 1 (yes).
# =========================
_DISEASE_SYMPTOMS: dict = {}
MASTER_SYMPTOM_LIST: list = []

# Resolve Training.csv relative to this script's directory so it works on any machine
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_CSV_PATH = os.path.join(_BASE_DIR, "Training.csv")

if os.path.exists(_CSV_PATH):
    try:
        _df = pd.read_csv(_CSV_PATH)
        _df = _df.drop(columns=[c for c in _df.columns if "Unnamed" in c], errors="ignore")
        _sym_cols = [c for c in _df.columns if c != "prognosis"]

        for _disease, _grp in _df.groupby("prognosis"):
            _max_vals = _grp[_sym_cols].max()
            _valid_syms = _max_vals[_max_vals == 1].index.tolist()
            _DISEASE_SYMPTOMS[_disease] = _valid_syms

        print(f"[INFO] Disease-symptom map loaded: {_CSV_PATH} ({len(_DISEASE_SYMPTOMS)} diseases)")

        # Use global symptom frequency to guarantee hitting a relevant symptom early
        _sym_sums = _df[_sym_cols].sum().sort_values(ascending=False)
        MASTER_SYMPTOM_LIST = _sym_sums[_sym_sums > 0].index.tolist()

    except Exception as _e:
        print(f"[ERROR] Could not read Training.csv: {_e}")

if not _DISEASE_SYMPTOMS:
    print("[WARN] Training CSV not found — similarity logic will fail")

# =========================
# SIMILARITY LOGIC
# =========================
def calculate_similarity(user_answers: dict) -> list:
    """
    Returns sorted list of tuple: (disease_name, similarity_percentage)
    user_answers: dict of {symptom: 1 or 0} -> e.g. {"fever": 1, "cough": 0}
    """
    user_yes = {sym for sym, val in user_answers.items() if val == 1}
    
    results = []
    for disease, syms in _DISEASE_SYMPTOMS.items():
        if not syms:
            continue
        disease_syms = set(syms)
        # Matches are the intersection of user yes answers and disease known symptoms
        matches = len(user_yes.intersection(disease_syms))
        similarity = (matches / len(disease_syms)) * 100
        results.append((disease, similarity))
        
    results.sort(key=lambda x: x[1], reverse=True)
    return results

# =========================
# xAI GROK CLIENT
# =========================
API_KEY = os.getenv("XAI_API_KEY", "")
client  = OpenAI(api_key=API_KEY or "no-key", base_url="https://api.x.ai/v1")

def get_ai_advice(disease: str) -> list:
    prompt = (
        f"You are a professional doctor. Give concise advice for a patient diagnosed with {disease}.\n"
        f"Format as exactly 5 bullet points covering:\n"
        f"1. Which specialist to consult\n"
        f"2. Precaution 1\n"
        f"3. Precaution 2\n"
        f"4. Basic treatment / self-care\n"
        f"5. Emergency warning signs\n"
        f"Keep each point to 1-2 sentences. Start every line with •"
    )
    try:
        resp = client.chat.completions.create(
            model="grok-beta",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5, max_tokens=300,
        )
        raw   = resp.choices[0].message.content.strip()
        lines = [l.strip().lstrip("•-").strip()
                 for l in raw.splitlines()
                 if l.strip() and (l.strip().startswith("•") or l.strip().startswith("-"))]
        return lines[:5] if lines else [l.strip() for l in raw.splitlines() if l.strip()][:5]
    except Exception as e:
        print(f"[AI ERROR] {e}")
        return [
            "Consult a General Physician as soon as possible.",
            "Take rest and avoid strenuous activity.",
            "Stay well hydrated and eat light meals.",
            "Follow the prescribed medication schedule.",
            "Seek emergency care if symptoms worsen rapidly.",
        ]

# =========================
# DOCTOR MAP
# =========================
DOCTOR_DICT = {
    "Fungal infection":                       "Dermatologist",
    "Allergy":                                "Allergist / Immunologist",
    "GERD":                                   "Gastroenterologist",
    "Chronic cholestasis":                    "Hepatologist",
    "Drug Reaction":                          "General Physician",
    "Peptic ulcer diseae":                    "Gastroenterologist",
    "AIDS":                                   "Infectious Disease Specialist",
    "Diabetes":                               "Endocrinologist",
    "Gastroenteritis":                        "Gastroenterologist",
    "Bronchial Asthma":                       "Pulmonologist",
    "Hypertension":                           "Cardiologist",
    "Migraine":                               "Neurologist",
    "Cervical spondylosis":                   "Orthopedic",
    "Paralysis (brain hemorrhage)":           "Neurologist",
    "Jaundice":                               "Hepatologist",
    "Malaria":                                "General Physician",
    "Chicken pox":                            "General Physician",
    "Dengue":                                 "General Physician",
    "Typhoid":                                "General Physician",
    "hepatitis A":                            "Hepatologist",
    "Hepatitis B":                            "Hepatologist",
    "Hepatitis C":                            "Hepatologist",
    "Hepatitis D":                            "Hepatologist",
    "Hepatitis E":                            "Hepatologist",
    "Alcoholic hepatitis":                    "Hepatologist",
    "Tuberculosis":                           "Pulmonologist",
    "Common Cold":                            "General Physician",
    "Pneumonia":                              "Pulmonologist",
    "Dimorphic hemmorhoids(piles)":           "Proctologist",
    "Heart attack":                           "Cardiologist",
    "Varicose veins":                         "Vascular Surgeon",
    "Hypothyroidism":                         "Endocrinologist",
    "Hyperthyroidism":                        "Endocrinologist",
    "Hypoglycemia":                           "Endocrinologist",
    "Osteoarthristis":                        "Orthopedic",
    "Arthritis":                              "Rheumatologist",
    "(vertigo) Paroymsal Positional Vertigo": "ENT Specialist",
    "Acne":                                   "Dermatologist",
    "Urinary tract infection":                "Urologist",
    "Psoriasis":                              "Dermatologist",
    "Impetigo":                               "Dermatologist",
}

# =========================
# SYMPTOM → NATURAL QUESTION
# =========================
SYMPTOM_QUESTIONS = {
    "itching":                        "Do you have itching on your skin?",
    "skin_rash":                      "Do you notice any skin rash?",
    "nodal_skin_eruptions":           "Do you have any nodal skin eruptions?",
    "continuous_sneezing":            "Are you sneezing continuously?",
    "shivering":                      "Do you feel shivering or chills?",
    "chills":                         "Are you experiencing chills?",
    "joint_pain":                     "Do you have joint pain?",
    "stomach_pain":                   "Do you have stomach pain?",
    "acidity":                        "Do you suffer from acidity or heartburn?",
    "vomiting":                       "Are you vomiting?",
    "fatigue":                        "Are you feeling unusually tired or fatigued?",
    "weight_gain":                    "Have you gained weight unexpectedly?",
    "weight_loss":                    "Have you lost weight without trying?",
    "cough":                          "Do you have a cough?",
    "high_fever":                     "Do you have a high fever (above 38°C / 100°F)?",
    "breathlessness":                 "Are you having difficulty breathing?",
    "sweating":                       "Are you sweating excessively?",
    "headache":                       "Do you have a headache?",
    "yellowish_skin":                 "Has your skin turned yellowish?",
    "dark_urine":                     "Is your urine dark in colour?",
    "nausea":                         "Are you feeling nauseous?",
    "loss_of_appetite":               "Have you lost your appetite?",
    "back_pain":                      "Do you have back pain?",
    "constipation":                   "Are you constipated?",
    "abdominal_pain":                 "Do you have abdominal pain?",
    "diarrhoea":                      "Are you experiencing diarrhoea?",
    "mild_fever":                     "Do you have a mild fever?",
    "chest_pain":                     "Do you have chest pain?",
    "dizziness":                      "Are you feeling dizzy?",
    "neck_pain":                      "Do you have neck pain?",
    "muscle_weakness":                "Do you feel muscle weakness?",
    "stiff_neck":                     "Do you have a stiff neck?",
    "swelling_joints":                "Do you have swelling in your joints?",
    "loss_of_balance":                "Do you have trouble maintaining balance?",
    "bladder_discomfort":             "Do you have discomfort in your bladder area?",
    "burning_micturition":            "Do you feel burning while urinating?",
    "palpitations":                   "Are you experiencing heart palpitations?",
    "anxiety":                        "Are you experiencing anxiety or nervousness?",
    "depression":                     "Are you feeling persistently sad or depressed?",
    "irritability":                   "Are you feeling unusually irritable?",
    "muscle_pain":                    "Do you have muscle pain or aches?",
    "phlegm":                         "Are you coughing up phlegm or mucus?",
    "throat_irritation":              "Do you have throat irritation or soreness?",
    "redness_of_eyes":                "Are your eyes red or irritated?",
    "runny_nose":                     "Do you have a runny nose?",
    "congestion":                     "Do you have nasal congestion or a blocked nose?",
    "blurred_and_distorted_vision":   "Is your vision blurred or distorted?",
    "swelled_lymph_nodes":            "Do you have swollen lymph nodes (neck or armpits)?",
    "malaise":                        "Do you have a general feeling of being unwell?",
    "dehydration":                    "Do you feel dehydrated or very thirsty?",
    "indigestion":                    "Are you having indigestion or upset stomach?",
    "loss_of_smell":                  "Have you lost your sense of smell?",
    "red_spots_over_body":            "Do you have red spots or patches on your body?",
    "muscle_wasting":                 "Have you noticed any muscle wasting or thinning?",
    "patches_in_throat":              "Do you have white patches in your throat?",
    "irregular_sugar_level":          "Do you have abnormal blood sugar levels?",
    "sunken_eyes":                    "Do your eyes appear sunken?",
    "swelling_of_stomach":            "Is your stomach swollen or bloated?",
    "puffy_face_and_eyes":            "Is your face or around your eyes puffy or swollen?",
    "enlarged_thyroid":               "Do you notice swelling in the front of your neck?",
    "brittle_nails":                  "Are your nails brittle or breaking easily?",
    "excessive_hunger":               "Are you feeling excessively hungry all the time?",
    "slurred_speech":                 "Is your speech slurred or hard to understand?",
    "knee_pain":                      "Do you have pain in your knee?",
    "hip_joint_pain":                 "Do you have pain in your hip joint?",
    "spinning_movements":             "Do you feel things spinning around you (vertigo)?",
    "unsteadiness":                   "Do you feel unsteady on your feet?",
    "weakness_of_one_body_side":      "Is one side of your body weaker than the other?",
    "passage_of_gases":               "Are you passing excessive gas?",
    "pain_during_bowel_movements":    "Do you have pain during bowel movements?",
    "bloody_stool":                   "Have you seen blood in your stool?",
    "swollen_legs":                   "Are your legs swollen?",
    "fast_heart_rate":                "Is your heart beating faster than usual?",
    "yellow_crust_ooze":              "Do you have yellow crust or oozing on your skin?",
    "pus_filled_pimples":             "Do you have pus-filled pimples or boils?",
    "blackheads":                     "Do you have blackheads on your skin?",
    "skin_peeling":                   "Is your skin peeling or flaking?",
    "blister":                        "Do you have blisters on your skin?",
    "prominent_veins_on_calf":        "Do you have visible, prominent veins on your calves?",
    "history_of_alcohol_consumption": "Do you have a history of regular alcohol consumption?",
    "receiving_blood_transfusion":    "Have you recently received a blood transfusion?",
    "receiving_unsterile_injections": "Have you received injections with unsterile equipment?",
    "distention_of_abdomen":          "Is your abdomen visibly distended or bloated?",
    "stomach_bleeding":               "Do you have signs of bleeding from your stomach?",
    "acute_liver_failure":            "Have you been told you may have liver failure?",
    "fluid_overload":                 "Do you feel fluid is building up in your body?",
    "toxic_look_(typhos)":            "Do you look or feel extremely ill or toxic?",
    "altered_sensorium":              "Are you feeling confused or disoriented?",
    "blood_in_sputum":                "Is there blood in your cough or sputum?",
    "painful_walking":                "Is walking painful for you?",
    "movement_stiffness":             "Do you feel stiffness when trying to move?",
    "polyuria":                       "Are you urinating much more often than usual?",
    "dischromic_patches":             "Do you have discoloured patches on your skin?",
    "watering_from_eyes":             "Are your eyes watering excessively?",
    "increased_appetite":             "Has your appetite increased significantly?",
    "family_history":                 "Do you have a family history of this type of illness?",
    "mucoid_sputum":                  "Are you producing thick, mucus-like sputum?",
    "rusty_sputum":                   "Is your sputum rusty-coloured or blood-tinged?",
    "lack_of_concentration":          "Are you having trouble concentrating?",
    "visual_disturbances":            "Are you experiencing any visual disturbances?",
    "red_sore_around_nose":           "Do you have red sores or irritation around your nose?",
    "silver_like_dusting":            "Do you see silver-like scaling or dusting on your skin?",
    "small_dents_in_nails":           "Do your nails have small dents or pits in them?",
    "inflammatory_nails":             "Are your nails inflamed, discoloured, or lifting?",
    "abnormal_menstruation":          "Do you have irregular or abnormal menstrual cycles?",
    "extra_marital_contacts":         "Have you had unprotected sexual contacts recently?",
    "coma":                           "Have you experienced any loss of consciousness?",
    "pain_in_anal_region":            "Do you have pain in the anal region?",
    "irritation_in_anus":             "Do you feel irritation or discomfort in the anal area?",
    "internal_itching":               "Do you feel itching internally (not on the skin surface)?",
    "weakness_in_limbs":              "Do you feel weakness in your arms or legs?",
    "cold_hands_and_feets":           "Do your hands and feet feel unusually cold?",
    "restlessness":                   "Are you feeling restless or unable to sit still?",
    "lethargy":                       "Are you feeling lethargic or very low on energy?",
    "ulcers_on_tongue":               "Do you have ulcers or sores on your tongue?",
    "swollen_extremeties":            "Are your hands or feet swollen?",
    "mood_swings":                    "Are you experiencing mood swings?",
    "spotting_urination":             "Do you notice spotting or unusual colour in your urine?",
    "foul_smell_of_urine":            "Does your urine have a foul or unusual smell?",
    "continuous_feel_of_urine":       "Do you constantly feel the urge to urinate?",
    "yellowing_of_eyes":              "Have the whites of your eyes turned yellow?",
    "drying_and_tingling_lips":       "Are your lips dry and tingling?",
    "swollen_blood_vessels":          "Do you have visibly swollen blood vessels?",
    "belly_pain":                     "Do you have pain in your belly area?",
    "obesity":                        "Would you say you are significantly overweight?",
    "bruising":                       "Do you bruise easily or without reason?",
    "cramps":                         "Are you experiencing muscle cramps?",
    "pain_behind_the_eyes":           "Do you have pain behind your eyes?",
    "scurring":                       "Do you notice scarring on your skin?",
    "sinus_pressure":                 "Do you feel pressure or pain in your sinuses?",
    "yellow_urine":                   "Is your urine yellow or discoloured?",
}

def symptom_to_question(feat: str) -> str:
    return SYMPTOM_QUESTIONS.get(feat, "Do you have " + feat.replace("_", " ").lower() + "?")

# =========================
# ROUTES
# =========================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/start")
def start():
    session.clear()
    session["answers"]   = {} # Store {"symptom_name": 1 or 0} form
    session["asked"]     = []
    session["count"]     = 0
    session["yes_count"] = 0
    
    # Randomly target between 8 and 10 questions for the initial Phase 1 set
    session["initial_target"] = random.randint(8, 10)
    session["initial_qs"] = random.sample(MASTER_SYMPTOM_LIST, session["initial_target"])
    
    return redirect(url_for("question"))


@app.route("/question", methods=["GET", "POST"])
def question():
    answers   = session.get("answers",   {})
    asked     = session.get("asked",     [])
    count     = session.get("count",     0)
    yes_count = session.get("yes_count", 0)
    initial_target = session.get("initial_target", 8)
    initial_qs     = session.get("initial_qs", [])

    # ── Save the answer from the PREVIOUS question ──
    if request.method == "POST":
        prev_q = session.get("current_q")
        if prev_q:
            ans = request.form.get("answer", "no")
            answers[prev_q] = 1 if ans == "yes" else 0
            if ans == "yes":
                yes_count += 1
            if prev_q not in asked:
                asked.append(prev_q)
            count += 1

        session["answers"]   = answers
        session["asked"]     = asked
        session["count"]     = count
        session["yes_count"] = yes_count

    asked_set = set(asked)
    next_q = None

    # PHASE 1 & 2 ROUTING
    if count < initial_target:
        # Phase 1: Random pick from pre-generated initial questions
        if count < len(initial_qs):
            next_q = initial_qs[count]
            # Safety loop to ensure it wasn't already asked
            while next_q in asked_set and count < len(initial_qs) - 1:
                count += 1
                next_q = initial_qs[count]
    else:
        # Phase 2: Adaptive checking
        similarities = calculate_similarity(answers)
        top_similarities = similarities[:3] if similarities else []
        
        if yes_count > 0:
            # Check if we should short-circuit with high confidence (> 45%)
            if top_similarities and top_similarities[0][1] >= SIMILARITY_THRESHOLD:
                return redirect(url_for("result"))
                
            # Pick next question from matched diseases to "verify" or "reach" it
            for disease, sim in similarities:
                if sim > 0:
                    disease_syms = _DISEASE_SYMPTOMS.get(disease, [])
                    unasked = [sym for sym in disease_syms if sym not in asked_set]
                    if unasked:
                        # Randomize the symptom picked from this disease for variance
                        next_q = random.choice(unasked)
                        break
                        
            # If exhausted all symptoms of all partially matched diseases
            if not next_q:
                return redirect(url_for("result"))
        else:
            # No Yes answers after initial phase
            # Stop if we hit 15 questions to avoid an infinite loop of 'no'
            if count >= 15:
                return redirect(url_for("no_result"))
                
            unasked = list(set(MASTER_SYMPTOM_LIST) - asked_set)
            if unasked:
                next_q = random.choice(unasked)

    # 3. If absolutely no features left to ask
    if next_q is None:
        return redirect(url_for("result") if yes_count > 0 else url_for("no_result"))


    # ── Render ──
    session["current_q"] = next_q
    
    # Calculate progress for smooth UI animation based on confidence vs threshold
    if yes_count > 0:
        sims = calculate_similarity(answers)
        best_sim = sims[0][1] if sims else 0
        progress = min(int((best_sim / SIMILARITY_THRESHOLD) * 100), 99)
    else:
        progress = min(int(count / (initial_target + 5) * 100), 80)

    return render_template(
        "question.html",
        question=symptom_to_question(next_q),
        q_num=count + 1,
        total="∞",
        progress=progress,
        yes_count=yes_count,
        count=count,
    )


@app.route("/no_result")
def no_result():
    return render_template("no_result.html")


@app.route("/result")
def result():
    answers = session.get("answers", {})
    similarities = calculate_similarity(answers)
    
    if not similarities or similarities[0][1] == 0:
        return redirect(url_for("no_result"))

    top3 = similarities[:3]

    results = []
    for disease, sim_pct in top3:
        doctor  = DOCTOR_DICT.get(disease, "General Physician")
        bullets = get_ai_advice(disease)
        results.append({
            "disease":     disease,
            "probability": round(min(sim_pct, 99.0), 1),
            "doctor":      doctor,
            "bullets":     bullets,
        })

    return render_template("result.html", results=results)


if __name__ == "__main__":
    app.run(debug=True)