from flask import Flask, render_template, request, redirect, url_for, session, flash, Response
from functools import wraps
from semi_data_load2 import predict_from_file
import os
import re
import pandas as pd
import sqlite3
from datetime import datetime

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)
app.secret_key = "supersecretkey"

# ---------------- DATABASE ----------------
DB_PATH = "users.db"

def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        first_name TEXT,
        last_name TEXT,
        phone TEXT,
        email TEXT UNIQUE,
        password TEXT
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        type TEXT,
        input_data TEXT,
        prediction TEXT,
        level TEXT,
        prediction_datetime TEXT
    )
    """)

    try:
        c.execute("ALTER TABLE results ADD COLUMN prediction_datetime TEXT")
    except sqlite3.OperationalError:
        pass

    c.execute("""
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        message TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()

# ---------------- LOGIN REQUIRED ----------------
def login_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please login first.", "warning")
            return redirect(url_for("home"))
        return func(*args, **kwargs)
    return wrapper

# ---------------- ML MODEL ----------------
df = pd.read_csv("diabetes.csv")
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ---------------- RISK LEVEL LOGIC ----------------
def calculate_clinical_risk(input_data, prob):
    """
    PIMA clinical values ke basis par Low / Moderate / High risk.
    Order:
    Pregnancies, Glucose, BloodPressure, SkinThickness,
    Insulin, BMI, DiabetesPedigreeFunction, Age
    """
    pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age = input_data

    risk_score = 0

    # Glucose: strongest indicator
    if glucose >= 200:
        return "High Risk"
    elif glucose >= 160:
        risk_score += 4
    elif glucose >= 126:
        risk_score += 2
    elif glucose >= 100:
        risk_score += 1

    # BMI
    if bmi >= 40:
        risk_score += 3
    elif bmi >= 35:
        risk_score += 2
    elif bmi >= 30:
        risk_score += 1

    # BloodPressure
    if blood_pressure >= 100:
        risk_score += 3
    elif blood_pressure >= 90:
        risk_score += 2
    elif blood_pressure >= 80:
        risk_score += 1

    # Insulin
    if insulin >= 250:
        risk_score += 2
    elif insulin >= 150:
        risk_score += 1

    # Age
    if age >= 60:
        risk_score += 2
    elif age >= 45:
        risk_score += 1

    # Pregnancies
    if pregnancies >= 10:
        risk_score += 2
    elif pregnancies >= 6:
        risk_score += 1

    # Diabetes Pedigree Function
    if dpf >= 1.20:
        risk_score += 2
    elif dpf >= 0.80:
        risk_score += 1

    # SkinThickness
    if skin_thickness >= 45:
        risk_score += 1

    # Model probability support, but not too aggressive
    if prob >= 0.85:
        risk_score += 2
    elif prob >= 0.65:
        risk_score += 1

    severe_present = (
        glucose >= 160 or
        bmi >= 35 or
        blood_pressure >= 90 or
        insulin >= 250 or
        dpf >= 1.20
    )

    if severe_present and risk_score >= 8:
        return "High Risk"
    elif risk_score >= 3:
        return "Moderate Risk"
    else:
        return "Low Risk"

def phrase_exists(text, phrase):
    """
    Negation handle karta hai:
    Example: 'no frequent urination' ko serious symptom count nahi karega.
    """
    text = text.lower()
    phrase = phrase.lower()

    start = 0
    while True:
        idx = text.find(phrase, start)
        if idx == -1:
            return False

        before = text[max(0, idx - 35):idx]
        negations = ["no ", "not ", "without ", "denies ", "none ", "negative for ", "no history of "]

        if not any(neg in before for neg in negations):
            return True

        start = idx + len(phrase)

def numeric_text_risk_score(text):
    """
    NLP text/doctor notes mein glucose, sugar, HbA1c numbers agar likhe hon
    to unko risk score mein include karta hai.
    """
    text = text.lower()
    score = 0

    # HbA1c / A1c patterns
    hba1c_patterns = [
        r"(hba1c|a1c)[^\d]{0,20}(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)[^\w]{0,20}(hba1c|a1c)"
    ]

    for pattern in hba1c_patterns:
        for match in re.finditer(pattern, text):
            nums = re.findall(r"\d+(?:\.\d+)?", match.group(0))
            if nums:
                value = float(nums[0])
                if value >= 8.0:
                    score += 4
                elif value >= 6.5:
                    score += 2
                elif value >= 5.7:
                    score += 1

    # Glucose / sugar patterns
    sugar_patterns = [
        r"(glucose|sugar|blood sugar|fasting|random)[^\d]{0,25}(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)[^\w]{0,25}(glucose|sugar|blood sugar|fasting|random)"
    ]

    for pattern in sugar_patterns:
        for match in re.finditer(pattern, text):
            nums = re.findall(r"\d+(?:\.\d+)?", match.group(0))
            if nums:
                value = float(nums[0])
                if value >= 200:
                    score += 4
                elif value >= 160:
                    score += 3
                elif value >= 126:
                    score += 2
                elif value >= 100:
                    score += 1

    return score

def is_diabetes_related_text(text):
    """
    NLP prediction sirf diabetes-related text par allow karega.
    Agar text AIDS, allergy, cancer, fever, skin disease, etc. ka ho
    aur diabetes ka proper context na ho, to prediction block ho jayegi.
    """
    text = str(text).lower().strip()

    if not text:
        return False

    # Direct diabetes-specific terms
    direct_diabetes_terms = [
        "diabetes",
        "diabetic",
        "prediabetes",
        "pre diabetes",
        "pre-diabetes",
        "type 1 diabetes",
        "type 2 diabetes",
        "gestational diabetes",
        "blood sugar",
        "sugar level",
        "sugar levels",
        "high sugar",
        "low sugar",
        "glucose",
        "high glucose",
        "fasting glucose",
        "fasting sugar",
        "random glucose",
        "random sugar",
        "hba1c",
        "hb a1c",
        "a1c",
        "insulin",
        "metformin",
        "hyperglycemia",
        "hypoglycemia",
        "ketone",
        "ketoacidosis",
        "diabetic neuropathy",
        "diabetic complication",
        "diabetic foot",
        "diabetic wound"
    ]

    for term in direct_diabetes_terms:
        if term in text:
            return True

    # Diabetes common symptom patterns.
    # Sirf aik symptom par prediction allow nahi hogi.
    # Kam az kam 2 diabetes-related symptoms hon to allow hogi.
    symptom_phrases = [
        "frequent urination",
        "urinate frequently",
        "excessive urination",
        "excessive thirst",
        "increased thirst",
        "very thirsty",
        "blurred vision",
        "blurry vision",
        "slow wound healing",
        "wound not healing",
        "delayed wound healing",
        "unexplained weight loss",
        "sudden weight loss",
        "fatigue",
        "tiredness",
        "tired",
        "numbness",
        "tingling",
        "burning feet",
        "dry mouth",
        "increased hunger",
        "excessive hunger"
    ]

    symptom_hits = 0
    for phrase in symptom_phrases:
        if phrase_exists(text, phrase):
            symptom_hits += 1

    if symptom_hits >= 2:
        return True

    # Numeric diabetes lab context
    if numeric_text_risk_score(text) > 0:
        return True

    # Non-diabetes diseases: agar diabetes context absent hai to reject
    non_diabetes_diseases = [
        "aids",
        "hiv",
        "skin allergy",
        "allergy",
        "rash",
        "eczema",
        "psoriasis",
        "acne",
        "asthma",
        "cancer",
        "tumor",
        "malaria",
        "dengue",
        "typhoid",
        "tuberculosis",
        "tb",
        "covid",
        "coronavirus",
        "flu",
        "influenza",
        "hepatitis",
        "jaundice",
        "kidney stone",
        "appendix",
        "appendicitis",
        "migraine",
        "pneumonia",
        "arthritis",
        "heart attack",
        "stroke",
        "fracture",
        "bone pain",
        "ear infection",
        "eye infection",
        "throat infection",
        "stomach infection",
        "food poisoning",
        "ulcer"
    ]

    for disease in non_diabetes_diseases:
        if disease in text:
            return False

    # Agar diabetes ka clear context nahi mila to reject
    return False

def is_clear_low_diabetes_text(text):
    """
    Agar diabetes-related text clearly normal/no symptoms batata hai,
    to NLP model ke diabetic output ko override karke non-diabetic + Low Risk karega.
    Example:
    normal glucose, normal sugar, no frequent urination, no excessive thirst, etc.
    """
    text = str(text).lower().strip()

    normal_terms = [
        "normal glucose",
        "normal sugar",
        "normal blood sugar",
        "glucose level normal",
        "sugar level normal",
        "blood sugar normal",
        "stable glucose",
        "stable sugar",
        "controlled sugar",
        "controlled glucose",
        "routine checkup"
    ]

    no_symptom_terms = [
        "no frequent urination",
        "no excessive thirst",
        "no increased thirst",
        "no blurred vision",
        "no blurry vision",
        "no fatigue",
        "no tiredness",
        "no slow wound healing",
        "no wound healing problem",
        "no numbness",
        "no tingling",
        "no diabetes symptoms",
        "no diabetic symptoms",
        "no symptoms"
    ]

    normal_hits = sum(1 for term in normal_terms if term in text)
    no_symptom_hits = sum(1 for term in no_symptom_terms if term in text)

    if normal_hits >= 1 and no_symptom_hits >= 1:
        return True

    if no_symptom_hits >= 3:
        return True

    return False

def calculate_text_risk(text, prediction):
    """
    Manual Notes aur Uploaded Doctor Notes ke liye Low / Moderate / High risk.
    """
    text = str(text).lower()

    if is_clear_low_diabetes_text(text):
        return "Low Risk"

    high_risk_phrases = [
        "very high glucose",
        "very high sugar",
        "very high blood sugar",
        "severe high sugar",
        "severe diabetes",
        "critical",
        "emergency",
        "uncontrolled diabetes",
        "uncontrolled blood sugar",
        "poorly controlled",
        "frequent urination",
        "excessive thirst",
        "increased thirst",
        "blurred vision",
        "sudden weight loss",
        "unexplained weight loss",
        "slow wound healing",
        "wound not healing",
        "numbness",
        "tingling",
        "neuropathy",
        "ketone",
        "ketoacidosis",
        "hospitalized",
        "insulin required",
        "insulin treatment",
        "diabetic complication",
        "complication"
    ]

    moderate_risk_phrases = [
        "borderline",
        "borderline high sugar",
        "borderline glucose",
        "slightly high sugar",
        "slightly high glucose",
        "mild high sugar",
        "mild glucose",
        "mild fatigue",
        "fatigue",
        "tired",
        "occasional thirst",
        "sometimes thirsty",
        "overweight",
        "family history",
        "prediabetes",
        "diet advised",
        "exercise advised",
        "monitoring",
        "monitor",
        "follow up",
        "blood pressure",
        "bmi slightly high",
        "bmi is slightly high",
        "mild symptoms"
    ]

    low_risk_phrases = [
        "normal",
        "stable",
        "controlled",
        "no symptoms",
        "no complaint",
        "routine checkup",
        "healthy",
        "normal sugar",
        "normal glucose",
        "improved",
        "diet controlled",
        "exercise",
        "no frequent urination",
        "no excessive thirst",
        "no blurred vision"
    ]

    high_hits = 0
    moderate_hits = 0
    low_hits = 0

    for phrase in high_risk_phrases:
        if phrase_exists(text, phrase):
            high_hits += 1

    for phrase in moderate_risk_phrases:
        if phrase_exists(text, phrase):
            moderate_hits += 1

    for phrase in low_risk_phrases:
        if phrase in text:
            low_hits += 1

    numeric_score = numeric_text_risk_score(text)

    model_diabetic = str(prediction).lower() == "diabetic"

    # Strong numeric result direct high
    if numeric_score >= 4:
        return "High Risk"

    # Multiple serious symptoms direct high
    if high_hits >= 3:
        return "High Risk"

    # Two serious symptoms + model diabetic bhi high
    if high_hits >= 2 and model_diabetic:
        return "High Risk"

    # One serious symptom with multiple moderate signs = moderate, not high
    if high_hits >= 1:
        return "Moderate Risk"

    # Moderate words / borderline condition / model diabetic = moderate
    if moderate_hits >= 2 or numeric_score >= 1 or model_diabetic:
        return "Moderate Risk"

    # Clear normal notes = low
    if low_hits >= 1:
        return "Low Risk"

    return "Low Risk"

def predict_diabetes(input_data):
    input_scaled = scaler.transform([input_data])
    pred = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]

    level = calculate_clinical_risk(input_data, prob)

    label = "non-diabetic" if pred == 0 else "diabetic"

    if label == "non-diabetic":
        level = "No Risk"

    return label, level

# ---------------- UPLOAD ----------------
UPLOAD_FOLDER = os.path.join(app.root_path, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {"csv", "txt"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def read_notes_text_from_file(file_path):
    """
    Uploaded txt/csv file se validation ke liye text nikalta hai.
    Prediction model ko call karne se pehle diabetes relevance check hota hai.
    """
    if file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    if file_path.endswith(".csv"):
        df_upload = pd.read_csv(file_path)

        if "sentence" in df_upload.columns:
            return " ".join(df_upload["sentence"].astype(str).tolist())

        text_columns = df_upload.select_dtypes(include=["object"]).columns.tolist()
        if text_columns:
            all_text = []
            for col in text_columns:
                all_text.extend(df_upload[col].astype(str).tolist())
            return " ".join(all_text)

        return df_upload.to_string(index=False)

    return ""

pima_features = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

# ---------------- PAGES ----------------
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

# ---------------- LOGIN ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    # If already logged in, go home (not predict)
    if session.get("user_id"):
        return redirect(url_for("home"))

    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        conn = get_conn()
        c = conn.cursor()
        c.execute("SELECT id, first_name FROM users WHERE email=? AND password=?", (email, password))
        user = c.fetchone()
        conn.close()

        if user:
            session["user_id"] = user[0]
            session["username"] = user[1]
            # NO success flash
            return redirect(url_for("home"))
        else:
            flash("Invalid credentials.", "danger")

    return render_template("login.html")

# ---------------- REGISTER VALIDATION ----------------
def is_valid_register_name(name):
    """
    First name / last name mein sirf letters allow hain.
    Number, space, special character start/mid/end kahin bhi allowed nahi.
    """
    return bool(re.fullmatch(r"[A-Za-z]+", name))

def is_valid_phone(phone):
    """
    Contact number ke liye valid Pakistani mobile formats:
    03001234567
    923001234567
    +923001234567
    """
    return bool(re.fullmatch(r"(03\d{9}|923\d{9}|\+923\d{9})", phone))

def is_valid_email(email):
    """
    Correct email format allow karega:
    abc@gmail.com
    abc@yahoo.com
    abc@university.edu
    abc@uni.edu.pk
    abc@company.com.pk
    """
    email_pattern = r"^[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$"

    if not re.fullmatch(email_pattern, email):
        return False

    if ".." in email:
        return False

    local_part, domain_part = email.rsplit("@", 1)

    if local_part.startswith(".") or local_part.endswith("."):
        return False

    if domain_part.startswith("-") or domain_part.endswith("-"):
        return False

    if ".-" in domain_part or "-." in domain_part:
        return False

    return True

# ---------------- REGISTER ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_id"):
        return redirect(url_for("home"))

    if request.method == "POST":
        first_name = request.form["first_name"].strip()
        last_name = request.form["last_name"].strip()
        phone = request.form["phone"].strip()
        email = request.form["email"].strip()
        password = request.form["password"]

        if not is_valid_register_name(first_name):
            flash("First name must contain letters only. Numbers, spaces and special characters are not allowed.", "warning")
            return render_template("register.html")

        if not is_valid_register_name(last_name):
            flash("Last name must contain letters only. Numbers, spaces and special characters are not allowed.", "warning")
            return render_template("register.html")

        if not is_valid_phone(phone):
            flash("Enter a valid contact number. Allowed formats: 03001234567, 923001234567, +923001234567.", "warning")
            return render_template("register.html")

        if not is_valid_email(email):
            flash("Enter a valid email address. Example: abc@gmail.com, abc@university.edu, abc@uni.edu.pk.", "warning")
            return render_template("register.html")

        data = (
            first_name,
            last_name,
            phone,
            email,
            password
        )

        conn = get_conn()
        c = conn.cursor()

        try:
            c.execute(
                "INSERT INTO users (first_name, last_name, phone, email, password) VALUES (?, ?, ?, ?, ?)",
                data
            )
            conn.commit()
            # no success flash (optional)
            return redirect(url_for("home"))
        except sqlite3.IntegrityError:
            flash("Email already exists.", "warning")
        finally:
            conn.close()

    return render_template("register.html")

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    username = session.get("username")

    if request.method == "POST":
        conn = get_conn()
        c = conn.cursor()

        # ----- PIMA -----
        if all(feat in request.form for feat in pima_features):
            values = [float(request.form[feat]) for feat in pima_features]
            prediction, level = predict_diabetes(values)
            prediction_datetime = datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")

            c.execute(
                "INSERT INTO results (username, type, input_data, prediction, level, prediction_datetime) VALUES (?, ?, ?, ?, ?, ?)",
                (username, "Clinical Data", str(values), prediction, level, prediction_datetime)
            )
            conn.commit()
            conn.close()

            return redirect(url_for("result_page") + f"?prediction={prediction}&level={level}")

        # ----- MANUAL -----
        manual_input = request.form.get("manual_input")
        if manual_input:
            if not is_diabetes_related_text(manual_input):
                conn.close()
                return redirect(url_for("result_page") + "?prediction=ERROR&level=")

            if is_clear_low_diabetes_text(manual_input):
                pred = "non-diabetic"
                level = "No Risk"
            else:
                temp = os.path.join(app.config["UPLOAD_FOLDER"], "manual.csv")
                pd.DataFrame({"sentence": [manual_input]}).to_csv(temp, index=False)

                df_res = predict_from_file(temp)
                pred = "diabetic" if int(df_res["predicted_label"].iloc[0]) == 1 else "non-diabetic"

                if pred == "non-diabetic":
                    level = "No Risk"
                else:
                    level = calculate_text_risk(manual_input, pred)

            prediction_datetime = datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")

            c.execute(
                "INSERT INTO results (username, type, input_data, prediction, level, prediction_datetime) VALUES (?, ?, ?, ?, ?, ?)",
                (username, "Manual Notes", manual_input, pred, level, prediction_datetime)
            )
            conn.commit()
            conn.close()

            return redirect(url_for("result_page") + f"?prediction={pred}&level={level}")

        # ----- FILE -----
        file = request.files.get("file_upload")
        if file and allowed_file(file.filename):
            path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(path)

            notes_text_for_validation = read_notes_text_from_file(path)

            if not is_diabetes_related_text(notes_text_for_validation):
                conn.close()
                return redirect(url_for("result_page") + "?prediction=ERROR&level=")

            if is_clear_low_diabetes_text(notes_text_for_validation):
                pred = "non-diabetic"
                level = "No Risk"
            else:
                df_res = predict_from_file(path)
                pred = "diabetic" if int(df_res["predicted_label"].iloc[0]) == 1 else "non-diabetic"

                if "sentence" in df_res.columns:
                    notes_text = " ".join(df_res["sentence"].astype(str).tolist())
                else:
                    notes_text = file.filename

                if pred == "non-diabetic":
                    level = "No Risk"
                else:
                    level = calculate_text_risk(notes_text, pred)

            prediction_datetime = datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")

            c.execute(
                "INSERT INTO results (username, type, input_data, prediction, level, prediction_datetime) VALUES (?, ?, ?, ?, ?, ?)",
                (username, "Uploaded Notes", file.filename, pred, level, prediction_datetime)
            )
            conn.commit()
            conn.close()

            return redirect(url_for("result_page") + f"?prediction={pred}&level={level}")

        conn.close()
        flash("Please enter data.", "warning")

    return render_template("predict.html", username=username, pima_features=pima_features)

# ---------------- RESULT ----------------
@app.route("/result")
@login_required
def result_page():
    return render_template(
        "result.html",
        username=session.get("username"),
        prediction=request.args.get("prediction"),
        level=request.args.get("level")
    )

# ---------------- HISTORY ----------------
@app.route("/history")
@login_required
def history():
    username = session.get("username")

    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "SELECT username, type, input_data, prediction, level, prediction_datetime FROM results WHERE username=? ORDER BY id DESC LIMIT 5",
        (username,)
    )
    records = c.fetchall()
    conn.close()

    return render_template("history.html", records=records)

# ---------------- DOWNLOAD HISTORY (CSV) ----------------
@app.route("/download-history")
@login_required
def download_history():
    username = session.get("username")

    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "SELECT username, type, input_data, prediction, level, prediction_datetime FROM results WHERE username=? ORDER BY id ASC",
        (username,)
    )
    rows = c.fetchall()
    conn.close()

    # If no predictions -> return an "empty" report with a professional message
    if not rows:
        df_out = pd.DataFrame([{"message": "No predictions yet for this account."}])
        csv_data = df_out.to_csv(index=False).encode("utf-8-sig")
        filename = f"DiabetesCare_{username}_history_EMPTY.csv"
    else:
        df_out = pd.DataFrame(
            rows,
            columns=["username", "type", "input_data", "prediction", "level", "prediction_datetime"]
        )
        csv_data = df_out.to_csv(index=False).encode("utf-8-sig")
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"DiabetesCare_{username}_history_{stamp}.csv"

    return Response(
        csv_data,
        mimetype="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        }
    )

# ---------------- FEEDBACK ----------------
@app.route("/feedback", methods=["GET", "POST"])
@login_required
def feedback():
    if request.method == "POST":
        msg = request.form.get("feedback")
        if msg:
            conn = get_conn()
            c = conn.cursor()
            c.execute("INSERT INTO feedback (username, message) VALUES (?, ?)",
                      (session["username"], msg))
            conn.commit()
            conn.close()
            # no success flash

    return render_template("feedback.html")

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.clear()
    # no flash
    return redirect(url_for("home"))

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)