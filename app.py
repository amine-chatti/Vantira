"""
Vantira — Flask Backend
========================
Serves the ML model, handles auth, stores assessments in SQLite,
and sends Gmail/SMTP emails on register + prediction.

Setup:
    pip install flask flask-cors joblib scikit-learn catboost lightgbm bcrypt

Configure email (edit below OR use env vars):
    export SMTP_USER="you@gmail.com"
    export SMTP_PASS="your-16-char-app-password"

Run:
    python app.py

Default admin: admin@vantira.com / admin123
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import sqlite3, json, os, secrets, warnings, smtplib
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import numpy as np

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DB_PATH    = "vantira.db"
MODEL_PATH = "model.joblib"
SECRET_LEN = 48
TOKEN_TTL  = timedelta(days=7)

# Gmail SMTP — set via env vars or edit defaults here
SMTP_HOST  = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT  = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER  = os.getenv("SMTP_USER", "your-gmail@gmail.com")   # <-- edit this
SMTP_PASS  = os.getenv("SMTP_PASS", "your-app-password")      # <-- edit this (Gmail App Password)
EMAIL_FROM = f"Vantira <{SMTP_USER}>"
SITE_URL   = os.getenv("SITE_URL",  "http://localhost:5000")

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app, resources={r"/api/*": {"origins": "*"}}, supports_credentials=True)

# ─────────────────────────────────────────────
# EMAIL
# ─────────────────────────────────────────────
def send_email(to: str, subject: str, html: str):
    """Send HTML email. Errors are logged, never raised — won't break the request."""
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"]    = EMAIL_FROM
        msg["To"]      = to
        msg.attach(MIMEText(html, "html"))
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=10) as s:
            s.ehlo()
            s.starttls()
            s.login(SMTP_USER, SMTP_PASS)
            s.sendmail(SMTP_USER, to, msg.as_string())
        print(f"[Vantira] ✉  Email sent → {to}")
    except Exception as e:
        print(f"[Vantira] ✉  Email FAILED → {to}: {e}")

BUNDLE_COLORS = {
    0:"#888",1:"#5DCAA5",2:"#c8f542",3:"#f5a623",4:"#e05f5f",
    5:"#8b8bf5",6:"#a8d8ea",7:"#ffcb77",8:"#ff6b6b",9:"#00d2ff"
}

def email_welcome(name: str) -> str:
    return f"""
<div style="font-family:'Helvetica Neue',Arial,sans-serif;max-width:560px;margin:0 auto">
  <div style="background:#0a0a0a;padding:28px 36px;border-radius:12px 12px 0 0">
    <h1 style="color:#f5f2eb;font-size:22px;margin:0;letter-spacing:-0.5px">Vantira</h1>
    <p style="color:#6b6b5e;font-size:12px;margin:4px 0 0">Smart Auto Insurance</p>
  </div>
  <div style="background:#fff;padding:36px;border-radius:0 0 12px 12px;border:1px solid #e8e3d8;border-top:none">
    <p style="color:#333;font-size:16px;margin:0 0 16px">Hi {name},</p>
    <p style="color:#555;font-size:15px;line-height:1.65;margin:0 0 24px">
      Welcome to Vantira. Your account is set up. Take the 4-minute assessment
      and get your personalized auto insurance bundle — matched by our ML model.
    </p>
    <a href="{SITE_URL}" style="display:inline-block;background:#0a0a0a;color:#c8f542;
       text-decoration:none;padding:13px 26px;border-radius:100px;font-size:14px;font-weight:700">
      Start my assessment →
    </a>
    <p style="color:#bbb;font-size:11px;margin:28px 0 0">© 2025 Vantira. All rights reserved.</p>
  </div>
</div>"""

def email_bundle(name: str, bundle_class: int, bundle_name: str,
                 confidence: float, features: list, description: str) -> str:
    color     = BUNDLE_COLORS.get(bundle_class, "#c8f542")
    conf_pct  = round(confidence * 100)
    feat_html = "".join(f"<li style='margin:7px 0;color:#555'>{f}</li>" for f in features)
    return f"""
<div style="font-family:'Helvetica Neue',Arial,sans-serif;max-width:560px;margin:0 auto">
  <div style="background:#0a0a0a;padding:28px 36px;border-radius:12px 12px 0 0">
    <h1 style="color:#f5f2eb;font-size:22px;margin:0;letter-spacing:-0.5px">Vantira</h1>
    <p style="color:#6b6b5e;font-size:12px;margin:4px 0 0">Your bundle recommendation</p>
  </div>
  <div style="background:#fff;padding:36px;border-radius:0 0 12px 12px;border:1px solid #e8e3d8;border-top:none">
    <p style="color:#333;font-size:16px;margin:0 0 16px">Hi {name},</p>
    <p style="color:#555;font-size:15px;line-height:1.65;margin:0 0 24px">
      Your personalized auto insurance recommendation is ready:
    </p>
    <div style="background:#0a0a0a;border-radius:14px;padding:28px;text-align:center;margin-bottom:28px">
      <p style="color:{color};font-size:11px;text-transform:uppercase;letter-spacing:2px;margin:0 0 8px;font-weight:600">
        Bundle {bundle_class} — Top Match
      </p>
      <h2 style="color:#f5f2eb;font-size:24px;margin:0 0 10px;letter-spacing:-0.5px">{bundle_name}</h2>
      <p style="color:#9a9a8e;font-size:13px;margin:0 0 16px;line-height:1.5">{description}</p>
      <div style="display:inline-block;background:rgba(200,245,66,0.12);border:1px solid rgba(200,245,66,0.3);
           border-radius:100px;padding:6px 18px">
        <span style="color:#c8f542;font-size:13px;font-weight:700">Model confidence: {conf_pct}%</span>
      </div>
    </div>
    <h3 style="color:#111;font-size:12px;text-transform:uppercase;letter-spacing:1px;margin:0 0 10px">What's included</h3>
    <ul style="margin:0 0 28px;padding-left:18px">{feat_html}</ul>
    <a href="{SITE_URL}" style="display:inline-block;background:#0a0a0a;color:#c8f542;
       text-decoration:none;padding:13px 26px;border-radius:100px;font-size:14px;font-weight:700">
      View full recommendation →
    </a>
    <p style="color:#bbb;font-size:11px;margin:28px 0 0;line-height:1.6">
      This is a model-based recommendation and not a binding insurance contract.
      Contact a licensed agent to activate coverage.<br>© 2025 Vantira.
    </p>
  </div>
</div>"""

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
import joblib
try:
    model = joblib.load(MODEL_PATH)
    FEATURE_NAMES = list(model.feature_names_in_)
    MODEL_CLASSES = list(model.classes_)
    print(f"[Vantira] Model loaded — {len(FEATURE_NAMES)} features, classes: {MODEL_CLASSES}")
except Exception as e:
    model = None
    FEATURE_NAMES = []
    MODEL_CLASSES = []
    print(f"[Vantira] WARNING: model not loaded — {e}")

# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def init_db():
    with get_db() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            email       TEXT    UNIQUE NOT NULL,
            password    TEXT    NOT NULL,
            name        TEXT    NOT NULL,
            role        TEXT    NOT NULL DEFAULT 'user',
            created_at  TEXT    NOT NULL DEFAULT (datetime('now')),
            last_login  TEXT
        );
        CREATE TABLE IF NOT EXISTS assessments (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER REFERENCES users(id) ON DELETE SET NULL,
            income          INTEGER, employment TEXT,
            adult_dep INTEGER, child_dep INTEGER, infant_dep INTEGER,
            region TEXT, channel TEXT, vehicles INTEGER, payment TEXT,
            deductible TEXT, riders INTEGER, grace INTEGER,
            claims INTEGER, clean_years INTEGER, pol_dur INTEGER,
            cancelled INTEGER, broker_type TEXT, month TEXT,
            predicted_bundle INTEGER, confidence REAL, probabilities TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')), ip_address TEXT
        );
        CREATE TABLE IF NOT EXISTS sessions (
            token       TEXT PRIMARY KEY,
            user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires_at  TEXT NOT NULL,
            created_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );
        """)
        try:
            import bcrypt
            admin_pw = bcrypt.hashpw(b"admin123", bcrypt.gensalt(12)).decode()
        except ImportError:
            import hashlib
            admin_pw = "sha256:" + hashlib.sha256(b"admin123").hexdigest()
        db.execute(
            "INSERT OR IGNORE INTO users (email, password, name, role) VALUES (?,?,?,?)",
            ("admin@vantira.com", admin_pw, "Admin", "admin")
        )
        db.commit()
    print("[Vantira] Database ready")

# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────
REGION_ENC     = {"Northeast":1,"Southeast":2,"Midwest":3,"Southwest":4,"West":5,"Northwest":6}
REGION_TARGET  = {"Northeast":2.8,"Southeast":2.3,"Midwest":2.5,"Southwest":2.6,"West":3.1,"Northwest":2.7}
BROKER_AVG     = {"National_Corporate":2.8,"Independent":2.4}
BROKER_CANCEL  = {"National_Corporate":0.04,"Independent":0.08}
BROKER_COUNT   = {"National_Corporate":120,"Independent":35}
BROKER_BIN     = {"National_Corporate":1,"Independent":0}
DEDUCTIBLE_NUM = {"Tier_4_Zero_Ded":4,"Tier_3_Low_Ded":3,"Tier_2_Mid_Ded":2,"Tier_1_High_Ded":1}
MONTH_NUM      = {"January":1,"February":2,"March":3,"April":4,"May":5,"June":6,
                  "July":7,"August":8,"September":9,"October":10,"November":11,"December":12}

def build_features(d: dict) -> np.ndarray:
    income      = int(d.get("income", 55000))
    adult_dep   = int(d.get("adult_dep", 0))
    child_dep   = int(d.get("child_dep", 0))
    infant_dep  = int(d.get("infant_dep", 0))
    total_dep   = adult_dep + child_dep + infant_dep
    claims      = int(d.get("claims", 0))
    clean_years = int(d.get("clean_years", 0))
    pol_dur     = int(d.get("pol_dur", 12))
    riders      = int(d.get("riders", 0))
    grace       = int(d.get("grace", 0))
    vehicles    = int(d.get("vehicles", 1))
    cancelled   = int(d.get("cancelled", 0))
    region      = d.get("region", "Midwest")
    channel     = d.get("channel", "Online")
    payment     = d.get("payment", "Monthly")
    employment  = d.get("employment", "Employed")
    deductible  = d.get("deductible", "Tier_2_Mid_Ded")
    broker_type = d.get("broker_type", "National_Corporate")
    month       = d.get("month", "January")

    claim_rate         = claims / max(pol_dur + 1, 1)
    is_high_risk       = 1 if (claims > 0 and clean_years == 0) else 0
    income_per_dep     = income / max(total_dep + 1, 1)
    complexity         = riders + grace + vehicles
    broker_reliability = 1.0 - BROKER_CANCEL.get(broker_type, 0.06)

    ch = channel.lower().replace(" ","").replace("/","").replace("-","")
    acq = {
        "Acq_Affiliate_Group":   1 if any(x in ch for x in ["affiliate","referral","friend"]) else 0,
        "Acq_Aggregator_Site":   1 if "aggregator" in ch else 0,
        "Acq_Corporate_Partner": 1 if any(x in ch for x in ["employer","corporate"]) else 0,
        "Acq_Direct_Website":    1 if any(x in ch for x in ["online","direct","web"]) else 0,
        "Acq_Local_Broker":      1 if any(x in ch for x in ["broker","agent"]) else 0,
        "Acq_Unknown":           0,
    }
    if sum(acq.values()) == 0:
        acq["Acq_Unknown"] = 1

    pay = {
        "Pay_Annual_Upfront":    1 if "annual" in payment.lower() else 0,
        "Pay_Monthly_EFT":       1 if "monthly" in payment.lower() else 0,
        "Pay_Quarterly_Invoice": 1 if "quarterly" in payment.lower() else 0,
    }

    emp_map = {"Employed":"Emp_Employed_FullTime","Self_Employed":"Emp_Self_Employed",
               "Contractor":"Emp_Contractor","Unemployed":"Emp_Unemployed",
               "Retired":"Emp_Employed_FullTime","Student":"Emp_Unemployed"}
    emp_key = emp_map.get(employment, "Emp_Employed_FullTime")
    emp = {
        "Emp_Contractor":        1 if emp_key == "Emp_Contractor" else 0,
        "Emp_Employed_FullTime": 1 if emp_key == "Emp_Employed_FullTime" else 0,
        "Emp_Self_Employed":     1 if emp_key == "Emp_Self_Employed" else 0,
        "Emp_Unemployed":        1 if emp_key == "Emp_Unemployed" else 0,
    }

    row = {
        "Policy_Cancelled_Post_Purchase":  cancelled,
        "Policy_Start_Year":               2025,
        "Grace_Period_Extensions":         grace,
        "Previous_Policy_Duration_Months": pol_dur,
        "Adult_Dependents":                adult_dep,
        "Child_Dependents":                child_dep,
        "Infant_Dependents":               infant_dep,
        "Existing_Policyholder":           0,
        "Previous_Claims_Filed":           claims,
        "Years_Without_Claims":            clean_years,
        "Underwriting_Processing_Days":    3,
        "Vehicles_on_Policy":              vehicles,
        "Custom_Riders_Requested":         riders,
        "Estimated_Annual_Income":         income,
        "Broker_Policy_Count":             BROKER_COUNT.get(broker_type, 50),
        "Region_Code_Enc":                 REGION_ENC.get(region, 3),
        "Broker_Agency_Type_Bin":          BROKER_BIN.get(broker_type, 0),
        "Deductible_Tier_Num":             DEDUCTIBLE_NUM.get(deductible, 2),
        **acq, **pay, **emp,
        "Policy_Start_Month_Num":          MONTH_NUM.get(month, 1),
        "Total_Dependents":                total_dep,
        "Income_Per_Dependent":            income_per_dep,
        "Claim_Rate":                      claim_rate,
        "Is_High_Risk":                    is_high_risk,
        "Is_Unknown_Broker":               0,
        "Broker_Reliability":              broker_reliability,
        "Policy_Complexity":               complexity,
        "Region_Target_Enc":               REGION_TARGET.get(region, 2.5),
        "Broker_Avg_Bundle":               BROKER_AVG.get(broker_type, 2.5),
        "Broker_Cancel_Rate":              BROKER_CANCEL.get(broker_type, 0.06),
    }
    return np.array([[row[f] for f in FEATURE_NAMES]])

# ─────────────────────────────────────────────
# BUNDLE METADATA
# ─────────────────────────────────────────────
BUNDLE_INFO = {
    0: {"name":"Basic Liability",          "desc":"State minimum — liability only, no collision."},
    1: {"name":"Liability Plus Collision",  "desc":"Liability + basic collision. Low premium, solid foundation."},
    2: {"name":"Comprehensive Standard",   "desc":"Comprehensive + collision + uninsured motorist protection."},
    3: {"name":"Full Coverage Pro",        "desc":"Full coverage + GAP + roadside + rental car reimbursement."},
    4: {"name":"Elite Full Coverage",      "desc":"Elite zero-deductible with all riders and maximum protection."},
    5: {"name":"Premium Liability",        "desc":"Enhanced liability limits with additional umbrella coverage."},
    6: {"name":"Commercial Lite",          "desc":"Multi-vehicle commercial-grade bundle for fleet owners."},
    7: {"name":"High-Value Asset",         "desc":"Specialized coverage for high-value vehicles and collectibles."},
    8: {"name":"Ultra Comprehensive",      "desc":"Institutional-grade coverage — maximum limits on all categories."},
    9: {"name":"Custom Enterprise",        "desc":"Fully custom enterprise bundle tailored to complex needs."},
}
BUNDLE_FEATURES = {
    0: ["Bodily injury liability","Property damage liability","Legal defense coverage"],
    1: ["Bodily injury liability","Basic collision","Property damage","Emergency roadside"],
    2: ["Comprehensive damage","Full collision","Uninsured motorist","Medical payments","Rental car"],
    3: ["Full coverage","GAP protection","24/7 roadside","Rental reimbursement","Glass coverage"],
    4: ["Zero deductible","All riders included","Elite roadside","New car replacement","Concierge claims"],
    5: ["Enhanced liability","Umbrella extension","Legal protection","Injury coverage"],
    6: ["Fleet liability","Commercial collision","Business interruption","Multi-vehicle discount"],
    7: ["Agreed value coverage","Specialty repairs","Restoration coverage","Storage protection"],
    8: ["Maximum limits","All-risk comprehensive","Zero deductible","International coverage","Priority claims"],
    9: ["Custom riders","Negotiated limits","Dedicated adjuster","White-glove service"],
}

# ─────────────────────────────────────────────
# AUTH HELPERS
# ─────────────────────────────────────────────
def hash_password(pw: str) -> str:
    try:
        import bcrypt
        return bcrypt.hashpw(pw.encode(), bcrypt.gensalt(12)).decode()
    except ImportError:
        import hashlib
        return "sha256:" + hashlib.sha256(pw.encode()).hexdigest()

def check_password(pw: str, hashed: str) -> bool:
    try:
        if hashed.startswith("sha256:"):
            import hashlib
            return hashed == "sha256:" + hashlib.sha256(pw.encode()).hexdigest()
        import bcrypt
        return bcrypt.checkpw(pw.encode(), hashed.encode())
    except Exception:
        import hashlib
        return hashed == "sha256:" + hashlib.sha256(pw.encode()).hexdigest()

def create_session(user_id: int) -> str:
    token   = secrets.token_urlsafe(SECRET_LEN)
    expires = (datetime.utcnow() + TOKEN_TTL).isoformat()
    with get_db() as db:
        db.execute("INSERT INTO sessions (token, user_id, expires_at) VALUES (?,?,?)", (token, user_id, expires))
        db.execute("UPDATE users SET last_login=datetime('now') WHERE id=?", (user_id,))
        db.commit()
    return token

def get_current_user(req):
    token = req.headers.get("Authorization", "").replace("Bearer ", "").strip()
    if not token:
        return None
    with get_db() as db:
        row = db.execute(
            "SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token=? AND s.expires_at>datetime('now')",
            (token,)
        ).fetchone()
    return dict(row) if row else None

def require_auth(fn):
    from functools import wraps
    @wraps(fn)
    def wrapper(*a, **kw):
        user = get_current_user(request)
        if not user:
            return jsonify({"error": "Unauthorized"}), 401
        return fn(user, *a, **kw)
    return wrapper

def require_admin(fn):
    from functools import wraps
    @wraps(fn)
    def wrapper(*a, **kw):
        user = get_current_user(request)
        if not user:
            return jsonify({"error": "Unauthorized"}), 401
        if user["role"] != "admin":
            return jsonify({"error": "Forbidden"}), 403
        return fn(user, *a, **kw)
    return wrapper

# ─────────────────────────────────────────────
# ROUTES — PREDICTION
# ─────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded. Place model.joblib next to app.py."}), 503

    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No data provided"}), 400

    try:
        X          = build_features(data)
        pred_class = int(model.predict(X)[0])
        probas     = model.predict_proba(X)[0]
        conf       = float(probas[MODEL_CLASSES.index(pred_class)])

        top = {
            "class":       pred_class,
            "name":        BUNDLE_INFO[pred_class]["name"],
            "confidence":  round(conf, 4),
            "description": BUNDLE_INFO[pred_class]["desc"],
            "features":    BUNDLE_FEATURES[pred_class],
        }

        sorted_cls = sorted(
            [(MODEL_CLASSES[i], float(p)) for i, p in enumerate(probas) if MODEL_CLASSES[i] != pred_class],
            key=lambda x: -x[1]
        )
        alternatives = [{
            "class":       int(cls),
            "name":        BUNDLE_INFO[int(cls)]["name"],
            "confidence":  round(prob, 4),
            "description": BUNDLE_INFO[int(cls)]["desc"],
            "features":    BUNDLE_FEATURES[int(cls)][:3],
        } for cls, prob in sorted_cls[:2]]

        income   = data.get("income", 55000)
        claims   = data.get("claims", 0)
        vehicles = data.get("vehicles", 1)
        insight  = (
            f"Profile: ${income:,} income, {claims} prior claim(s), {vehicles} vehicle(s) — "
            f"model confidence {round(conf*100)}% for Bundle {pred_class}."
        )

        result = {
            "top":              top,
            "alternatives":     alternatives,
            "profile_insight":  insight,
            "all_probabilities":{str(MODEL_CLASSES[i]): round(float(p), 4) for i, p in enumerate(probas)},
        }

        # Save to DB & send email if logged in
        user     = get_current_user(request)
        ip       = request.remote_addr
        prob_json = json.dumps(result["all_probabilities"])

        with get_db() as db:
            db.execute("""
                INSERT INTO assessments
                (user_id, income, employment, adult_dep, child_dep, infant_dep,
                 region, channel, vehicles, payment, deductible, riders, grace,
                 claims, clean_years, pol_dur, cancelled, broker_type, month,
                 predicted_bundle, confidence, probabilities, ip_address)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                user["id"] if user else None,
                data.get("income"), data.get("employment"),
                data.get("adult_dep"), data.get("child_dep"), data.get("infant_dep"),
                data.get("region"), data.get("channel"), data.get("vehicles"),
                data.get("payment"), data.get("deductible"), data.get("riders"),
                data.get("grace"), data.get("claims"), data.get("clean_years"),
                data.get("pol_dur"), data.get("cancelled"), data.get("broker_type"),
                data.get("month"), pred_class, conf, prob_json, ip
            ))
            db.commit()

        if user:
            send_email(
                user["email"],
                f"Your Vantira Bundle: {top['name']}",
                email_bundle(
                    user["name"], pred_class, top["name"],
                    conf, top["features"], top["description"]
                )
            )

        return jsonify(result)

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ─────────────────────────────────────────────
# ROUTES — AUTH
# ─────────────────────────────────────────────
@app.route("/api/auth/register", methods=["POST"])
def register():
    data     = request.get_json(force=True)
    email    = (data.get("email") or "").strip().lower()
    password = (data.get("password") or "")
    name     = (data.get("name") or "").strip()

    if not email or not password or not name:
        return jsonify({"error": "Email, name and password are required"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400

    hashed = hash_password(password)
    try:
        with get_db() as db:
            cur     = db.execute("INSERT INTO users (email, password, name) VALUES (?,?,?)", (email, hashed, name))
            user_id = cur.lastrowid
            db.commit()
        token = create_session(user_id)
        send_email(email, "Welcome to Vantira", email_welcome(name))
        return jsonify({"token": token, "user": {"id": user_id, "email": email, "name": name, "role": "user"}}), 201
    except sqlite3.IntegrityError:
        return jsonify({"error": "Email already registered"}), 409

@app.route("/api/auth/login", methods=["POST"])
def login():
    data     = request.get_json(force=True)
    email    = (data.get("email") or "").strip().lower()
    password = (data.get("password") or "")

    with get_db() as db:
        row = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()

    if not row or not check_password(password, row["password"]):
        return jsonify({"error": "Invalid email or password"}), 401

    user  = dict(row)
    token = create_session(user["id"])
    return jsonify({"token": token, "user": {"id": user["id"], "email": user["email"], "name": user["name"], "role": user["role"]}})

@app.route("/api/auth/logout", methods=["POST"])
def logout():
    token = request.headers.get("Authorization", "").replace("Bearer ", "").strip()
    if token:
        with get_db() as db:
            db.execute("DELETE FROM sessions WHERE token=?", (token,))
            db.commit()
    return jsonify({"ok": True})

@app.route("/api/auth/me", methods=["GET"])
@require_auth
def me(user):
    with get_db() as db:
        assessments = db.execute(
            "SELECT id, predicted_bundle, confidence, created_at FROM assessments WHERE user_id=? ORDER BY created_at DESC LIMIT 10",
            (user["id"],)
        ).fetchall()
    return jsonify({
        "user":        {"id": user["id"], "email": user["email"], "name": user["name"], "role": user["role"]},
        "assessments": [dict(a) for a in assessments]
    })

# ─────────────────────────────────────────────
# ROUTES — ADMIN
# ─────────────────────────────────────────────
@app.route("/api/admin/stats", methods=["GET"])
@require_admin
def admin_stats(admin):
    with get_db() as db:
        total_users       = db.execute("SELECT COUNT(*) FROM users WHERE role='user'").fetchone()[0]
        total_assessments = db.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
        today_assessments = db.execute("SELECT COUNT(*) FROM assessments WHERE date(created_at)=date('now')").fetchone()[0]
        bundle_dist       = db.execute("SELECT predicted_bundle, COUNT(*) as cnt FROM assessments WHERE predicted_bundle IS NOT NULL GROUP BY predicted_bundle ORDER BY predicted_bundle").fetchall()
        recent            = db.execute("""
            SELECT a.id, a.predicted_bundle, a.confidence, a.created_at,
                   u.name as user_name, u.email as user_email
            FROM assessments a LEFT JOIN users u ON u.id=a.user_id
            ORDER BY a.created_at DESC LIMIT 20""").fetchall()
        avg_conf          = db.execute("SELECT AVG(confidence) FROM assessments WHERE confidence IS NOT NULL").fetchone()[0]

    return jsonify({
        "total_users":        total_users,
        "total_assessments":  total_assessments,
        "today_assessments":  today_assessments,
        "avg_confidence":     round(float(avg_conf or 0), 4),
        "bundle_distribution":[dict(r) for r in bundle_dist],
        "recent_assessments": [dict(r) for r in recent],
    })

@app.route("/api/admin/users", methods=["GET"])
@require_admin
def admin_users(admin):
    with get_db() as db:
        rows = db.execute("""
            SELECT u.id, u.email, u.name, u.role, u.created_at, u.last_login,
                   COUNT(a.id) as assessment_count
            FROM users u LEFT JOIN assessments a ON a.user_id=u.id
            GROUP BY u.id ORDER BY u.created_at DESC""").fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/admin/assessments", methods=["GET"])
@require_admin
def admin_assessments(admin):
    page = int(request.args.get("page", 1))
    per  = 50
    with get_db() as db:
        rows  = db.execute("""
            SELECT a.*, u.name as user_name, u.email as user_email
            FROM assessments a LEFT JOIN users u ON u.id=a.user_id
            ORDER BY a.created_at DESC LIMIT ? OFFSET ?""",
            (per, (page - 1) * per)).fetchall()
        total = db.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
    return jsonify({"assessments": [dict(r) for r in rows], "total": total, "page": page})

@app.route("/api/admin/users/<int:uid>", methods=["DELETE"])
@require_admin
def admin_delete_user(admin, uid):
    if uid == admin["id"]:
        return jsonify({"error": "Cannot delete yourself"}), 400
    with get_db() as db:
        db.execute("DELETE FROM users WHERE id=?", (uid,))
        db.commit()
    return jsonify({"ok": True})

# Serve frontend files if present
@app.route("/")
def index():
    for path in ["static/Vantira.html", "static/index.html", "Vantira.html"]:
        if os.path.exists(path):
            return app.send_static_file(path.split("/")[-1]) if "static" in path else open(path).read()
    return "<h2>Vantira backend running. Place Vantira.html in a static/ folder.</h2>", 200

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    print("[Vantira] Starting on http://localhost:5000")
    print("[Vantira] Default admin: admin@vantira.com / admin123")
    print(f"[Vantira] Email: {SMTP_USER}")
    app.run(debug=True, port=5000)
