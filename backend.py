"""
CoverIQ — Flask Backend
========================
Serves the ML model, handles auth, stores assessments in SQLite.

Install deps:
    pip install flask flask-cors joblib scikit-learn catboost lightgbm bcrypt

Run:
    python app.py

Endpoints:
    POST /api/predict          — run model prediction (no auth required)
    POST /api/auth/register    — create user account
    POST /api/auth/login       — login, returns session token
    POST /api/auth/logout      — invalidate token
    GET  /api/auth/me          — get current user (requires token header)
    GET  /api/admin/stats      — dashboard stats (admin only)
    GET  /api/admin/users      — all users (admin only)
    GET  /api/admin/assessments — all assessments (admin only)
    DELETE /api/admin/users/<id> — delete user (admin only)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import sqlite3, json, os, secrets, warnings
from datetime import datetime, timedelta
import numpy as np

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DB_PATH    = "vantira.db"
MODEL_PATH = "model.joblib"   # copy model.joblib next to app.py
SECRET_LEN = 48
TOKEN_TTL  = timedelta(days=7)

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}}, supports_credentials=True)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
import joblib
try:
    model = joblib.load(MODEL_PATH)
    FEATURE_NAMES = list(model.feature_names_in_)
    MODEL_CLASSES = list(model.classes_)
    print(f"[CoverIQ] Model loaded — {len(FEATURE_NAMES)} features, classes: {MODEL_CLASSES}")
except Exception as e:
    model = None
    FEATURE_NAMES = []
    MODEL_CLASSES = []
    print(f"[CoverIQ] WARNING: model not loaded — {e}")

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
            income          INTEGER,
            employment      TEXT,
            adult_dep       INTEGER,
            child_dep       INTEGER,
            infant_dep      INTEGER,
            region          TEXT,
            channel         TEXT,
            vehicles        INTEGER,
            payment         TEXT,
            deductible      TEXT,
            riders          INTEGER,
            grace           INTEGER,
            claims          INTEGER,
            clean_years     INTEGER,
            pol_dur         INTEGER,
            cancelled       INTEGER,
            broker_type     TEXT,
            month           TEXT,
            predicted_bundle INTEGER,
            confidence      REAL,
            probabilities   TEXT,
            created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
            ip_address      TEXT
        );

        CREATE TABLE IF NOT EXISTS sessions (
            token       TEXT PRIMARY KEY,
            user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires_at  TEXT NOT NULL,
            created_at  TEXT NOT NULL DEFAULT (datetime('now'))
        );
        """)
        # Create default admin if not exists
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
    print("[CoverIQ] Database ready")

# ─────────────────────────────────────────────
# FEATURE ENGINEERING  (mirrors the quiz inputs → model features)
# ─────────────────────────────────────────────
REGION_ENC = {
    "Northeast": 1, "Southeast": 2, "Midwest": 3,
    "Southwest": 4, "West": 5, "Northwest": 6,
}
REGION_TARGET = {
    "Northeast": 2.8, "Southeast": 2.3, "Midwest": 2.5,
    "Southwest": 2.6, "West": 3.1, "Northwest": 2.7,
}
BROKER_AVG   = {"National_Corporate": 2.8, "Independent": 2.4}
BROKER_CANCEL = {"National_Corporate": 0.04, "Independent": 0.08}
BROKER_COUNT  = {"National_Corporate": 120, "Independent": 35}
BROKER_BIN    = {"National_Corporate": 1, "Independent": 0}
DEDUCTIBLE_NUM = {
    "Tier_4_Zero_Ded": 4, "Tier_3_Low_Ded": 3,
    "Tier_2_Mid_Ded": 2, "Tier_1_High_Ded": 1,
}
MONTH_NUM = {
    "January":1,"February":2,"March":3,"April":4,"May":5,"June":6,
    "July":7,"August":8,"September":9,"October":10,"November":11,"December":12
}

def build_features(d: dict) -> np.ndarray:
    """Convert quiz dict → numpy array in model feature order."""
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

    claim_rate      = claims / max(pol_dur + 1, 1)
    is_high_risk    = 1 if (claims > 0 and clean_years == 0) else 0
    income_per_dep  = income / max(total_dep + 1, 1)
    complexity      = riders + grace + vehicles
    is_unknown_broker = 0
    broker_reliability = 1.0 - BROKER_CANCEL.get(broker_type, 0.06)

    # One-hot: acquisition channel
    ch = channel.lower().replace(" ", "").replace("/", "").replace("-", "")
    acq = {
        "Acq_Affiliate_Group":  1 if "affiliate" in ch or "referral" in ch or "friend" in ch else 0,
        "Acq_Aggregator_Site":  1 if "aggregator" in ch else 0,
        "Acq_Corporate_Partner":1 if "employer" in ch or "corporate" in ch else 0,
        "Acq_Direct_Website":   1 if "online" in ch or "direct" in ch or "web" in ch else 0,
        "Acq_Local_Broker":     1 if "broker" in ch or "agent" in ch else 0,
        "Acq_Unknown":          0,
    }
    # ensure exactly one hot
    if sum(acq.values()) == 0:
        acq["Acq_Unknown"] = 1

    # One-hot: payment
    pay = {
        "Pay_Annual_Upfront":    1 if "annual" in payment.lower() else 0,
        "Pay_Monthly_EFT":       1 if "monthly" in payment.lower() else 0,
        "Pay_Quarterly_Invoice": 1 if "quarterly" in payment.lower() else 0,
    }

    # One-hot: employment
    emp_map = {
        "Employed": "Emp_Employed_FullTime",
        "Self_Employed": "Emp_Self_Employed",
        "Contractor": "Emp_Contractor",
        "Unemployed": "Emp_Unemployed",
        "Retired": "Emp_Employed_FullTime",  # fallback
        "Student": "Emp_Unemployed",
    }
    emp_key = emp_map.get(employment, "Emp_Employed_FullTime")
    emp = {
        "Emp_Contractor":      1 if emp_key == "Emp_Contractor" else 0,
        "Emp_Employed_FullTime":1 if emp_key == "Emp_Employed_FullTime" else 0,
        "Emp_Self_Employed":   1 if emp_key == "Emp_Self_Employed" else 0,
        "Emp_Unemployed":      1 if emp_key == "Emp_Unemployed" else 0,
    }

    row = {
        "Policy_Cancelled_Post_Purchase": cancelled,
        "Policy_Start_Year":              2024,
        "Grace_Period_Extensions":        grace,
        "Previous_Policy_Duration_Months":pol_dur,
        "Adult_Dependents":               adult_dep,
        "Child_Dependents":               child_dep,
        "Infant_Dependents":              infant_dep,
        "Existing_Policyholder":          0,
        "Previous_Claims_Filed":          claims,
        "Years_Without_Claims":           clean_years,
        "Underwriting_Processing_Days":   3,
        "Vehicles_on_Policy":             vehicles,
        "Custom_Riders_Requested":        riders,
        "Estimated_Annual_Income":        income,
        "Broker_Policy_Count":            BROKER_COUNT.get(broker_type, 50),
        "Region_Code_Enc":                REGION_ENC.get(region, 3),
        "Broker_Agency_Type_Bin":         BROKER_BIN.get(broker_type, 0),
        "Deductible_Tier_Num":            DEDUCTIBLE_NUM.get(deductible, 2),
        **acq,
        **pay,
        **emp,
        "Policy_Start_Month_Num":         MONTH_NUM.get(month, 1),
        "Total_Dependents":               total_dep,
        "Income_Per_Dependent":           income_per_dep,
        "Claim_Rate":                     claim_rate,
        "Is_High_Risk":                   is_high_risk,
        "Is_Unknown_Broker":              is_unknown_broker,
        "Broker_Reliability":             broker_reliability,
        "Policy_Complexity":              complexity,
        "Region_Target_Enc":              REGION_TARGET.get(region, 2.5),
        "Broker_Avg_Bundle":              BROKER_AVG.get(broker_type, 2.5),
        "Broker_Cancel_Rate":             BROKER_CANCEL.get(broker_type, 0.06),
    }

    return np.array([[row[f] for f in FEATURE_NAMES]])

# ─────────────────────────────────────────────
# BUNDLE METADATA (model has classes 0-9)
# ─────────────────────────────────────────────
BUNDLE_INFO = {
    0: {"name": "Basic Liability",         "desc": "State minimum — liability only, no collision coverage."},
    1: {"name": "Liability Plus Collision", "desc": "Liability + basic collision. Low premium, solid foundation."},
    2: {"name": "Comprehensive Standard",  "desc": "Comprehensive + collision + uninsured motorist protection."},
    3: {"name": "Full Coverage Pro",       "desc": "Full coverage + GAP + roadside + rental car reimbursement."},
    4: {"name": "Elite Full Coverage",     "desc": "Elite zero-deductible with all riders and maximum protection."},
    5: {"name": "Premium Liability",       "desc": "Enhanced liability limits with additional liability umbrella."},
    6: {"name": "Commercial Lite",         "desc": "Multi-vehicle commercial-grade bundle for fleet owners."},
    7: {"name": "High-Value Asset",        "desc": "Specialized coverage for high-value vehicles and collectibles."},
    8: {"name": "Ultra Comprehensive",     "desc": "Institutional-grade coverage — maximum limits on all categories."},
    9: {"name": "Custom Enterprise",       "desc": "Fully custom enterprise bundle tailored to complex needs."},
}
BUNDLE_FEATURES = {
    0: ["Bodily injury liability", "Property damage liability", "Legal defense coverage"],
    1: ["Bodily injury liability", "Basic collision", "Property damage", "Emergency roadside"],
    2: ["Comprehensive damage", "Full collision", "Uninsured motorist", "Medical payments", "Rental car"],
    3: ["Full coverage", "GAP protection", "24/7 roadside", "Rental reimbursement", "Glass coverage"],
    4: ["Zero deductible", "All riders included", "Elite roadside", "New car replacement", "Concierge claims"],
    5: ["Enhanced liability", "Umbrella extension", "Legal protection", "Injury coverage"],
    6: ["Fleet liability", "Commercial collision", "Business interruption", "Multi-vehicle discount"],
    7: ["Agreed value coverage", "Specialty repairs", "Restoration coverage", "Storage protection"],
    8: ["Maximum limits", "All-risk comprehensive", "Zero deductible", "International coverage", "Priority claims"],
    9: ["Custom riders", "Negotiated limits", "Dedicated adjuster", "White-glove service"],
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
        import bcrypt
        if hashed.startswith("sha256:"):
            import hashlib
            return hashed == "sha256:" + hashlib.sha256(pw.encode()).hexdigest()
        return bcrypt.checkpw(pw.encode(), hashed.encode())
    except Exception:
        import hashlib
        return hashed == "sha256:" + hashlib.sha256(pw.encode()).hexdigest()

def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(SECRET_LEN)
    expires = (datetime.utcnow() + TOKEN_TTL).isoformat()
    with get_db() as db:
        db.execute(
            "INSERT INTO sessions (token, user_id, expires_at) VALUES (?,?,?)",
            (token, user_id, expires)
        )
        db.execute("UPDATE users SET last_login=datetime('now') WHERE id=?", (user_id,))
        db.commit()
    return token

def get_current_user(req):
    token = req.headers.get("Authorization", "").replace("Bearer ", "").strip()
    if not token:
        return None
    with get_db() as db:
        row = db.execute(
            """SELECT u.* FROM sessions s
               JOIN users u ON u.id = s.user_id
               WHERE s.token=? AND s.expires_at > datetime('now')""",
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
        return jsonify({"error": "Model not available"}), 503

    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No data provided"}), 400

    try:
        X = build_features(data)
        pred_class = int(model.predict(X)[0])
        probas     = model.predict_proba(X)[0]
        conf       = float(probas[MODEL_CLASSES.index(pred_class)])

        # Top bundle
        top = {
            "class":       pred_class,
            "name":        BUNDLE_INFO[pred_class]["name"],
            "confidence":  round(conf, 4),
            "description": BUNDLE_INFO[pred_class]["desc"],
            "features":    BUNDLE_FEATURES[pred_class],
        }

        # Alternatives: top 2 other classes by probability
        sorted_classes = sorted(
            [(MODEL_CLASSES[i], float(p)) for i, p in enumerate(probas) if MODEL_CLASSES[i] != pred_class],
            key=lambda x: -x[1]
        )
        alternatives = []
        for cls, prob in sorted_classes[:2]:
            alternatives.append({
                "class":       int(cls),
                "name":        BUNDLE_INFO[int(cls)]["name"],
                "confidence":  round(prob, 4),
                "description": BUNDLE_INFO[int(cls)]["desc"],
                "features":    BUNDLE_FEATURES[int(cls)][:3],
            })

        # Profile insight
        income = data.get("income", 55000)
        claims = data.get("claims", 0)
        vehicles = data.get("vehicles", 1)
        insight = (
            f"Profile shows ${income:,} annual income with {claims} prior claim(s) "
            f"and {vehicles} vehicle(s) — model confidence {round(conf*100)}% for Bundle {pred_class}."
        )

        result = {
            "top":             top,
            "alternatives":    alternatives,
            "profile_insight": insight,
            "all_probabilities": {str(MODEL_CLASSES[i]): round(float(p), 4) for i, p in enumerate(probas)},
        }

        # Persist to DB (optional — attach user if logged in)
        user = get_current_user(request)
        ip   = request.remote_addr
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
                data.get("region"), data.get("channel"),
                data.get("vehicles"), data.get("payment"), data.get("deductible"),
                data.get("riders"), data.get("grace"), data.get("claims"),
                data.get("clean_years"), data.get("pol_dur"), data.get("cancelled"),
                data.get("broker_type"), data.get("month"),
                pred_class, conf, prob_json, ip
            ))
            db.commit()

        return jsonify(result)

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ─────────────────────────────────────────────
# ROUTES — AUTH
# ─────────────────────────────────────────────
@app.route("/api/auth/register", methods=["POST"])
def register():
    data = request.get_json(force=True)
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
            cur = db.execute(
                "INSERT INTO users (email, password, name) VALUES (?,?,?)",
                (email, hashed, name)
            )
            user_id = cur.lastrowid
            db.commit()
        token = create_session(user_id)
        return jsonify({"token": token, "user": {"id": user_id, "email": email, "name": name, "role": "user"}}), 201
    except sqlite3.IntegrityError:
        return jsonify({"error": "Email already registered"}), 409

@app.route("/api/auth/login", methods=["POST"])
def login():
    data = request.get_json(force=True)
    email    = (data.get("email") or "").strip().lower()
    password = (data.get("password") or "")

    with get_db() as db:
        row = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()

    if not row or not check_password(password, row["password"]):
        return jsonify({"error": "Invalid email or password"}), 401

    user = dict(row)
    token = create_session(user["id"])
    return jsonify({
        "token": token,
        "user": {"id": user["id"], "email": user["email"], "name": user["name"], "role": user["role"]}
    })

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
        "user": {"id": user["id"], "email": user["email"], "name": user["name"], "role": user["role"]},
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
        today_assessments = db.execute(
            "SELECT COUNT(*) FROM assessments WHERE date(created_at)=date('now')"
        ).fetchone()[0]
        bundle_dist = db.execute(
            "SELECT predicted_bundle, COUNT(*) as cnt FROM assessments WHERE predicted_bundle IS NOT NULL GROUP BY predicted_bundle ORDER BY predicted_bundle"
        ).fetchall()
        recent = db.execute(
            """SELECT a.id, a.predicted_bundle, a.confidence, a.created_at,
                      u.name as user_name, u.email as user_email
               FROM assessments a LEFT JOIN users u ON u.id=a.user_id
               ORDER BY a.created_at DESC LIMIT 20"""
        ).fetchall()
        avg_conf = db.execute("SELECT AVG(confidence) FROM assessments WHERE confidence IS NOT NULL").fetchone()[0]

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
        rows = db.execute(
            """SELECT u.id, u.email, u.name, u.role, u.created_at, u.last_login,
                      COUNT(a.id) as assessment_count
               FROM users u LEFT JOIN assessments a ON a.user_id=u.id
               GROUP BY u.id ORDER BY u.created_at DESC"""
        ).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/admin/assessments", methods=["GET"])
@require_admin
def admin_assessments(admin):
    page = int(request.args.get("page", 1))
    per  = 50
    with get_db() as db:
        rows = db.execute(
            """SELECT a.*, u.name as user_name, u.email as user_email
               FROM assessments a LEFT JOIN users u ON u.id=a.user_id
               ORDER BY a.created_at DESC LIMIT ? OFFSET ?""",
            (per, (page - 1) * per)
        ).fetchall()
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

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    init_db()
    print("[CoverIQ] Starting on http://localhost:5000")
    print("[CoverIQ] Default admin: admin@vantira.com / admin123")
    app.run(debug=True, port=5000)