# Vantira — Smart Auto Insurance Platform

ML-powered auto insurance bundle recommendation platform.  
**Stack:** Flask · SQLite · CatBoost + LightGBM · Gmail SMTP · Vanilla HTML/CSS/JS

---

## Project structure

```
vantira/
├── app.py            ← Flask backend (this is the complete backend)
├── model.joblib      ← Your trained ML model (copy here)
├── vantira.db        ← SQLite database (auto-created on first run)
├── static/
│   ├── Vantira.html  ← Main customer-facing website
│   ├── Adminhtml.html ← Admin dashboard
│   └── style.css     ← Shared stylesheet
└── README.md
```

---

## 1. Install dependencies

```bash
pip install flask flask-cors joblib scikit-learn catboost lightgbm bcrypt
```

---

## 2. Place your model

Copy `model.joblib` into the project root (same folder as `app.py`):

```bash
cp /path/to/model.joblib ./model.joblib
```

---

## 3. Configure Gmail email

You need a **Gmail App Password** (not your real Gmail password).

**How to get one:**
1. Go to https://myaccount.google.com/security
2. Enable **2-Step Verification** (required)
3. Go to **App passwords** → create one for "Mail"
4. Copy the 16-character password

**Set your credentials** — either edit `app.py` directly:

```python
SMTP_USER = "you@gmail.com"
SMTP_PASS = "abcd efgh ijkl mnop"   # your 16-char app password
```

Or use environment variables (recommended for production):

```bash
export SMTP_USER="you@gmail.com"
export SMTP_PASS="abcd efgh ijkl mnop"
python app.py
```

---

## 4. Run the backend

```bash
python app.py
```

You should see:
```
[Vantira] Model loaded — 42 features, classes: [0 1 2 3 4 5 6 7 8 9]
[Vantira] Database ready
[Vantira] Starting on http://localhost:5000
[Vantira] Default admin: admin@vantira.com / admin123
```

---

## 5. Open the website

Place the HTML/CSS files in the `static/` folder, then open:

| Page | URL |
|---|---|
| Customer site | Open `static/Vantira.html` directly in browser |
| Admin panel | Open `static/Adminhtml.html` directly in browser |

> The HTML files call `http://localhost:5000/api/...` — just make sure `app.py` is running.

---

## 6. Default admin account

| Field | Value |
|---|---|
| Email | `admin@vantira.com` |
| Password | `admin123` |

**Change this immediately in production.**  
To change it: sign in as admin, or update directly in the DB:

```bash
sqlite3 vantira.db "UPDATE users SET password='...' WHERE email='admin@vantira.com';"
```

---

## API reference

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/api/auth/register` | None | Create customer account |
| `POST` | `/api/auth/login` | None | Login (customer or admin) |
| `POST` | `/api/auth/logout` | Token | Invalidate session |
| `GET` | `/api/auth/me` | Token | Get current user + history |
| `POST` | `/api/predict` | Optional | Run model prediction |
| `GET` | `/api/admin/stats` | Admin | Dashboard statistics |
| `GET` | `/api/admin/users` | Admin | All users |
| `GET` | `/api/admin/assessments` | Admin | All assessments |
| `DELETE` | `/api/admin/users/<id>` | Admin | Delete a user |

**Auth header format:**
```
Authorization: Bearer <token>
```

---

## Email triggers

| Event | Recipient | Email sent |
|---|---|---|
| Customer registers | Customer | Welcome email |
| Assessment submitted (logged in) | Customer | Bundle recommendation with confidence score and features |

Guests (not logged in) can still submit assessments — no email is sent, but the result is still saved to the DB.

---

## Troubleshooting

**"Model not loaded" error**  
→ Make sure `model.joblib` is in the same folder as `app.py`

**Email not sending**  
→ Check `SMTP_USER` and `SMTP_PASS` are set correctly  
→ Make sure you're using a Gmail **App Password**, not your account password  
→ The error is logged to terminal but won't break the prediction

**CORS error in browser**  
→ Make sure `app.py` is running on port 5000  
→ Open the HTML files directly (not from a different server)

**Admin login not working**  
→ Default credentials: `admin@vantira.com` / `admin123`  
→ The DB is auto-created on first run — delete `vantira.db` and restart to reset
