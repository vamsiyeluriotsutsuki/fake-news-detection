import os
import re
import logging
from io import BytesIO
from datetime import datetime
import pickle
import joblib
import numpy as np
import pandas as pd




from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required
from werkzeug.security import generate_password_hash, check_password_hash

from attention_layer import Attention
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

#  LOGGING 
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

#flask
app = Flask(__name__)
app.secret_key = "supersecretkey"
app.config['SQLALCHEMY_DATABASE_URI'] = "sqlite:///safety.db"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.login_view = "login"
login_manager.init_app(app)

#  DATABASE 
class Report(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    message = db.Column(db.Text, nullable=False)
    prediction = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "message": self.message,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        }

class Admin(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

@login_manager.user_loader
def load_user(user_id):
    return Admin.query.get(int(user_id))

#  CREATE ADMIN 
ADMIN_USER = "admin"
ADMIN_PASS = "1234"
with app.app_context():
    db.create_all()
    if not Admin.query.filter_by(username=ADMIN_USER).first():
        admin = Admin(username=ADMIN_USER)
        admin.set_password(ADMIN_PASS)
        db.session.add(admin)
        db.session.commit()
        logger.info("Created default admin")

#  LOAD ML MODEl
def _load_joblib_artifact(path):
    if not os.path.exists(path):
        logger.warning("Artifact missing: %s", path)
        return None
    try:
        return joblib.load(path)
    except Exception as exc:
        logger.exception("Failed to load artifact %s", path)
        return None

ml_model = _load_joblib_artifact("model.pkl")
ml_vectorizer = _load_joblib_artifact("vectorizer.pkl")

# LOAD HAN MODEL 
HAN_MODEL_PATH = "han_model.keras"
HAN_TOKENIZER_PATH = "han_tokenizer.pkl"
han_model = None
han_tokenizer = None

if os.path.exists(HAN_MODEL_PATH) and os.path.exists(HAN_TOKENIZER_PATH):
    try:
        han_model = load_model(HAN_MODEL_PATH, custom_objects={"Attention": Attention})
        with open(HAN_TOKENIZER_PATH, "rb") as f:
            han_tokenizer = pickle.load(f)
        logger.info("HAN model and tokenizer loaded successfully.")
    except Exception as e:
        logger.warning("Failed to load HAN model. Using ML model only.")
        logger.exception(e)
else:
    logger.warning("HAN model or tokenizer not found. Using ML model only.")

# TEXT PREPROCESSING 
def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()

def han_predict(text):
    if han_model is None or han_tokenizer is None:
        return None, None
    try:
        seq = han_tokenizer.texts_to_sequences([text])
        seq_pad = pad_sequences(seq, maxlen=500)
        pred = han_model.predict(seq_pad)
        label = "real" if pred[0][0] >= 0.5 else "fake"
        confidence = float(pred[0][0] if label == "real" else 1 - pred[0][0])
        return label, confidence
    except Exception as e:
        logger.exception("HAN prediction failed: %s", e)
        return None, None

#  ROUTES 
@app.route("/")
def index():
    recent_reports = Report.query.order_by(Report.timestamp.desc()).limit(5).all()
    return render_template("index.html", recent_reports=recent_reports)

@app.route("/predict", methods=["POST"])
def predict():
    news = request.form.get("news", "").strip()
    model_choice = request.form.get("model", "ml")

    if not news:
        flash("Please enter news text!", "danger")
        return redirect(url_for("index"))

    # HAN prediction
    if model_choice == "han" and han_model:
        label, confidence = han_predict(preprocess_text(news))
        if label is None:
            flash("HAN prediction failed. Using ML instead.", "warning")
            model_choice = "ml"

    # ML prediction
    if model_choice == "ml":
        if ml_model is None or ml_vectorizer is None:
            flash("ML model artifacts missing. Train model first.", "danger")
            return redirect(url_for("index"))
        vect = ml_vectorizer.transform([preprocess_text(news)])
        prediction = ml_model.predict(vect)[0]
        score = ml_model.decision_function(vect)[0]
        confidence = float(1 / (1 + np.exp(-score)))
        label = prediction

    # Save report
    rpt = Report(message=news, prediction=label, confidence=confidence)
    db.session.add(rpt)
    db.session.commit()

    recent_reports = Report.query.order_by(Report.timestamp.desc()).limit(5).all()
    return render_template("index.html", prediction=label, confidence=round(confidence, 2),
                           user_input=news, recent_reports=recent_reports)

#  ADMIN 
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        admin = Admin.query.filter_by(username=username).first()
        if admin and admin.check_password(password):
            login_user(admin)
            return redirect(url_for("admin_dashboard"))
        flash("Invalid credentials", "danger")
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))

@app.route("/admin")
@login_required
def admin_dashboard():
    reports = Report.query.order_by(Report.timestamp.desc()).all()
    total = Report.query.count()
    safe = Report.query.filter_by(prediction="safe").count()
    unsafe = Report.query.filter_by(prediction="unsafe").count()
    return render_template("admin.html", reports=reports, total=total, safe=safe, unsafe=unsafe)

@app.route("/export_csv")
@login_required
def export_csv():
    reports = Report.query.order_by(Report.timestamp.desc()).all()
    if not reports:
        flash("No reports to export", "warning")
        return redirect(url_for("admin_dashboard"))
    df = pd.DataFrame([r.to_dict() for r in reports])
    csv_bytes = BytesIO()
    df.to_csv(csv_bytes, index=False)
    csv_bytes.seek(0)
    return send_file(csv_bytes, mimetype="text/csv",
                     as_attachment=True, download_name="reports.csv")

@app.route("/delete_report/<int:report_id>", methods=["POST"])
@login_required
def delete_report(report_id):
    report = Report.query.get_or_404(report_id)
    try:
        db.session.delete(report)
        db.session.commit()
        flash(f"Report ID {report_id} deleted successfully.", "success")
    except Exception as e:
        flash("Error deleting report.", "danger")
        logger.exception("Failed to delete report %s: %s", report_id, e)
    return redirect(url_for("admin_dashboard"))


if __name__ == "__main__":
    app.run(debug=True)
