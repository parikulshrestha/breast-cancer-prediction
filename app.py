"""Breast cancer prediction research web application."""

import csv
import io
import json
import math
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from functools import wraps

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    send_file,
    send_from_directory,
    request,
    session,
    url_for,
)
from flask_wtf.csrf import CSRFProtect
from werkzeug.security import check_password_hash, generate_password_hash
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from xml.sax.saxutils import escape

from config import Config, PROJECT_ROOT
from database.db import get_db, init_app as init_database


csrf = CSRFProtect()
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
EVALUATION_PATH = PROJECT_ROOT / "results" / "model_evaluation.json"
DATA_PATH = PROJECT_ROOT / "data" / "breast_cancer.csv"


def login_required(view):
    """Redirect visitors to sign in before opening a private page."""
    @wraps(view)
    def wrapped_view(**kwargs):
        if session.get("user_id") is None:
            flash("Please sign in to continue.", "info")
            return redirect(url_for("login", next=request.path))
        return view(**kwargs)

    return wrapped_view


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def safe_next_url(candidate):
    """Accept only local paths for post-login redirects."""
    if candidate and candidate.startswith("/") and not candidate.startswith("//"):
        return candidate
    return url_for("dashboard")


def create_app(test_config: dict | None = None) -> Flask:
    """Create the app, initialize SQLite, and load the saved model artifacts."""
    load_dotenv(PROJECT_ROOT / ".env")
    app = Flask(__name__)
    app.config.from_object(Config)
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY")
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
    if test_config:
        app.config.update(test_config)
    if not app.config.get("SECRET_KEY"):
        raise RuntimeError("Set SECRET_KEY in the environment or in a local .env file.")

    csrf.init_app(app)
    init_database(app)
    app.extensions["prediction_model"] = joblib.load(MODEL_PATH)
    app.extensions["prediction_metadata"] = load_json(METADATA_PATH)
    app.extensions["model_evaluation"] = load_json(EVALUATION_PATH)

    @app.context_processor
    def inject_user():
        user = None
        user_id = session.get("user_id")
        if user_id is not None:
            user = get_db().execute(
                "SELECT id, username, email, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return {"current_user": user}

    @app.get("/")
    def index():
        if session.get("user_id") is not None:
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if session.get("user_id") is not None:
            return redirect(url_for("dashboard"))
        values = {key: request.form.get(key, "").strip() for key in ("username", "email")}
        if request.method == "POST":
            password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")
            error = None
            if len(values["username"]) < 3:
                error = "Choose a username with at least 3 characters."
            elif "@" not in values["email"] or "." not in values["email"].rsplit("@", 1)[-1]:
                error = "Enter a valid email address."
            elif len(password) < 8:
                error = "Use a password with at least 8 characters."
            elif password != confirm:
                error = "The passwords do not match."
            if error:
                flash(error, "error")
            else:
                try:
                    cursor = get_db().execute(
                        "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                        (
                            values["username"],
                            values["email"].lower(),
                            generate_password_hash(password),
                            datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        ),
                    )
                    get_db().commit()
                    session.clear()
                    session["user_id"] = cursor.lastrowid
                    flash("Your account is ready. Welcome!", "success")
                    return redirect(url_for("dashboard"))
                except sqlite3.IntegrityError:
                    get_db().rollback()
                    flash("That username or email is already registered.", "error")
        return render_template("register.html", values=values)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if session.get("user_id") is not None:
            return redirect(url_for("dashboard"))
        if request.method == "POST":
            identity = request.form.get("identity", "").strip()
            password = request.form.get("password", "")
            user = get_db().execute(
                "SELECT id, password_hash FROM users WHERE lower(username) = lower(?) OR lower(email) = lower(?)",
                (identity, identity),
            ).fetchone()
            if user is None or not check_password_hash(user["password_hash"], password):
                flash("The sign-in details were not recognized.", "error")
            else:
                session.clear()
                session["user_id"] = user["id"]
                flash("You are signed in.", "success")
                return redirect(safe_next_url(request.args.get("next")))
        return render_template("login.html")

    @app.post("/logout")
    @login_required
    def logout():
        session.clear()
        flash("You have been signed out.", "success")
        return redirect(url_for("login"))

    @app.get("/dashboard")
    @login_required
    def dashboard():
        db = get_db()
        user_id = session["user_id"]
        total = db.execute(
            "SELECT COUNT(*) AS n FROM predictions WHERE user_id = ?", (user_id,)
        ).fetchone()["n"]
        labels = db.execute(
            "SELECT predicted_class, COUNT(*) AS n FROM predictions WHERE user_id = ? GROUP BY predicted_class",
            (user_id,),
        ).fetchall()
        recent = db.execute(
            "SELECT id, predicted_class, class_probabilities, model_name, created_at "
            "FROM predictions WHERE user_id = ? ORDER BY created_at DESC LIMIT 5",
            (user_id,),
        ).fetchall()
        counts = {row["predicted_class"]: row["n"] for row in labels}
        recent = [
            {**dict(row), "probabilities": json.loads(row["class_probabilities"])}
            for row in recent
        ]
        selected_metrics = next(
            item
            for item in app.extensions["model_evaluation"]["models"]
            if item["name"] == app.extensions["prediction_metadata"]["model_name"]
        )
        return render_template(
            "dashboard.html",
            total=total,
            benign_count=counts.get("Benign", 0),
            malignant_count=counts.get("Malignant", 0),
            recent=recent,
            evaluation=app.extensions["model_evaluation"],
            selected_metrics=selected_metrics,
        )

    @app.route("/predict", methods=["GET", "POST"])
    @login_required
    def predict():
        metadata = app.extensions["prediction_metadata"]
        feature_names = metadata["feature_names"]
        values = {name: request.form.get(name, "") for name in feature_names}
        result = None

        if request.method == "GET" and request.args.get("sample") in {"benign", "malignant"}:
            dataset = pd.read_csv(DATA_PATH)
            sample_label = "Benign" if request.args["sample"] == "benign" else "Malignant"
            sample = dataset.loc[dataset["diagnosis"] == sample_label].iloc[0]
            values = {name: format(float(sample[name]), ".8g") for name in feature_names}
            flash(f"Loaded a sample {sample_label.lower()} row from the project dataset.", "info")

        if request.method == "POST":
            inputs = {}
            invalid = False
            for name in feature_names:
                raw_value = values[name].strip()
                try:
                    value = float(raw_value)
                    if not math.isfinite(value) or value < 0:
                        raise ValueError
                    inputs[name] = value
                except ValueError:
                    invalid = True
            if invalid:
                flash("Enter a valid non-negative number for every measurement.", "error")
            else:
                frame = pd.DataFrame([inputs], columns=feature_names)
                model = app.extensions["prediction_model"]
                prediction = str(model.predict(frame)[0])
                probabilities = model.predict_proba(frame)[0]
                classes = [str(value) for value in model.classes_]
                probability_map = {
                    label: float(probabilities[index]) for index, label in enumerate(classes)
                }
                result = {
                    "label": prediction,
                    "malignant_probability": probability_map[metadata["positive_class"]],
                    "predicted_probability": probability_map[prediction],
                    "model_name": metadata["model_name"],
                    "probabilities": probability_map,
                }
                cursor = get_db().execute(
                    "INSERT INTO predictions (user_id, input_data, predicted_class, class_probabilities, model_name, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        session["user_id"],
                        json.dumps(inputs),
                        prediction,
                        json.dumps(probability_map),
                        metadata["model_name"],
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ),
                )
                get_db().commit()
                result["id"] = cursor.lastrowid
                flash("Prediction saved to your private history.", "success")

        grouped_features = [
            {
                "name": group_name.title() + " measurements",
                "features": [
                    feature
                    for feature in feature_names
                    if feature.startswith(group_name + " ")
                    or feature.endswith(" " + group_name)
                ],
            }
            for group_name in ("mean", "error", "worst")
        ]
        return render_template(
            "predict.html", feature_groups=grouped_features, values=values, result=result
        )

    @app.get("/batch/template/download.csv")
    @login_required
    def batch_template():
        feature_names = app.extensions["prediction_metadata"]["feature_names"]
        dataset = pd.read_csv(DATA_PATH)
        sample_rows = [
            dataset.loc[dataset["diagnosis"] == label].iloc[0]
            for label in ("Benign", "Malignant")
        ]
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(feature_names)
        for row in sample_rows:
            writer.writerow([row[name] for name in feature_names])
        return send_file(
            io.BytesIO(output.getvalue().encode("utf-8-sig")),
            mimetype="text/csv",
            as_attachment=True,
            download_name="breast_cancer_input_template.csv",
        )

    @app.route("/batch", methods=["GET", "POST"])
    @login_required
    def batch_predict():
        if request.method == "POST":
            upload = request.files.get("file")
            if upload is None or not upload.filename:
                flash("Choose a CSV file to upload.", "error")
                return redirect(url_for("batch_predict"))
            if not upload.filename.lower().endswith(".csv"):
                flash("Upload a .csv file. You can download the template below.", "error")
                return redirect(url_for("batch_predict"))

            feature_names = app.extensions["prediction_metadata"]["feature_names"]
            try:
                uploaded = pd.read_csv(upload)
            except (UnicodeDecodeError, pd.errors.ParserError, ValueError):
                flash("The CSV could not be read. Download the template and try again.", "error")
                return redirect(url_for("batch_predict"))
            if uploaded.columns.duplicated().any():
                flash("The CSV contains duplicate column names. Download the template for the correct format.", "error")
                return redirect(url_for("batch_predict"))
            if len(uploaded) == 0:
                flash("The CSV has no data rows.", "error")
                return redirect(url_for("batch_predict"))
            if len(uploaded) > 250:
                flash("Upload up to 250 rows at a time.", "error")
                return redirect(url_for("batch_predict"))
            missing = [name for name in feature_names if name not in uploaded.columns]
            if missing:
                flash(
                    f"The CSV is missing {len(missing)} required measurement columns. Download the template for the correct format.",
                    "error",
                )
                return redirect(url_for("batch_predict"))

            try:
                feature_frame = uploaded[feature_names].apply(pd.to_numeric, errors="raise")
                numeric_values = feature_frame.to_numpy(dtype=float)
                if not np.isfinite(numeric_values).all() or (numeric_values < 0).any():
                    raise ValueError
            except (ValueError, TypeError):
                flash("Every measurement must be a finite, non-negative number.", "error")
                return redirect(url_for("batch_predict"))

            model = app.extensions["prediction_model"]
            metadata = app.extensions["prediction_metadata"]
            predictions = model.predict(feature_frame)
            probability_rows = model.predict_proba(feature_frame)
            classes = [str(value) for value in model.classes_]
            batch_id = uuid.uuid4().hex
            created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            db = get_db()
            records = []
            for row_index, (_, row) in enumerate(feature_frame.iterrows(), start=1):
                probability_map = {
                    label: float(probability_rows[row_index - 1][index])
                    for index, label in enumerate(classes)
                }
                records.append(
                    (
                        session["user_id"],
                        json.dumps({name: float(row[name]) for name in feature_names}),
                        str(predictions[row_index - 1]),
                        json.dumps(probability_map),
                        metadata["model_name"],
                        created_at,
                        batch_id,
                    )
                )
            db.executemany(
                "INSERT INTO predictions (user_id, input_data, predicted_class, class_probabilities, model_name, created_at, batch_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                records,
            )
            db.commit()
            flash(f"Predictions completed for {len(records)} CSV rows and saved to history.", "success")
            return redirect(url_for("batch_results", batch_id=batch_id))
        return render_template("batch.html", max_rows=250)

    @app.get("/batch/<batch_id>")
    @login_required
    def batch_results(batch_id):
        rows = get_db().execute(
            "SELECT id, predicted_class, class_probabilities, model_name, created_at "
            "FROM predictions WHERE user_id = ? AND batch_id = ? ORDER BY id",
            (session["user_id"], batch_id),
        ).fetchall()
        if not rows:
            abort(404)
        results = [
            {**dict(row), "probabilities": json.loads(row["class_probabilities"])}
            for row in rows
        ]
        return render_template(
            "batch_results.html",
            results=results,
            batch_id=batch_id,
            benign_count=sum(row["predicted_class"] == "Benign" for row in results),
            malignant_count=sum(row["predicted_class"] == "Malignant" for row in results),
        )

    @app.get("/batch/<batch_id>/export.csv")
    @login_required
    def export_batch(batch_id):
        feature_names = app.extensions["prediction_metadata"]["feature_names"]
        rows = get_db().execute(
            "SELECT id, input_data, predicted_class, class_probabilities, model_name, created_at "
            "FROM predictions WHERE user_id = ? AND batch_id = ? ORDER BY id",
            (session["user_id"], batch_id),
        ).fetchall()
        if not rows:
            abort(404)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            ["record_id", "predicted_class", "benign_probability", "malignant_probability", "model_name", "created_at_utc", *feature_names]
        )
        for row in rows:
            values = json.loads(row["input_data"])
            probabilities = json.loads(row["class_probabilities"])
            writer.writerow(
                [
                    row["id"],
                    row["predicted_class"],
                    probabilities.get("Benign", 0),
                    probabilities.get("Malignant", 0),
                    row["model_name"],
                    row["created_at"],
                    *[values[name] for name in feature_names],
                ]
            )
        return send_file(
            io.BytesIO(output.getvalue().encode("utf-8-sig")),
            mimetype="text/csv",
            as_attachment=True,
            download_name=f"prediction_results_{batch_id[:8]}.csv",
        )

    @app.get("/history")
    @login_required
    def history():
        db = get_db()
        user_id = session["user_id"]
        page = max(1, request.args.get("page", 1, type=int))
        page_size = 10
        query = request.args.get("q", "").strip()[:80]
        label = request.args.get("label", "")
        where = ["user_id = ?"]
        parameters = [user_id]
        if label in {"Benign", "Malignant"}:
            where.append("predicted_class = ?")
            parameters.append(label)
        if query:
            where.append("(lower(predicted_class) LIKE lower(?) OR lower(model_name) LIKE lower(?) OR CAST(id AS TEXT) LIKE ?)")
            parameters.extend([f"%{query}%", f"%{query}%", f"%{query}%"])
        where_sql = " AND ".join(where)
        total = db.execute(
            f"SELECT COUNT(*) AS n FROM predictions WHERE {where_sql}", parameters
        ).fetchone()["n"]
        records = db.execute(
            f"SELECT id, predicted_class, class_probabilities, model_name, created_at "
            f"FROM predictions WHERE {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            [*parameters, page_size, (page - 1) * page_size],
        ).fetchall()
        records = [
            {**dict(row), "probabilities": json.loads(row["class_probabilities"])}
            for row in records
        ]
        return render_template(
            "history.html",
            records=records,
            page=page,
            page_count=max(1, math.ceil(total / page_size)),
            query=query,
            label=label,
        )

    @app.post("/history/<int:prediction_id>/delete")
    @login_required
    def delete_prediction(prediction_id):
        cursor = get_db().execute(
            "DELETE FROM predictions WHERE id = ? AND user_id = ?",
            (prediction_id, session["user_id"]),
        )
        get_db().commit()
        if cursor.rowcount:
            flash("Prediction removed from your history.", "success")
        else:
            abort(404)
        return redirect(url_for("history"))

    @app.get("/prediction/<int:prediction_id>/report.pdf")
    @login_required
    def prediction_report(prediction_id):
        record = get_db().execute(
            "SELECT id, input_data, predicted_class, class_probabilities, model_name, created_at "
            "FROM predictions WHERE id = ? AND user_id = ?",
            (prediction_id, session["user_id"]),
        ).fetchone()
        if record is None:
            abort(404)

        feature_names = app.extensions["prediction_metadata"]["feature_names"]
        values = json.loads(record["input_data"])
        probabilities = json.loads(record["class_probabilities"])
        buffer = io.BytesIO()
        styles = getSampleStyleSheet()
        story = [
            Paragraph("Breast Cancer Prediction Project", styles["Title"]),
            Spacer(1, 8),
            Paragraph(f"Prediction record #{record['id']}", styles["Heading2"]),
            Paragraph(
                "Research prototype only. This model output is not a diagnosis or medical advice.",
                styles["BodyText"],
            ),
            Spacer(1, 12),
        ]
        summary = [
            ["Model output", record["predicted_class"]],
            ["Benign probability", f"{probabilities.get('Benign', 0) * 100:.1f}%"],
            ["Malignant probability", f"{probabilities.get('Malignant', 0) * 100:.1f}%"],
            ["Model", record["model_name"]],
            ["Saved at (UTC)", record["created_at"]],
        ]
        summary_table = Table(summary, colWidths=[1.65 * inch, 4.9 * inch])
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f3edf8")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#30283b")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e4dce9")),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("PADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        story.extend([summary_table, Spacer(1, 16), Paragraph("Input measurements", styles["Heading2"])])
        feature_rows = [["Measurement", "Value", "Measurement", "Value"]]
        midpoint = (len(feature_names) + 1) // 2
        left_features = feature_names[:midpoint]
        right_features = feature_names[midpoint:]
        for index, left_name in enumerate(left_features):
            right_name = right_features[index] if index < len(right_features) else ""
            feature_rows.append(
                [
                    escape(left_name),
                    f"{values[left_name]:.6g}",
                    escape(right_name),
                    f"{values[right_name]:.6g}" if right_name else "",
                ]
            )
        feature_table = Table(feature_rows, colWidths=[2.0 * inch, 1.05 * inch, 2.0 * inch, 1.05 * inch], repeatRows=1)
        feature_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#6a4788")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#e8e4ec")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#faf9fb")]),
                    ("FONTSIZE", (0, 0), (-1, -1), 7),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(feature_table)
        SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=0.55 * inch,
            leftMargin=0.55 * inch,
            topMargin=0.55 * inch,
            bottomMargin=0.55 * inch,
            title=f"Prediction record {record['id']}",
        ).build(story)
        buffer.seek(0)
        return send_file(
            buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"prediction_{record['id']}_report.pdf",
        )

    @app.get("/analytics")
    @login_required
    def analytics():
        rows = get_db().execute(
            "SELECT predicted_class, COUNT(*) AS n FROM predictions WHERE user_id = ? GROUP BY predicted_class",
            (session["user_id"],),
        ).fetchall()
        counts = {row["predicted_class"]: row["n"] for row in rows}
        total = sum(counts.values())
        return render_template(
            "analytics.html",
            evaluation=app.extensions["model_evaluation"],
            metadata=app.extensions["prediction_metadata"],
            total=total,
            benign_count=counts.get("Benign", 0),
            malignant_count=counts.get("Malignant", 0),
        )

    @app.get("/model")
    @login_required
    def model_info():
        metadata = app.extensions["prediction_metadata"]
        selected_metrics = next(
            item for item in app.extensions["model_evaluation"]["models"]
            if item["name"] == metadata["model_name"]
        )
        return render_template(
            "model.html",
            metadata=metadata,
            evaluation=app.extensions["model_evaluation"],
            selected_metrics=selected_metrics,
        )

    @app.get("/assets/results/<path:filename>")
    @login_required
    def result_asset(filename):
        allowed = {"model_comparison.png", "confusion_matrix.png", "roc_curves.png"}
        if filename not in allowed:
            abort(404)
        return send_from_directory(PROJECT_ROOT / "results", filename)

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile():
        db = get_db()
        user = db.execute(
            "SELECT id, username, email, created_at, password_hash FROM users WHERE id = ?",
            (session["user_id"],),
        ).fetchone()
        if user is None:
            session.clear()
            return redirect(url_for("login"))
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip().lower()
            current_password = request.form.get("current_password", "")
            new_password = request.form.get("new_password", "")
            if len(username) < 3 or "@" not in email:
                flash("Enter a username of at least 3 characters and a valid email.", "error")
            elif not check_password_hash(user["password_hash"], current_password):
                flash("Enter your current password to save profile changes.", "error")
            elif new_password and len(new_password) < 8:
                flash("A new password must have at least 8 characters.", "error")
            else:
                try:
                    if new_password:
                        db.execute(
                            "UPDATE users SET username = ?, email = ?, password_hash = ? WHERE id = ?",
                            (username, email, generate_password_hash(new_password), user["id"]),
                        )
                    else:
                        db.execute(
                            "UPDATE users SET username = ?, email = ? WHERE id = ?",
                            (username, email, user["id"]),
                        )
                    db.commit()
                    flash("Your profile has been updated.", "success")
                    return redirect(url_for("profile"))
                except sqlite3.IntegrityError:
                    db.rollback()
                    flash("That username or email is already in use.", "error")
        return render_template("profile.html", user=user)

    @app.get("/health")
    def health():
        return jsonify(
            status="ok",
            project="Breast Cancer Prediction System",
            notice="Research prototype only; not a clinical diagnostic tool.",
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=app.config["DEBUG"], port=int(os.environ.get("PORT", "5001")))
