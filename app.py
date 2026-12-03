"""
Flask Web Application for Credit Card Fraud Detection Using Machine Learning.

Loads the exact trained Joblib model, preprocessing pipeline, and metadata
exported from Google Colab (or train_model.py), performs single and batch CSV
predictions, persists transaction history in SQLite, and serves interactive
dashboard, performance, and analytics views.
"""

from __future__ import annotations

import io
import math
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    abort,
    jsonify,
    render_template,
    request,
    send_file,
)
from werkzeug.exceptions import RequestEntityTooLarge

BASE_DIR = Path(__file__).resolve().parent
FEATURE_NAMES: List[str] = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
ALLOWED_SORT_COLUMNS = {
    "created_at": "created_at",
    "transaction_amount": "transaction_amount",
    "fraud_score": "fraud_score",
    "predicted_class": "predicted_class",
    "id": "id",
}


def create_app(test_config: Optional[Dict[str, Any]] = None) -> Flask:
    """Application factory creating and configuring the Flask app."""
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config.update(
        SECRET_KEY=os.environ.get("FLASK_SECRET_KEY", "fraud-shield-capstone-dev-key"),
        MODELS_DIR=os.environ.get("MODELS_DIR", str(BASE_DIR / "models")),
        DATABASE_PATH=os.environ.get("DATABASE_PATH", str(BASE_DIR / "database" / "transactions.db")),
        BATCH_OUTPUT_DIR=os.environ.get("BATCH_OUTPUT_DIR", str(BASE_DIR / "database" / "batch_outputs")),
        MAX_CONTENT_LENGTH=500 * 1024 * 1024,  # 500 MB batch file upload limit
    )
    if test_config:
        app.config.update(test_config)

    ensure_runtime_dirs(app)
    init_db(Path(app.config["DATABASE_PATH"]))

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_exc: RequestEntityTooLarge):
        max_bytes = app.config.get("MAX_CONTENT_LENGTH") or 0
        max_mb = round(max_bytes / (1024 * 1024)) if max_bytes else 500
        message = f"Uploaded file is too large. Maximum supported file size is {max_mb} MB."
        if request.path.startswith("/api/"):
            return jsonify({"error": message}), 413
        return message, 413

    # ------------------------------------------------------------------ #
    # Helpers: Database & Model Loading
    # ------------------------------------------------------------------ #
    def get_db() -> sqlite3.Connection:
        conn = sqlite3.connect(app.config["DATABASE_PATH"])
        conn.row_factory = sqlite3.Row
        return conn

    def load_model_bundle() -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        models_dir = Path(app.config["MODELS_DIR"])
        model_path = models_dir / "fraud_model.pkl"
        prep_path = models_dir / "preprocessing_pipeline.pkl"
        meta_path = models_dir / "model_metadata.pkl"

        missing = [p.name for p in (model_path, prep_path, meta_path) if not p.exists()]
        if missing:
            return (
                None,
                (
                    f"Trained model artifact(s) missing in '{models_dir}': {', '.join(missing)}. "
                    "Please train the model in Google Colab (Credit_Card_Fraud_Detection.ipynb) "
                    "and copy fraud_model.pkl, preprocessing_pipeline.pkl, and model_metadata.pkl "
                    "from Google Drive Trained_Models/ into models/, or run 'python train_model.py' "
                    "with dataset/creditcard.csv."
                ),
            )

        try:
            fraud_model = joblib.load(model_path)
            preprocessing_pipeline = joblib.load(prep_path)
            metadata = joblib.load(meta_path)
        except Exception as exc:  # pragma: no cover - defensive corruption handling
            return None, f"Failed to load saved model artifacts: {exc}"

        meta_features = metadata.get("feature_names")
        if meta_features != FEATURE_NAMES:
            return (
                None,
                "Model metadata feature ordering mismatch. Expected exact 30 features (Time, V1..V28, Amount).",
            )

        bundle = {
            "model": fraud_model,
            "pipeline": preprocessing_pipeline,
            "metadata": metadata,
            "threshold": float(metadata.get("classification_threshold", 0.50)),
            "model_name": str(metadata.get("best_model_name", "Trained Classifier")),
            "is_probability_calibrated": bool(metadata.get("is_probability_calibrated", False)),
        }
        return bundle, None

    def run_inference(df_features: pd.DataFrame, bundle: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Run exact Colab-consistent preprocessing and thresholding."""
        ordered_df = df_features[FEATURE_NAMES].astype(float)
        X_proc = bundle["pipeline"].transform(ordered_df)
        model = bundle["model"]
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(X_proc)[:, 1]
        elif hasattr(model, "decision_function"):
            raw = model.decision_function(X_proc)
            scores = 1.0 / (1.0 + np.exp(-raw))
        else:
            scores = model.predict(X_proc).astype(float)
        preds = (scores >= bundle["threshold"]).astype(int)
        return preds, scores

    # ------------------------------------------------------------------ #
    # Page Routes
    # ------------------------------------------------------------------ #
    @app.context_processor
    def inject_global_status() -> Dict[str, Any]:
        bundle, model_error = load_model_bundle()
        asset_paths = (BASE_DIR / "static" / "js" / "script.js", BASE_DIR / "static" / "css" / "style.css")
        asset_version = max((int(p.stat().st_mtime) for p in asset_paths if p.exists()), default=1)
        return {
            "model_ready": bundle is not None,
            "model_error": model_error,
            "active_model_name": bundle["model_name"] if bundle else None,
            "active_threshold": bundle["threshold"] if bundle else None,
            "feature_names": FEATURE_NAMES,
            "asset_version": asset_version,
        }

    @app.route("/")
    def index():
        bundle, model_error = load_model_bundle()
        metadata = bundle["metadata"] if bundle else None
        return render_template("index.html", metadata=metadata, model_error=model_error)

    @app.route("/dashboard")
    def dashboard():
        bundle, model_error = load_model_bundle()
        metadata = bundle["metadata"] if bundle else None
        try:
            with get_db() as conn:
                agg = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_count,
                        COALESCE(SUM(CASE WHEN predicted_class = 0 THEN 1 ELSE 0 END), 0) AS genuine_count,
                        COALESCE(SUM(CASE WHEN predicted_class = 1 THEN 1 ELSE 0 END), 0) AS fraud_count,
                        COALESCE(AVG(fraud_score), 0.0) AS avg_score
                    FROM predictions
                    """
                ).fetchone()
                recent_rows = conn.execute(
                    """
                    SELECT transaction_code, transaction_amount, predicted_class,
                           prediction_label, fraud_score, source_type, created_at
                    FROM predictions
                    ORDER BY id DESC
                    LIMIT 8
                    """
                ).fetchall()
        except sqlite3.Error as exc:
            return render_template(
                "dashboard.html",
                stats={"total_count": 0, "genuine_count": 0, "fraud_count": 0, "fraud_rate": 0.0, "avg_score": 0.0},
                recent_rows=[],
                metadata=metadata,
                model_error=model_error,
                db_error=f"Database error: {exc}",
            )

        total = int(agg["total_count"])
        genuine = int(agg["genuine_count"])
        fraud = int(agg["fraud_count"])
        fraud_rate = round((fraud / total * 100.0), 2) if total > 0 else 0.0

        stats = {
            "total_count": total,
            "genuine_count": genuine,
            "fraud_count": fraud,
            "fraud_rate": fraud_rate,
            "avg_score": round(float(agg["avg_score"]), 4),
        }
        return render_template(
            "dashboard.html",
            stats=stats,
            recent_rows=[dict(r) for r in recent_rows],
            metadata=metadata,
            model_error=model_error,
            db_error=None,
        )

    @app.route("/predict", methods=["GET"])
    def predict_page():
        bundle, model_error = load_model_bundle()
        samples = bundle["metadata"].get("sample_transactions", []) if bundle else []
        return render_template(
            "predict.html",
            samples=samples,
            model_error=model_error,
            metadata=bundle["metadata"] if bundle else None,
        )

    @app.route("/history")
    def history_page():
        search = request.args.get("search", "").strip()
        label_filter = request.args.get("label", "").strip()
        sort_by = request.args.get("sort_by", "created_at")
        sort_dir = request.args.get("sort_dir", "desc").lower()
        page = max(1, request.args.get("page", default=1, type=int))
        per_page = 15

        sort_col = ALLOWED_SORT_COLUMNS.get(sort_by, "created_at")
        order_dir = "ASC" if sort_dir == "asc" else "DESC"

        where_clauses: List[str] = []
        params: List[Any] = []
        if search:
            where_clauses.append("(transaction_code LIKE ? OR prediction_label LIKE ? OR source_type LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like])
        if label_filter in {"Genuine", "Fraudulent"}:
            where_clauses.append("prediction_label = ?")
            params.append(label_filter)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        with get_db() as conn:
            total_rows = int(
                conn.execute(f"SELECT COUNT(*) FROM predictions {where_sql}", params).fetchone()[0]
            )
            total_pages = max(1, math.ceil(total_rows / per_page))
            page = min(page, total_pages)
            offset = (page - 1) * per_page

            rows = conn.execute(
                f"""
                SELECT id, transaction_code, transaction_amount, predicted_class,
                       prediction_label, fraud_score, model_name, threshold_used,
                       source_type, created_at
                FROM predictions
                {where_sql}
                ORDER BY {sort_col} {order_dir}, id DESC
                LIMIT ? OFFSET ?
                """,
                params + [per_page, offset],
            ).fetchall()

        return render_template(
            "history.html",
            rows=[dict(r) for r in rows],
            total_rows=total_rows,
            page=page,
            total_pages=total_pages,
            search=search,
            label_filter=label_filter,
            sort_by=sort_by,
            sort_dir=sort_dir,
        )

    @app.route("/model-performance")
    def model_performance_page():
        bundle, model_error = load_model_bundle()
        metadata = bundle["metadata"] if bundle else None
        return render_template(
            "model_performance.html",
            metadata=metadata,
            model_error=model_error,
        )

    @app.route("/analytics")
    def analytics_page():
        bundle, model_error = load_model_bundle()
        metadata = bundle["metadata"] if bundle else None
        with get_db() as conn:
            recent_frauds = conn.execute(
                """
                SELECT transaction_code, transaction_amount, fraud_score, source_type, created_at
                FROM predictions
                WHERE predicted_class = 1
                ORDER BY id DESC
                LIMIT 10
                """
            ).fetchall()
        return render_template(
            "analytics.html",
            metadata=metadata,
            model_error=model_error,
            recent_frauds=[dict(r) for r in recent_frauds],
        )

    @app.route("/about")
    def about_page():
        bundle, model_error = load_model_bundle()
        return render_template(
            "about.html",
            metadata=bundle["metadata"] if bundle else None,
            model_error=model_error,
        )

    # ------------------------------------------------------------------ #
    # API Endpoints
    # ------------------------------------------------------------------ #
    @app.route("/health", methods=["GET"])
    def health():
        bundle, model_error = load_model_bundle()
        return jsonify(
            {
                "status": "ok",
                "model_loaded": bundle is not None,
                "model_error": model_error,
            }
        )

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        bundle, model_error = load_model_bundle()
        if bundle is None:
            return jsonify({"error": model_error}), 503

        payload = request.get_json(silent=True)
        if payload is None:
            payload = request.form.to_dict()

        if not isinstance(payload, dict) or not payload:
            return jsonify({"error": "No transaction feature values were submitted."}), 400

        parsed_values: Dict[str, float] = {}
        missing_fields: List[str] = []
        invalid_fields: List[str] = []

        for feat in FEATURE_NAMES:
            raw_val = payload.get(feat)
            if raw_val is None or str(raw_val).strip() == "":
                missing_fields.append(feat)
                continue
            try:
                num_val = float(raw_val)
                if not math.isfinite(num_val):
                    invalid_fields.append(feat)
                else:
                    parsed_values[feat] = num_val
            except (TypeError, ValueError):
                invalid_fields.append(feat)

        if missing_fields:
            return jsonify({"error": f"Missing required feature(s): {', '.join(missing_fields)}"}), 400
        if invalid_fields:
            return jsonify({"error": f"Invalid numeric value(s) for: {', '.join(invalid_fields)}"}), 400
        if parsed_values["Amount"] < 0 or parsed_values["Time"] < 0:
            return jsonify({"error": "Time and Amount must be non-negative numeric values."}), 400

        try:
            df_row = pd.DataFrame([parsed_values], columns=FEATURE_NAMES)
            preds, scores = run_inference(df_row, bundle)
            pred_class = int(preds[0])
            fraud_score = float(scores[0])
        except Exception as exc:
            return jsonify({"error": f"Prediction failed: {exc}"}), 500

        pred_label = "Fraudulent" if pred_class == 1 else "Genuine"
        txn_code = f"TXN-{uuid.uuid4().hex[:10].upper()}"
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        try:
            with get_db() as conn:
                conn.execute(
                    """
                    INSERT INTO predictions (
                        transaction_code, transaction_amount, transaction_time,
                        predicted_class, prediction_label, fraud_score,
                        model_name, threshold_used, source_type, batch_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        txn_code,
                        parsed_values["Amount"],
                        parsed_values["Time"],
                        pred_class,
                        pred_label,
                        round(fraud_score, 6),
                        bundle["model_name"],
                        bundle["threshold"],
                        "single",
                        None,
                        created_at,
                    ),
                )
        except sqlite3.Error as exc:
            return jsonify({"error": f"Database error while saving prediction: {exc}"}), 500

        warning_message = (
            "HIGH RISK ALERT: Transaction exceeded the model fraud threshold. Flagged for manual verification."
            if pred_class == 1
            else "Transaction falls below the model fraud threshold and is classified as Genuine."
        )

        return jsonify(
            {
                "transaction_code": txn_code,
                "transaction_amount": parsed_values["Amount"],
                "predicted_class": pred_class,
                "prediction_label": pred_label,
                "fraud_score": round(fraud_score, 6),
                "threshold_used": bundle["threshold"],
                "model_name": bundle["model_name"],
                "is_probability_calibrated": bundle["is_probability_calibrated"],
                "score_note": "Uncalibrated ML fraud risk score (academic classification, not a live bank authorization).",
                "warning_message": warning_message,
                "created_at": created_at,
            }
        )

    @app.route("/api/predict-batch", methods=["POST"])
    def api_predict_batch():
        bundle, model_error = load_model_bundle()
        if bundle is None:
            return jsonify({"error": model_error}), 503

        if "file" not in request.files:
            return jsonify({"error": "No file uploaded under form field 'file'."}), 400

        uploaded = request.files["file"]
        filename = Path((uploaded.filename or "").strip()).name
        if not filename:
            return jsonify({"error": "Uploaded filename is empty."}), 400

        ext = Path(filename).suffix.lower()
        if ext not in {".csv", ".xlsx", ".xls"}:
            return jsonify({"error": "Only .csv or .xlsx/.xls files are supported for batch prediction."}), 400

        try:
            df_raw = _read_uploaded_batch_file(uploaded, ext)
        except Exception as exc:
            return jsonify({"error": f"Unable to parse uploaded file: {exc}"}), 400

        df_raw = df_raw.dropna(how="all")
        if df_raw.empty:
            return jsonify({"error": "Uploaded file contains 0 data rows."}), 400

        df_raw = _normalize_feature_columns(df_raw)

        missing_cols = [c for c in FEATURE_NAMES if c not in df_raw.columns]
        if missing_cols:
            return (
                jsonify(
                    {
                        "error": (
                            f"Uploaded file is missing required feature column(s): {', '.join(missing_cols)}. "
                            "All 30 features (Time, V1..V28, Amount) are required; Class is optional and never used as input."
                        )
                    }
                ),
                400,
            )

        # Strictly extract the 30 model features in exact order (never use 'Class' as input)
        df_features = df_raw[FEATURE_NAMES].copy()
        for col in FEATURE_NAMES:
            if df_features[col].dtype == object:
                df_features[col] = df_features[col].astype(str).str.strip().str.replace(",", "", regex=False)
            df_features[col] = pd.to_numeric(df_features[col], errors="coerce")

        if df_features.isna().any().any():
            bad_cols = df_features.columns[df_features.isna().any()].tolist()
            return (
                jsonify(
                    {
                        "error": (
                            f"Uploaded file contains missing or non-numeric values in column(s): {', '.join(bad_cols)}."
                        )
                    }
                ),
                400,
            )

        if not np.isfinite(df_features.to_numpy(dtype=float)).all():
            return jsonify({"error": "Uploaded file contains infinite values (Inf/-Inf)."}), 400

        if (df_features["Amount"] < 0).any() or (df_features["Time"] < 0).any():
            return jsonify({"error": "Time and Amount values must be non-negative."}), 400

        try:
            preds, scores = run_inference(df_features, bundle)
        except Exception as exc:
            return jsonify({"error": f"Batch inference failed: {exc}"}), 500

        batch_code = f"BATCH-{uuid.uuid4().hex[:8].upper()}"
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        txn_ids = [f"{batch_code}-{idx + 1:05d}" for idx in range(len(df_features))]
        labels = ["Fraudulent" if int(p) == 1 else "Genuine" for p in preds]

        output_df = df_features.copy()
        output_df.insert(0, "Transaction ID", txn_ids)
        output_df["Predicted Class"] = preds.astype(int)
        output_df["Prediction Label"] = labels
        scores_rounded = np.round(scores, 6)
        output_df["Fraud Score"] = scores_rounded

        batch_dir = Path(app.config["BATCH_OUTPUT_DIR"])
        batch_dir.mkdir(parents=True, exist_ok=True)
        out_csv_path = batch_dir / f"{batch_code}.csv"
        output_df.to_csv(out_csv_path, index=False)

        fraud_count = int((preds == 1).sum())
        genuine_count = int((preds == 0).sum())

        # Persist batch job and individual predictions cleanly in SQLite using vectorized arrays
        amounts = df_features["Amount"].to_numpy(dtype=float).tolist()
        times = df_features["Time"].to_numpy(dtype=float).tolist()
        preds_list = preds.astype(int).tolist()
        scores_list = scores_rounded.tolist()

        db_records = [
            (
                txn_id,
                amt,
                t_val,
                pred_val,
                label,
                score_val,
                bundle["model_name"],
                bundle["threshold"],
                "batch",
                batch_code,
                created_at,
            )
            for txn_id, amt, t_val, pred_val, label, score_val in zip(
                txn_ids, amounts, times, preds_list, labels, scores_list
            )
        ]

        try:
            with get_db() as conn:
                conn.execute(
                    """
                    INSERT INTO batch_jobs (
                        batch_code, filename, total_rows, fraud_count,
                        genuine_count, output_csv_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        batch_code,
                        filename,
                        len(df_features),
                        fraud_count,
                        genuine_count,
                        str(out_csv_path),
                        created_at,
                    ),
                )
                conn.executemany(
                    """
                    INSERT INTO predictions (
                        transaction_code, transaction_amount, transaction_time,
                        predicted_class, prediction_label, fraud_score,
                        model_name, threshold_used, source_type, batch_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    db_records,
                )
        except sqlite3.Error as exc:
            return jsonify({"error": f"Database error saving batch results: {exc}"}), 500

        preview_df = output_df[["Transaction ID", "Time", "Amount", "Predicted Class", "Prediction Label", "Fraud Score"]].head(25)
        return jsonify(
            {
                "batch_code": batch_code,
                "filename": filename,
                "total_rows": len(df_features),
                "fraud_count": fraud_count,
                "genuine_count": genuine_count,
                "model_name": bundle["model_name"],
                "threshold_used": bundle["threshold"],
                "download_url": f"/api/download-batch/{batch_code}",
                "preview": preview_df.to_dict(orient="records"),
            }
        )

    @app.route("/api/sample-batch-csv", methods=["GET"])
    def api_sample_batch_csv():
        sample_path = BASE_DIR / "sample_batch_test.csv"
        if sample_path.exists():
            return send_file(
                sample_path,
                mimetype="text/csv",
                as_attachment=True,
                download_name="sample_batch_test.csv",
            )

        bundle, _ = load_model_bundle()
        samples = bundle["metadata"].get("sample_transactions", []) if bundle else []
        rows = [s["features"] for s in samples if isinstance(s.get("features"), dict)]
        if not rows:
            rows = [{feat: 0.0 for feat in FEATURE_NAMES}]
        csv_bytes = pd.DataFrame(rows, columns=FEATURE_NAMES).to_csv(index=False).encode("utf-8")
        return send_file(
            io.BytesIO(csv_bytes),
            mimetype="text/csv",
            as_attachment=True,
            download_name="sample_batch_test.csv",
        )

    @app.route("/api/download-batch/<batch_code>", methods=["GET"])
    def api_download_batch(batch_code: str):
        with get_db() as conn:
            row = conn.execute(
                "SELECT output_csv_path, filename FROM batch_jobs WHERE batch_code = ?",
                (batch_code,),
            ).fetchone()
        if row is None:
            abort(404, description="Batch job not found.")
        csv_path = Path(row["output_csv_path"])
        if not csv_path.exists():
            abort(404, description="Generated batch CSV file is no longer available.")
        return send_file(
            csv_path,
            mimetype="text/csv",
            as_attachment=True,
            download_name=f"{batch_code}_predictions.csv",
        )

    @app.route("/api/history/clear", methods=["POST"])
    def api_clear_history():
        try:
            with get_db() as conn:
                conn.execute("DELETE FROM predictions")
                conn.execute("DELETE FROM batch_jobs")
            return jsonify({"status": "cleared"})
        except sqlite3.Error as exc:
            return jsonify({"error": f"Failed to clear history: {exc}"}), 500

    @app.route("/api/analytics-data", methods=["GET"])
    def api_analytics_data():
        bundle, _ = load_model_bundle()
        metadata = bundle["metadata"] if bundle else None

        with get_db() as conn:
            counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(CASE WHEN predicted_class = 0 THEN 1 ELSE 0 END), 0) AS genuine,
                    COALESCE(SUM(CASE WHEN predicted_class = 1 THEN 1 ELSE 0 END), 0) AS fraud
                FROM predictions
                """
            ).fetchone()
            amounts = conn.execute(
                """
                SELECT transaction_amount, predicted_class, fraud_score
                FROM predictions
                ORDER BY id DESC
                LIMIT 500
                """
            ).fetchall()

        amount_buckets = {"0-50": 0, "50-200": 0, "200-1000": 0, "1000+": 0}
        fraud_buckets = {"0-50": 0, "50-200": 0, "200-1000": 0, "1000+": 0}
        for r in amounts:
            amt = float(r["transaction_amount"])
            if amt < 50:
                bucket = "0-50"
            elif amt < 200:
                bucket = "50-200"
            elif amt < 1000:
                bucket = "200-1000"
            else:
                bucket = "1000+"
            amount_buckets[bucket] += 1
            if int(r["predicted_class"]) == 1:
                fraud_buckets[bucket] += 1

        return jsonify(
            {
                "prediction_counts": {
                    "total": int(counts["total"]),
                    "genuine": int(counts["genuine"]),
                    "fraud": int(counts["fraud"]),
                },
                "amount_distribution": {
                    "labels": list(amount_buckets.keys()),
                    "all_counts": list(amount_buckets.values()),
                    "fraud_counts": list(fraud_buckets.values()),
                },
                "model_comparison": metadata.get("model_comparison", []) if metadata else [],
                "dataset_stats": metadata.get("dataset_stats", {}) if metadata else {},
                "best_model_name": metadata.get("best_model_name") if metadata else None,
            }
        )

    return app


def _read_uploaded_batch_file(uploaded: Any, ext: str) -> pd.DataFrame:
    """Parse an uploaded CSV or Excel batch file with encoding and delimiter fallbacks."""
    if ext in {".xlsx", ".xls"}:
        uploaded.stream.seek(0)
        return pd.read_excel(uploaded.stream)

    last_exc: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            uploaded.stream.seek(0)
            df = pd.read_csv(uploaded.stream, encoding=encoding)
            if len(df.columns) > 1:
                return df
            # Single-column CSV may use semicolon, tab, or pipe delimiters
            uploaded.stream.seek(0)
            return pd.read_csv(uploaded.stream, encoding=encoding, sep=None, engine="python")
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
        except pd.errors.ParserError as exc:
            last_exc = exc
            try:
                uploaded.stream.seek(0)
                return pd.read_csv(uploaded.stream, encoding=encoding, sep=None, engine="python")
            except Exception as inner_exc:
                last_exc = inner_exc
                if isinstance(inner_exc, UnicodeDecodeError):
                    continue
                raise

    if last_exc is not None:
        raise last_exc
    raise ValueError("Unable to read uploaded CSV file.")


def _normalize_feature_columns(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace/BOM from headers and normalize feature column casing."""
    cleaned_cols = [str(col).replace("\ufeff", "").strip() for col in df_raw.columns]
    canonical_by_lower = {name.lower(): name for name in FEATURE_NAMES}
    existing_exact = set(cleaned_cols)
    rename_map: Dict[str, str] = {}

    for col in cleaned_cols:
        target = canonical_by_lower.get(col.lower())
        if target and col != target and target not in existing_exact:
            rename_map[col] = target
            existing_exact.add(target)

    df_norm = df_raw.copy()
    df_norm.columns = cleaned_cols
    if rename_map:
        df_norm = df_norm.rename(columns=rename_map)
    return df_norm


def ensure_runtime_dirs(app: Flask) -> None:
    """Create required runtime directories automatically."""
    Path(app.config["MODELS_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["DATABASE_PATH"]).parent.mkdir(parents=True, exist_ok=True)
    Path(app.config["BATCH_OUTPUT_DIR"]).mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "reports").mkdir(parents=True, exist_ok=True)


def init_db(db_path: Path) -> None:
    """Create SQLite tables automatically if they do not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_code TEXT NOT NULL,
                transaction_amount REAL NOT NULL,
                transaction_time REAL NOT NULL,
                predicted_class INTEGER NOT NULL,
                prediction_label TEXT NOT NULL,
                fraud_score REAL NOT NULL,
                model_name TEXT NOT NULL,
                threshold_used REAL NOT NULL,
                source_type TEXT NOT NULL,
                batch_id TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS batch_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_code TEXT NOT NULL UNIQUE,
                filename TEXT NOT NULL,
                total_rows INTEGER NOT NULL,
                fraud_count INTEGER NOT NULL,
                genuine_count INTEGER NOT NULL,
                output_csv_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "127.0.0.1")
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(host=host, port=port, debug=debug)
