"""Automated ML, Colab Notebook, SQLite, and Flask Integration Tests."""

from __future__ import annotations

import ast
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import app as flask_app_module
import train_model


def _make_synthetic_dataset(csv_path: Path, n_rows: int = 240) -> Path:
    """Create a small schema-exact dataset strictly for isolated unit testing."""
    rng = np.random.default_rng(42)
    data = {col: rng.normal(0.0, 1.0, size=n_rows) for col in train_model.FEATURE_NAMES}
    data["Time"] = np.linspace(0, 10000, n_rows)
    data["Amount"] = rng.uniform(1.0, 500.0, size=n_rows)
    y = np.zeros(n_rows, dtype=int)
    # Construct separable fraud rows for deterministic model training in tests
    fraud_indices = np.arange(0, 24)
    y[fraud_indices] = 1
    for col in ["V14", "V12", "V10", "V17"]:
        data[col][fraud_indices] = rng.normal(-6.0, 0.8, size=len(fraud_indices))
    data["Class"] = y

    df = pd.DataFrame(data)
    # Append 3 exact duplicates to verify duplicate removal
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)
    df.to_csv(csv_path, index=False)
    return csv_path


def test_missing_dataset_raises_explicit_error(tmp_path: Path):
    logger = train_model.setup_logging(tmp_path / "train.log")
    with pytest.raises(FileNotFoundError, match="creditcard.csv"):
        train_model.load_and_clean_dataset(tmp_path / "nonexistent.csv", logger)


def test_notebook_json_and_python_syntax():
    nb_path = ROOT_DIR / "notebooks" / "Credit_Card_Fraud_Detection.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 12
    for cell in code_cells:
        src_lines = [
            line for line in cell["source"]
            if not line.lstrip().startswith("!")
        ]
        ast.parse("".join(src_lines))


def test_end_to_end_training_and_flask_integration(tmp_path: Path, monkeypatch):
    # Redirect train_model output directories to isolated tmp_path
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    graphs_dir = reports_dir / "graphs"
    results_dir = reports_dir / "results"
    for d in (models_dir, reports_dir, graphs_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(train_model, "MODELS_DIR", models_dir)
    monkeypatch.setattr(train_model, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(train_model, "GRAPHS_DIR", graphs_dir)
    monkeypatch.setattr(train_model, "RESULTS_DIR", results_dir)

    csv_path = _make_synthetic_dataset(tmp_path / "creditcard.csv")
    logger = train_model.setup_logging(reports_dir / "training_log.txt")
    df, stats = train_model.load_and_clean_dataset(csv_path, logger)
    assert stats["duplicates_removed"] == 3
    assert stats["cleaned_rows"] == 240

    eda_graphs = train_model.generate_eda_graphs(df, graphs_dir, logger)
    results = train_model.train_and_evaluate(df, stats, logger)
    eval_graphs = train_model.generate_evaluation_graphs(results, graphs_dir, logger)
    pdf_path = train_model.save_artifacts_and_results(results, eda_graphs, eval_graphs, logger)

    assert (models_dir / "fraud_model.pkl").exists()
    assert (models_dir / "preprocessing_pipeline.pkl").exists()
    assert (models_dir / "model_metadata.pkl").exists()
    assert pdf_path.exists() and pdf_path.stat().st_size > 1000
    assert (results_dir / "model_comparison.csv").exists()
    assert (results_dir / "model_evaluation.xlsx").exists()

    # Verify reloaded predictions match exactly
    reloaded_model = joblib.load(models_dir / "fraud_model.pkl")
    reloaded_prep = joblib.load(models_dir / "preprocessing_pipeline.pkl")
    reloaded_meta = joblib.load(models_dir / "model_metadata.pkl")
    assert reloaded_meta["feature_names"] == train_model.FEATURE_NAMES
    sample_df = df[train_model.FEATURE_NAMES].iloc[:5]
    scores_reloaded = reloaded_model.predict_proba(reloaded_prep.transform(sample_df))[:, 1]
    scores_direct = results["best_model"].predict_proba(results["preprocessing_pipeline"].transform(sample_df))[:, 1]
    assert np.allclose(scores_reloaded, scores_direct)

    # 1. Test Flask gracefully reports missing model files
    missing_app = flask_app_module.create_app(
        {
            "TESTING": True,
            "MODELS_DIR": str(tmp_path / "empty_models"),
            "DATABASE_PATH": str(tmp_path / "missing_test.db"),
            "BATCH_OUTPUT_DIR": str(tmp_path / "batch_missing"),
        }
    )
    missing_client = missing_app.test_client()
    assert missing_client.get("/").status_code == 200
    assert missing_client.get("/dashboard").status_code == 200
    resp_503 = missing_client.post("/api/predict", json={col: 0.0 for col in train_model.FEATURE_NAMES})
    assert resp_503.status_code == 503

    # 2. Test Flask with trained artifacts
    app = flask_app_module.create_app(
        {
            "TESTING": True,
            "MODELS_DIR": str(models_dir),
            "DATABASE_PATH": str(tmp_path / "test_transactions.db"),
            "BATCH_OUTPUT_DIR": str(tmp_path / "batch_outputs"),
        }
    )
    client = app.test_client()

    for route in ["/", "/dashboard", "/predict", "/history", "/model-performance", "/analytics", "/about", "/health"]:
        r = client.get(route)
        assert r.status_code == 200, f"Route {route} failed with {r.status_code}"

    # Invalid input rejection
    bad_resp = client.post("/api/predict", json={"Time": -5, "Amount": 10})
    assert bad_resp.status_code == 400

    # Valid single transaction prediction using real sample from metadata
    sample_payload = reloaded_meta["sample_transactions"][0]["features"]
    ok_resp = client.post("/api/predict", json=sample_payload)
    assert ok_resp.status_code == 200
    body = ok_resp.get_json()
    assert body["prediction_label"] in {"Genuine", "Fraudulent"}
    assert "fraud_score" in body

    # Batch CSV test: ensure Class column is optional and NEVER alters prediction
    batch_df = df[train_model.FEATURE_NAMES].iloc[:6].copy()
    csv_no_class = batch_df.to_csv(index=False).encode("utf-8")
    r_no_class = client.post(
        "/api/predict-batch",
        data={"file": (io.BytesIO(csv_no_class), "batch_no_class.csv")},
        content_type="multipart/form-data",
    )
    assert r_no_class.status_code == 200
    j1 = r_no_class.get_json()

    batch_with_flipped_class = batch_df.copy()
    batch_with_flipped_class["Class"] = 1
    csv_with_class = batch_with_flipped_class.to_csv(index=False).encode("utf-8")
    r_with_class = client.post(
        "/api/predict-batch",
        data={"file": (io.BytesIO(csv_with_class), "batch_with_class.csv")},
        content_type="multipart/form-data",
    )
    assert r_with_class.status_code == 200
    j2 = r_with_class.get_json()

    # Predictions must be identical regardless of Class column
    scores_1 = [row["Fraud Score"] for row in j1["preview"]]
    scores_2 = [row["Fraud Score"] for row in j2["preview"]]
    assert scores_1 == scores_2

    # Download generated CSV
    dl = client.get(j1["download_url"])
    assert dl.status_code == 200
    assert b"Transaction ID" in dl.data and b"Fraud Score" in dl.data

    # Download sample test CSV endpoint
    sample_dl = client.get("/api/sample-batch-csv")
    assert sample_dl.status_code == 200
    assert "attachment" in sample_dl.headers.get("Content-Disposition", "")
    assert b"Time" in sample_dl.data and b"Amount" in sample_dl.data

    # Analytics & History reflect persisted records (1 single + 6 + 6 = 13)
    analytics_json = client.get("/api/analytics-data").get_json()
    assert analytics_json["prediction_counts"]["total"] == 13

    hist_resp = client.get("/history?sort_by=transaction_amount&sort_dir=desc")
    assert hist_resp.status_code == 200
    assert b"BATCH-" in hist_resp.data

    clear_resp = client.post("/api/history/clear")
    assert clear_resp.status_code == 200
    analytics_after = client.get("/api/analytics-data").get_json()
    assert analytics_after["prediction_counts"]["total"] == 0

    # Default upload limit supports large datasets (e.g. 150 MB creditcard.csv)
    assert app.config["MAX_CONTENT_LENGTH"] >= 500 * 1024 * 1024

    # Semicolon-delimited CSV with UTF-8 BOM, whitespace, and lowercase headers
    messy_df = batch_df.iloc[:3].copy()
    messy_df.columns = [f" {c.lower()} " for c in messy_df.columns]
    csv_semicolon_bom = ("\ufeff" + messy_df.to_csv(index=False, sep=";")).encode("utf-8")
    r_semicolon = client.post(
        "/api/predict-batch",
        data={"file": (io.BytesIO(csv_semicolon_bom), "batch_semicolon.CSV")},
        content_type="multipart/form-data",
    )
    assert r_semicolon.status_code == 200
    j_semi = r_semicolon.get_json()
    assert j_semi["total_rows"] == 3
    assert [row["Fraud Score"] for row in j_semi["preview"]] == scores_1[:3]

    # Excel .xlsx batch upload
    xlsx_buf = io.BytesIO()
    batch_df.iloc[:3].to_excel(xlsx_buf, index=False)
    xlsx_buf.seek(0)
    r_xlsx = client.post(
        "/api/predict-batch",
        data={"file": (xlsx_buf, "batch_sample.xlsx")},
        content_type="multipart/form-data",
    )
    assert r_xlsx.status_code == 200
    j_xlsx = r_xlsx.get_json()
    assert j_xlsx["total_rows"] == 3
    assert [row["Fraud Score"] for row in j_xlsx["preview"]] == scores_1[:3]

    # 413 RequestEntityTooLarge returns structured JSON on /api/predict-batch
    tiny_limit_app = flask_app_module.create_app(
        {
            "TESTING": True,
            "MODELS_DIR": str(models_dir),
            "DATABASE_PATH": str(tmp_path / "tiny_limit.db"),
            "BATCH_OUTPUT_DIR": str(tmp_path / "tiny_batch"),
            "MAX_CONTENT_LENGTH": 100,
        }
    )
    tiny_client = tiny_limit_app.test_client()
    r_413 = tiny_client.post(
        "/api/predict-batch",
        data={"file": (io.BytesIO(csv_no_class), "too_large.csv")},
        content_type="multipart/form-data",
    )
    assert r_413.status_code == 413
    assert r_413.is_json
    assert "too large" in r_413.get_json()["error"].lower()
