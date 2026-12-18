"""
api/routes.py — FastAPI router.
Exposes POST /analyze for the frontend to upload a CSV and get results.
"""

import logging
import os
import shutil
import tempfile

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from config import MAX_UPLOAD_BYTES
from core.pipeline import run_pipeline
from data.loader import DatasetError

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/analyze")
def analyze(
    file: UploadFile = File(..., description="CSV dataset file"),
    target_col: str | None = Form(None, description="Target column name (optional; defaults to last column)"),
) -> dict:
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")
    if (file.size or 0) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Use a file smaller than {MAX_UPLOAD_BYTES // 1024**2} MB.")

    try:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "upload.csv")
            with open(path, "wb") as output:
                shutil.copyfileobj(file.file, output)
            return run_pipeline(csv_path=path, target_col=target_col or None)
    except DatasetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Pipeline failed")
        raise HTTPException(status_code=500, detail="Analysis failed. Check the server logs.") from exc
