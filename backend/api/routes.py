"""
api/routes.py — FastAPI router.
Exposes POST /analyze for the frontend to upload a CSV and get results.
"""

import tempfile
import os
import shutil
import logging

from fastapi import APIRouter, File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from core.pipeline import run_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/analyze")
def analyze(
    file: UploadFile = File(..., description="CSV dataset file"),
    target_col: str  = Form(None, description="Target column name (optional; defaults to last column)"),
):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")

    try:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "upload.csv")
            with open(path, "wb") as output:
                shutil.copyfileobj(file.file, output)
            result = run_pipeline(csv_path=path, target_col=target_col or None)
        return JSONResponse(content=result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Pipeline failed")
        raise HTTPException(status_code=500, detail="Analysis failed. Check the server logs.") from exc
