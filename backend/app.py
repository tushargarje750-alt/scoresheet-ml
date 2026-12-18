"""
app.py — FastAPI application.
Start with:  uvicorn app:app --reload
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from config import ALLOWED_ORIGINS

app = FastAPI(
    title="ScoreSheet ML",
    description="Upload a labeled CSV to compare classifiers and clustering methods.",
    version="1.1.0",
)

# Any localhost port for development, plus the origins named in ALLOWED_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["POST"],
    allow_headers=["*"],
)

app.include_router(router)
