from fastapi import FastAPI, HTTPException
from sqlalchemy import text

from .database import engine
from .api.projects import router as projects_router
from .api.uploads import router as uploads_router
from .api.jobs import router as jobs_router
from .api.transcripts import router as transcripts_router
from .api.translations import router as translations_router
from .api.voices import router as voices_router, catalog_router as voice_catalog_router
from .api.exports import router as exports_router
from .api.previews import router as previews_router


app = FastAPI(
    title="VOXDUB STUDIO API",
    description="AI Video Dubbing Studio Backend",
    version="1.0.0",
)


app.include_router(projects_router)
app.include_router(uploads_router)
app.include_router(jobs_router)
app.include_router(transcripts_router)
app.include_router(translations_router)
app.include_router(voices_router)
app.include_router(voice_catalog_router)
app.include_router(exports_router)
app.include_router(previews_router)


@app.get("/")
def root():
    return {
        "app": "VOXDUB STUDIO",
        "message": "Backend is running",
        "version": "1.0.0",
    }


@app.get("/api/health")
def health_check():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "connected",
            "application": "VOXDUB STUDIO",
        }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Database connection failed",
        ) from exc
