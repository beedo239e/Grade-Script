import os
import mimetypes
from fastapi import FastAPI

# Windows registries often map .js to text/plain, which browsers refuse for module scripts.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.database.session import engine, Base, run_migrations
from app.api.routes import router as api_router
from app.services.handwriting.ocr_engine import handwriting_service
from app.services.grading.engine import grading_engine

# Initialize SQLite tables and migrations
Base.metadata.create_all(bind=engine)
run_migrations()

app = FastAPI(
    title="Grade Script API",
    description="Deep Learning Handwritten Exam Evaluation API with Microsoft TrOCR & Sentence Transformers",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static file serving for uploads (page previews, crops)
UPLOAD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "uploads"))
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

# Include API routes
app.include_router(api_router, prefix="/api")

@app.on_event("startup")
async def startup_event():
    # Models will be lazily loaded or warmed up asynchronously in the background
    pass

@app.get("/api/health")

def health_check():
    return {
        "status": "healthy",
        "ocr_device": handwriting_service.device,
        "ocr_loaded": handwriting_service._loaded,
        "grading_loaded": grading_engine._embedder_loaded,
        "ocr_mode": handwriting_service.mode,
        "ocr_engines": list(handwriting_service.engines.keys()),
        "ocr_errors": handwriting_service.errors,
        "ocr_engine": os.environ.get("GRADESCRIPT_OCR_ENGINE", "local"),
        "grader": os.environ.get("GRADESCRIPT_GRADER", "local"),
        "gemini": __import__("app.services.llm.gemini", fromlist=["key_status"]).key_status(),
    }


# Serve the built React app from the same server (one command to run the whole demo).
FRONTEND_DIST = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist"))
if os.path.isdir(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
