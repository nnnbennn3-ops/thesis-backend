from contextlib import asynccontextmanager
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from src.configs.config import settings
from src.configs.seeder import seed_cefr_levels
from src.controllers import (
    SpeakingAssessmentController,
    WritingAssessmentController,
    HistoryController,
)
from src.payloads.responses.CommonResponse import payload_response


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle event: Berjalan saat server startup dan shutdown."""
    print("=" * 60)
    print(f"🚀 Memulai {settings.PROJECT_NAME} v{settings.VERSION}")
    print(f"🔧 Device Aktif: {settings.DEVICE.upper()}")
    print(f"📁 Direktori Weights: {settings.WEIGHTS_DIR}")
    print("=" * 60)
    seed_cefr_levels()
    yield
    print("🛑 Mematikan server...")


# Inisialisasi Aplikasi FastAPI
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Backend Microservice Penilaian Otomatis Kemampuan Berbicara dan Menulis Bahasa Inggris berbasis RoBERTa dan Whisper SOTA.",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Konfigurasi CORS (Cross-Origin Resource Sharing) agar bisa diakses oleh Mobile Flutter & Web
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mendaftarkan Router Controller
app.include_router(WritingAssessmentController.router, prefix="/api")
app.include_router(SpeakingAssessmentController.router, prefix="/api")
app.include_router(HistoryController.router, prefix="/api")


@app.get("/", status_code=status.HTTP_200_OK, tags=["System Health"])
def root():
    """Root endpoint untuk memeriksa server aktif."""
    return payload_response(
        status_code=status.HTTP_200_OK,
        message=f"Welcome to {settings.PROJECT_NAME}!",
        data={
            "version": settings.VERSION,
            "device": settings.DEVICE,
            "docs": "/docs",
        },
    )


@app.get("/health", status_code=status.HTTP_200_OK, tags=["System Health"])
def health_check():
    """Health check endpoint untuk monitoring."""
    return payload_response(
        status_code=status.HTTP_200_OK,
        message="Service is healthy and ready to process requests.",
        data={"status": "UP"},
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
