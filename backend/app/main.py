from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.config import settings
from app.database.connection import init_db
from app.api.routes import upload, datasets, chat, training, diagnostics


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager - runs on startup and shutdown."""
    # Startup
    print("🚀 Starting AI For AI Platform...")
    init_db()
    print("✅ Database initialized")
    yield
    # Shutdown
    print("👋 Shutting down AI For AI Platform...")


# Create FastAPI application
app = FastAPI(
    title="AI For AI",
    description="Intelligent end-to-end ML platform - Your ML Model Doctor",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(upload.router)
app.include_router(datasets.router)
app.include_router(chat.router)
app.include_router(training.router)
app.include_router(diagnostics.router)


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "AI For AI",
        "description": "Intelligent ML Platform - Your Model Doctor",
        "version": "1.0.0",
        "endpoints": {
            "upload": "/api/upload",
            "datasets": "/api/datasets",
            "chat": "/ws/chat",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "ai-for-ai-backend"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
