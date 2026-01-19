import os
import shutil
import uuid
from pathlib import Path
from typing import Optional
from app.config import settings


class StorageService:
    """Local filesystem storage service for uploaded files."""
    
    def __init__(self, base_path: Optional[str] = None):
        self.base_path = Path(base_path or settings.STORAGE_PATH)
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Create necessary storage directories."""
        directories = ["uploads", "models", "artifacts"]
        for directory in directories:
            (self.base_path / directory).mkdir(parents=True, exist_ok=True)
    
    def save_file(self, file_content: bytes, filename: str, subfolder: str = "uploads") -> str:
        """
        Save a file to storage.
        
        Args:
            file_content: File bytes to save
            filename: Original filename
            subfolder: Subdirectory to save in (uploads, models, artifacts)
            
        Returns:
            Unique file path where file was saved
        """
        # Generate unique filename to avoid collisions
        unique_id = str(uuid.uuid4())[:8]
        safe_filename = self._sanitize_filename(filename)
        unique_filename = f"{unique_id}_{safe_filename}"
        
        file_path = self.base_path / subfolder / unique_filename
        file_path.write_bytes(file_content)
        
        return str(file_path)
    
    def get_file(self, file_path: str) -> bytes:
        """Read file from storage."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        return path.read_bytes()
    
    def delete_file(self, file_path: str) -> bool:
        """Delete file from storage."""
        path = Path(file_path)
        if path.exists():
            path.unlink()
            return True
        return False
    
    def file_exists(self, file_path: str) -> bool:
        """Check if file exists."""
        return Path(file_path).exists()
    
    def get_file_size(self, file_path: str) -> int:
        """Get file size in bytes."""
        return Path(file_path).stat().st_size
    
    def _sanitize_filename(self, filename: str) -> str:
        """Sanitize filename to prevent path traversal."""
        # Remove path separators and keep only the filename
        safe_name = os.path.basename(filename)
        # Replace problematic characters
        safe_name = safe_name.replace("..", "").replace("/", "_").replace("\\", "_")
        return safe_name


# Global storage instance
storage = StorageService()
