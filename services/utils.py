import os
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def sanitize_filename(filename: str) -> str:
    return secure_filename(filename)


def ensure_directories():
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("uploads/raw", exist_ok=True)
    os.makedirs("uploads/processed", exist_ok=True)
    os.makedirs("uploads/predictions", exist_ok=True)
    os.makedirs("models", exist_ok=True)