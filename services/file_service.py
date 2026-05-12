import os
from services.utils import sanitize_filename


def save_uploaded_file_with_unique_name(file, upload_folder):
    if not file:
        raise ValueError("Aucun fichier reçu.")

    original_name = file.filename
    safe_name = sanitize_filename(original_name)

    filename = safe_name
    base_name, extension = os.path.splitext(safe_name)
    counter = 1
    save_path = os.path.join(upload_folder, filename)

    while os.path.exists(save_path):
        filename = f"{base_name}_{counter}{extension}"
        save_path = os.path.join(upload_folder, filename)
        counter += 1

    file.save(save_path)

    return {
        "filename": filename,
        "original_name": original_name,
        "save_path": save_path,
        "extension": extension,
        "file_size": os.path.getsize(save_path),
        "file_type": extension.replace(".", "").lower()
    }