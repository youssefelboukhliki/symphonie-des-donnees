import os
from werkzeug.utils import secure_filename


def save_uploaded_file(file, upload_folder):

    if not file:
        raise ValueError("No file provided")

    filename = secure_filename(file.filename)

    filepath = os.path.join(upload_folder, filename)

    file.save(filepath)

    return {
        "filename": filename,
        "filepath": filepath
    }