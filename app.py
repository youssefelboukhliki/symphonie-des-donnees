import os
import random
import joblib
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from services.db import get_connection
from services.utils import allowed_file, sanitize_filename, ensure_directories

app = Flask(__name__)
app.secret_key = "symphonie-secret-key"

RAW_UPLOAD_FOLDER = "uploads/raw"
PROCESSED_UPLOAD_FOLDER = "uploads/processed"
PREDICTIONS_FOLDER = "uploads/predictions"
MODELS_FOLDER = "models"
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

app.config["RAW_UPLOAD_FOLDER"] = RAW_UPLOAD_FOLDER
app.config["PROCESSED_UPLOAD_FOLDER"] = PROCESSED_UPLOAD_FOLDER
app.config["PREDICTIONS_FOLDER"] = PREDICTIONS_FOLDER
app.config["MODELS_FOLDER"] = MODELS_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

ensure_directories()
os.makedirs(MODELS_FOLDER, exist_ok=True)
os.makedirs(PREDICTIONS_FOLDER, exist_ok=True)


def log_action(action_type: str, target_id=None, details: str = ""):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO logs (action_type, target_id, details)
        VALUES (?, ?, ?)
        """,
        (action_type, target_id, details),
    )
    conn.commit()
    conn.close()


def split_files(file_ids):
    if not file_ids:
        return []

    shuffled = file_ids[:]
    random.shuffle(shuffled)
    total = len(shuffled)

    if total == 1:
        return [(shuffled[0], "train")]

    if total == 2:
        return [
            (shuffled[0], "train"),
            (shuffled[1], "test"),
        ]

    train_end = max(1, int(total * 0.7))
    val_end = train_end + max(1, int(total * 0.15))

    if val_end >= total:
        val_end = total - 1

    result = []

    for i, file_id in enumerate(shuffled):
        if i < train_end:
            split_type = "train"
        elif i < val_end:
            split_type = "validation"
        else:
            split_type = "test"
        result.append((file_id, split_type))

    return result


def extract_image_features(image_path):
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img_array = np.array(img)

        mean_r = float(np.mean(img_array[:, :, 0]))
        mean_g = float(np.mean(img_array[:, :, 1]))
        mean_b = float(np.mean(img_array[:, :, 2]))
        width, height = img.size

        return [mean_r, mean_g, mean_b, width, height]


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory("uploads", filename)


@app.route("/")
def index():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            f.id,
            f.filename,
            f.original_name,
            f.file_type,
            f.size,
            f.status,
            f.upload_date,
            m.category,
            m.description,
            m.tags
        FROM files f
        LEFT JOIN metadata m ON f.id = m.file_id
        ORDER BY f.id DESC
        LIMIT 5
    """)
    files = cursor.fetchall()

    cursor.execute("SELECT COUNT(*) AS total FROM files")
    total_files = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM datasets")
    total_datasets = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM dataset_versions")
    total_versions = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM models_registry")
    total_models = cursor.fetchone()["total"]

    cursor.execute("""
        SELECT accuracy
        FROM models_registry
        WHERE accuracy IS NOT NULL
        ORDER BY id DESC
        LIMIT 1
    """)
    last_model = cursor.fetchone()

    last_accuracy = None
    if last_model:
        last_accuracy = last_model["accuracy"]

    conn.close()

    return render_template(
        "index.html",
        files=files,
        total_files=total_files,
        total_datasets=total_datasets,
        total_versions=total_versions,
        total_models=total_models,
        last_accuracy=last_accuracy
    )
@app.route("/dashboard")
def dashboard():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) AS total FROM files")
    total_files = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM datasets")
    total_datasets = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM dataset_versions")
    total_versions = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM transformations")
    total_transformations = cursor.fetchone()["total"]

    cursor.execute("SELECT COUNT(*) AS total FROM models_registry")
    total_models = cursor.fetchone()["total"]

    cursor.execute("""
        SELECT status, COUNT(*) AS total
        FROM files
        GROUP BY status
        ORDER BY total DESC
    """)
    files_by_status = cursor.fetchall()

    cursor.execute("""
        SELECT
            COALESCE(m.category, 'Non catégorisé') AS category,
            COUNT(*) AS total
        FROM files f
        LEFT JOIN metadata m ON f.id = m.file_id
        GROUP BY COALESCE(m.category, 'Non catégorisé')
        ORDER BY total DESC
    """)
    files_by_category = cursor.fetchall()

    cursor.execute("""
        SELECT
            action_type,
            COUNT(*) AS total
        FROM logs
        GROUP BY action_type
        ORDER BY total DESC
    """)
    logs_by_action = cursor.fetchall()

    cursor.execute("""
        SELECT id, action_type, target_id, details, created_at
        FROM logs
        ORDER BY id DESC
        LIMIT 10
    """)
    recent_logs = cursor.fetchall()

    cursor.execute("""
        SELECT id, model_name, accuracy, trained_at
        FROM models_registry
        ORDER BY id DESC
        LIMIT 5
    """)
    recent_models = cursor.fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        total_files=total_files,
        total_datasets=total_datasets,
        total_versions=total_versions,
        total_transformations=total_transformations,
        total_models=total_models,
        files_by_status=files_by_status,
        files_by_category=files_by_category,
        logs_by_action=logs_by_action,
        recent_logs=recent_logs,
        recent_models=recent_models
    )


@app.route("/logs")
def logs():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, action_type, target_id, details, created_at
        FROM logs
        ORDER BY id DESC
    """)
    logs_list = cursor.fetchall()

    conn.close()
    return render_template("logs.html", logs=logs_list)


@app.route("/upload", methods=["GET", "POST"])
def upload_file():
    if request.method == "POST":
        if "file" not in request.files:
            flash("Aucun fichier envoyé.", "danger")
            return redirect(url_for("upload_file"))

        file = request.files["file"]
        category = request.form.get("category", "").strip()
        description = request.form.get("description", "").strip()
        tags = request.form.get("tags", "").strip()
        capture_date = request.form.get("capture_date", "").strip()

        if file.filename == "":
            flash("Veuillez choisir un fichier.", "danger")
            return redirect(url_for("upload_file"))

        if not allowed_file(file.filename):
            flash("Format non autorisé. Utilisez png, jpg, jpeg, gif, bmp ou webp.", "danger")
            return redirect(url_for("upload_file"))

        original_name = file.filename
        safe_name = sanitize_filename(original_name)

        filename = safe_name
        base_name, extension = os.path.splitext(safe_name)
        counter = 1
        save_path = os.path.join(app.config["RAW_UPLOAD_FOLDER"], filename)

        while os.path.exists(save_path):
            filename = f"{base_name}_{counter}{extension}"
            save_path = os.path.join(app.config["RAW_UPLOAD_FOLDER"], filename)
            counter += 1

        file.save(save_path)
        file_size = os.path.getsize(save_path)
        file_type = extension.replace(".", "").lower()

        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO files (
                filename,
                original_name,
                filepath_raw,
                filepath_processed,
                file_type,
                size,
                status,
                user_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                original_name,
                save_path,
                None,
                file_type,
                file_size,
                "uploaded",
                1,
            ),
        )

        file_id = cursor.lastrowid

        cursor.execute(
            """
            INSERT INTO metadata (
                file_id,
                category,
                description,
                tags,
                capture_date
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                file_id,
                category if category else None,
                description if description else None,
                tags if tags else None,
                capture_date if capture_date else None,
            ),
        )

        conn.commit()
        conn.close()

        log_action(
            action_type="UPLOAD_FILE",
            target_id=file_id,
            details=f"Fichier importé: {filename}",
        )

        flash("Fichier importé avec succès.", "success")
        return redirect(url_for("index"))

    return render_template("upload.html")


@app.route("/file/<int:file_id>")
def file_detail(file_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            f.id,
            f.filename,
            f.original_name,
            f.filepath_raw,
            f.filepath_processed,
            f.file_type,
            f.size,
            f.status,
            f.upload_date,
            m.category,
            m.description,
            m.tags,
            m.capture_date
        FROM files f
        LEFT JOIN metadata m ON f.id = m.file_id
        WHERE f.id = ?
    """, (file_id,))
    file = cursor.fetchone()

    cursor.execute("""
        SELECT
            id,
            transformation_type,
            output_path,
            transformation_date
        FROM transformations
        WHERE file_id = ?
        ORDER BY id DESC
    """, (file_id,))
    transformations = cursor.fetchall()

    conn.close()

    if not file:
        flash("Fichier introuvable.", "danger")
        return redirect(url_for("index"))

    raw_image_path = None
    processed_image_path = None

    if file["filepath_raw"]:
        raw_relative = file["filepath_raw"].replace("\\", "/").replace("uploads/", "")
        raw_image_path = url_for("uploaded_file", filename=raw_relative)

    if file["filepath_processed"]:
        processed_relative = file["filepath_processed"].replace("\\", "/").replace("uploads/", "")
        processed_image_path = url_for("uploaded_file", filename=processed_relative)

    return render_template(
        "file_detail.html",
        file=file,
        transformations=transformations,
        raw_image_path=raw_image_path,
        processed_image_path=processed_image_path
    )


@app.route("/process/<int:file_id>", methods=["POST"])
def process_file(file_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, filename, filepath_raw, status
        FROM files
        WHERE id = ?
    """, (file_id,))
    file = cursor.fetchone()

    if not file:
        conn.close()
        flash("Fichier introuvable.", "danger")
        return redirect(url_for("index"))

    raw_path = file["filepath_raw"]
    filename = file["filename"]
    old_status = file["status"]

    if not raw_path or not os.path.exists(raw_path):
        conn.close()
        flash("Fichier source introuvable sur le disque.", "danger")
        return redirect(url_for("file_detail", file_id=file_id))

    try:
        base_name, extension = os.path.splitext(filename)
        processed_filename = f"{base_name}_processed{extension}"
        processed_path = os.path.join(app.config["PROCESSED_UPLOAD_FOLDER"], processed_filename)

        with Image.open(raw_path) as img:
            img = img.convert("RGB")
            img = img.resize((256, 256))
            img.save(processed_path)

        cursor.execute("""
            UPDATE files
            SET filepath_processed = ?, status = ?
            WHERE id = ?
        """, (processed_path, "processed", file_id))

        cursor.execute("""
            INSERT INTO transformations (
                file_id,
                transformation_type,
                output_path
            )
            VALUES (?, ?, ?)
        """, (file_id, "resize_256x256", processed_path))

        conn.commit()
        conn.close()

        log_action(
            action_type="PROCESS_FILE",
            target_id=file_id,
            details=f"Transformation resize_256x256 appliquée à {filename}",
        )

        if old_status == "processed":
            flash("Le fichier a été retraité avec succès.", "success")
        else:
            flash("Fichier traité avec succès.", "success")

    except Exception as e:
        conn.close()
        flash(f"Erreur lors du traitement : {str(e)}", "danger")

    return redirect(url_for("file_detail", file_id=file_id))


@app.route("/datasets")
def datasets():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            d.id,
            d.name,
            d.description,
            d.created_at,
            COUNT(DISTINCT dv.id) AS versions_count
        FROM datasets d
        LEFT JOIN dataset_versions dv ON d.id = dv.dataset_id
        GROUP BY d.id
        ORDER BY d.id DESC
    """)
    datasets_list = cursor.fetchall()

    conn.close()
    return render_template("datasets.html", datasets=datasets_list)


@app.route("/datasets/create", methods=["GET", "POST"])
def create_dataset():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        description = request.form.get("description", "").strip()

        if not name:
            flash("Le nom du dataset est obligatoire.", "danger")
            return redirect(url_for("create_dataset"))

        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT id FROM datasets WHERE name = ?", (name,))
        existing = cursor.fetchone()
        if existing:
            conn.close()
            flash("Un dataset avec ce nom existe déjà.", "danger")
            return redirect(url_for("create_dataset"))

        cursor.execute("""
            INSERT INTO datasets (name, description)
            VALUES (?, ?)
        """, (name, description if description else None))
        dataset_id = cursor.lastrowid

        cursor.execute("""
            INSERT INTO dataset_versions (dataset_id, version_number, comment)
            VALUES (?, ?, ?)
        """, (dataset_id, 1, "Version initiale"))
        version_id = cursor.lastrowid

        cursor.execute("""
            SELECT id
            FROM files
            WHERE status = 'processed'
        """)
        processed_files = cursor.fetchall()
        processed_file_ids = [row["id"] for row in processed_files]

        assignments = split_files(processed_file_ids)

        for file_id, split_type in assignments:
            cursor.execute("""
                INSERT INTO dataset_files (dataset_version_id, file_id, split_type)
                VALUES (?, ?, ?)
            """, (version_id, file_id, split_type))

            cursor.execute("""
                UPDATE files
                SET status = 'assigned'
                WHERE id = ?
            """, (file_id,))

        conn.commit()
        conn.close()

        log_action(
            action_type="CREATE_DATASET",
            target_id=dataset_id,
            details=f"Dataset créé: {name} (version 1, {len(assignments)} fichiers)",
        )

        flash("Dataset créé avec succès.", "success")
        return redirect(url_for("dataset_detail", dataset_id=dataset_id))

    return render_template("create_dataset.html")


@app.route("/dataset/<int:dataset_id>")
def dataset_detail(dataset_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, name, description, created_at
        FROM datasets
        WHERE id = ?
    """, (dataset_id,))
    dataset = cursor.fetchone()

    if not dataset:
        conn.close()
        flash("Dataset introuvable.", "danger")
        return redirect(url_for("datasets"))

    cursor.execute("""
        SELECT
            id,
            version_number,
            comment,
            created_at
        FROM dataset_versions
        WHERE dataset_id = ?
        ORDER BY version_number DESC
    """, (dataset_id,))
    versions = cursor.fetchall()

    version_details = []

    for version in versions:
        cursor.execute("""
            SELECT
                df.id,
                df.split_type,
                f.id AS file_id,
                f.filename,
                f.original_name,
                f.file_type,
                f.status,
                f.filepath_processed,
                m.category
            FROM dataset_files df
            JOIN files f ON df.file_id = f.id
            LEFT JOIN metadata m ON f.id = m.file_id
            WHERE df.dataset_version_id = ?
            ORDER BY df.id DESC
        """, (version["id"],))
        files = cursor.fetchall()

        counts = {"train": 0, "validation": 0, "test": 0}
        for item in files:
            counts[item["split_type"]] += 1

        version_details.append({
            "version": version,
            "files": files,
            "counts": counts
        })

    conn.close()

    return render_template(
        "dataset_detail.html",
        dataset=dataset,
        version_details=version_details
    )


@app.route("/dataset/<int:dataset_id>/new-version", methods=["POST"])
def create_new_version(dataset_id):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, name
        FROM datasets
        WHERE id = ?
    """, (dataset_id,))
    dataset = cursor.fetchone()

    if not dataset:
        conn.close()
        flash("Dataset introuvable.", "danger")
        return redirect(url_for("datasets"))

    cursor.execute("""
        SELECT MAX(version_number) AS max_version
        FROM dataset_versions
        WHERE dataset_id = ?
    """, (dataset_id,))
    row = cursor.fetchone()
    next_version = (row["max_version"] or 0) + 1

    cursor.execute("""
        INSERT INTO dataset_versions (dataset_id, version_number, comment)
        VALUES (?, ?, ?)
    """, (dataset_id, next_version, f"Version {next_version} générée automatiquement"))
    version_id = cursor.lastrowid

    cursor.execute("""
        SELECT id
        FROM files
        WHERE status IN ('processed', 'assigned')
    """)
    available_files = cursor.fetchall()
    available_file_ids = [row["id"] for row in available_files]

    assignments = split_files(available_file_ids)

    for file_id, split_type in assignments:
        cursor.execute("""
            INSERT INTO dataset_files (dataset_version_id, file_id, split_type)
            VALUES (?, ?, ?)
        """, (version_id, file_id, split_type))

        cursor.execute("""
            UPDATE files
            SET status = 'assigned'
            WHERE id = ?
        """, (file_id,))

    conn.commit()
    conn.close()

    log_action(
        action_type="NEW_DATASET_VERSION",
        target_id=dataset_id,
        details=f"Nouvelle version créée: dataset {dataset['name']} -> v{next_version}",
    )

    flash(f"Nouvelle version v{next_version} créée avec succès.", "success")
    return redirect(url_for("dataset_detail", dataset_id=dataset_id))


@app.route("/training")
def training_page():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            d.id AS dataset_id,
            d.name AS dataset_name,
            dv.id AS version_id,
            dv.version_number,
            dv.created_at
        FROM datasets d
        JOIN dataset_versions dv ON d.id = dv.dataset_id
        ORDER BY d.id DESC, dv.version_number DESC
    """)
    versions = cursor.fetchall()

    cursor.execute("""
        SELECT
            mr.id,
            mr.model_name,
            mr.dataset_version_id,
            mr.accuracy,
            mr.model_path,
            mr.trained_at
        FROM models_registry mr
        ORDER BY mr.id DESC
    """)
    trained_models = cursor.fetchall()

    conn.close()
    return render_template("training.html", versions=versions, trained_models=trained_models)


@app.route("/training/run", methods=["POST"])
def run_training():
    dataset_version_id = request.form.get("dataset_version_id")

    if not dataset_version_id:
        flash("Veuillez sélectionner une version de dataset.", "danger")
        return redirect(url_for("training_page"))

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            dv.id AS version_id,
            dv.version_number,
            d.name AS dataset_name
        FROM dataset_versions dv
        JOIN datasets d ON dv.dataset_id = d.id
        WHERE dv.id = ?
    """, (dataset_version_id,))
    version_info = cursor.fetchone()

    if not version_info:
        conn.close()
        flash("Version de dataset introuvable.", "danger")
        return redirect(url_for("training_page"))

    cursor.execute("""
        SELECT
            f.filepath_processed,
            m.category
        FROM dataset_files df
        JOIN files f ON df.file_id = f.id
        LEFT JOIN metadata m ON f.id = m.file_id
        WHERE df.dataset_version_id = ?
          AND f.filepath_processed IS NOT NULL
          AND m.category IS NOT NULL
          AND TRIM(m.category) <> ''
    """, (dataset_version_id,))
    rows = cursor.fetchall()

    conn.close()

    if len(rows) < 4:
        flash("Pas assez de données. Ajoute au moins 4 images traitées et catégorisées, idéalement 2 par catégorie.", "danger")
        return redirect(url_for("training_page"))

    X = []
    y = []

    for row in rows:
        image_path = row["filepath_processed"]
        category = row["category"]

        if not image_path or not os.path.exists(image_path):
            continue

        try:
            features = extract_image_features(image_path)
            X.append(features)
            y.append(category.strip())
        except Exception:
            continue

    if len(X) < 4:
        flash("Pas assez d’images valides après lecture des fichiers.", "danger")
        return redirect(url_for("training_page"))

    unique_classes = list(set(y))
    if len(unique_classes) < 2:
        flash("Le training nécessite au moins 2 catégories différentes.", "danger")
        return redirect(url_for("training_page"))

    class_counts = {}
    for label in y:
        class_counts[label] = class_counts.get(label, 0) + 1

    for label, count in class_counts.items():
        if count < 2:
            flash(f"La catégorie '{label}' doit contenir au moins 2 images.", "danger")
            return redirect(url_for("training_page"))

    X = np.array(X)
    y = np.array(y)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
    except ValueError:
        flash("Répartition impossible. Ajoute plus d’images dans chaque catégorie.", "danger")
        return redirect(url_for("training_page"))

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))

    model_filename = f"model_dataset_v{version_info['version_id']}.joblib"
    model_path = os.path.join(app.config["MODELS_FOLDER"], model_filename)
    joblib.dump(model, model_path)

    conn = get_connection()
    cursor = conn.cursor()

    model_name = f"{version_info['dataset_name']}_v{version_info['version_number']}"

    cursor.execute("""
        INSERT INTO models_registry (
            model_name,
            dataset_version_id,
            accuracy,
            model_path
        )
        VALUES (?, ?, ?, ?)
    """, (
        model_name,
        int(dataset_version_id),
        accuracy,
        model_path
    ))

    model_id = cursor.lastrowid
    conn.commit()
    conn.close()

    log_action(
        action_type="TRAIN_MODEL",
        target_id=model_id,
        details=f"Modèle {model_name} entraîné avec accuracy={accuracy:.4f}",
    )

    flash(f"Modèle entraîné avec succès. Accuracy = {accuracy:.4f}", "success")
    return redirect(url_for("training_page"))


@app.route("/prediction", methods=["GET", "POST"])
def prediction_page():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            model_name,
            dataset_version_id,
            accuracy,
            model_path,
            trained_at
        FROM models_registry
        ORDER BY id DESC
    """)
    models = cursor.fetchall()
    conn.close()

    prediction_result = None
    selected_model = None
    preview_image_path = None

    if request.method == "POST":
        model_id = request.form.get("model_id")

        if not model_id:
            flash("Veuillez sélectionner un modèle.", "danger")
            return render_template(
                "prediction.html",
                models=models,
                prediction_result=prediction_result,
                selected_model=selected_model,
                preview_image_path=preview_image_path
            )

        if "file" not in request.files:
            flash("Aucun fichier envoyé.", "danger")
            return render_template(
                "prediction.html",
                models=models,
                prediction_result=prediction_result,
                selected_model=selected_model,
                preview_image_path=preview_image_path
            )

        file = request.files["file"]

        if file.filename == "":
            flash("Veuillez choisir une image.", "danger")
            return render_template(
                "prediction.html",
                models=models,
                prediction_result=prediction_result,
                selected_model=selected_model,
                preview_image_path=preview_image_path
            )

        if not allowed_file(file.filename):
            flash("Format non autorisé pour la prédiction.", "danger")
            return render_template(
                "prediction.html",
                models=models,
                prediction_result=prediction_result,
                selected_model=selected_model,
                preview_image_path=preview_image_path
            )

        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT
                id,
                model_name,
                accuracy,
                model_path,
                trained_at
            FROM models_registry
            WHERE id = ?
        """, (model_id,))
        selected_model = cursor.fetchone()
        conn.close()

        if not selected_model:
            flash("Modèle introuvable.", "danger")
            return render_template(
                "prediction.html",
                models=models,
                prediction_result=prediction_result,
                selected_model=selected_model,
                preview_image_path=preview_image_path
            )

        model_path = selected_model["model_path"]
        if not model_path or not os.path.exists(model_path):
            flash("Le fichier du modèle est introuvable sur le disque.", "danger")
            return render_template(
                "prediction.html",
                models=models,
                prediction_result=prediction_result,
                selected_model=selected_model,
                preview_image_path=preview_image_path
            )

        original_name = file.filename
        safe_name = sanitize_filename(original_name)

        filename = safe_name
        base_name, extension = os.path.splitext(safe_name)
        counter = 1
        save_path = os.path.join(app.config["PREDICTIONS_FOLDER"], filename)

        while os.path.exists(save_path):
            filename = f"{base_name}_{counter}{extension}"
            save_path = os.path.join(app.config["PREDICTIONS_FOLDER"], filename)
            counter += 1

        try:
            file.save(save_path)

            features = extract_image_features(save_path)
            model = joblib.load(model_path)
            prediction = model.predict([features])[0]

            prediction_result = str(prediction)
            preview_relative = save_path.replace("\\", "/").replace("uploads/", "")
            preview_image_path = url_for("uploaded_file", filename=preview_relative)

            log_action(
                action_type="PREDICT_IMAGE",
                target_id=selected_model["id"],
                details=f"Prédiction avec modèle {selected_model['model_name']} -> {prediction_result}",
            )

            flash("Prédiction effectuée avec succès.", "success")

        except Exception as e:
            flash(f"Erreur lors de la prédiction : {str(e)}", "danger")

    return render_template(
        "prediction.html",
        models=models,
        prediction_result=prediction_result,
        selected_model=selected_model,
        preview_image_path=preview_image_path
    )


@app.errorhandler(413)
def too_large_file(error):
    flash("Fichier trop volumineux. Taille max : 10 MB.", "danger")
    return redirect(url_for("upload_file"))


if __name__ == "__main__":
    app.run(debug=True)