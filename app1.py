import os
import uuid
import logging
from functools import wraps
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory,
    abort,
    make_response,
    session,
    redirect,
    url_for,
    flash
)
from werkzeug.utils import secure_filename
from werkzeug.exceptions import HTTPException

from config import Config
from services.prediction_service import process_full_prediction_pipeline
from services.clustering_service import segment_and_cluster_image
from services.evaluation_service import get_or_create_evaluation
from services.history_service import get_all_history, get_prediction_by_id, IMAGES_DIR, sanitize_id
from services.retinal_service import RetinalModelManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize Flask application
app = Flask(__name__)
app.config.from_object(Config)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.jinja_env.auto_reload = True
Config.init_app(app)


def login_required(f):
    """Protects routes requiring authenticated user session."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("user") and not app.config.get("TESTING"):
            next_url = request.url if request.method == "GET" else None
            return redirect(url_for("login", next=next_url, auth_required=1))
        return f(*args, **kwargs)
    return decorated_function


@app.context_processor
def inject_current_user():
    """Injects current_user into all Jinja templates dynamically."""
    return {"current_user": session.get("user")}


# Preload TensorFlow Graph into Singleton Manager at startup
try:
    if os.path.exists(Config.MODEL_PATH):
        RetinalModelManager(model_path=Config.MODEL_PATH)
        logger.info("TensorFlow Model Manager preloaded successfully into application singleton.")
except Exception as e:
    logger.warning(f"Model preloading deferred: {e}")


def allowed_file(filename: str) -> bool:
    """Validates uploaded file against allowed image extensions."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


@app.after_request
def add_security_headers(response):
    """Applies modern HTTP security headers and ensures fresh frontend assets on refresh."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


# Centralized Error Handlers
@app.errorhandler(400)
def handle_bad_request(e):
    if request.path.startswith("/api") or request.is_json or request.path == "/predict":
        return jsonify({"status": "error", "error_code": 400, "message": "Bad request. Please verify submitted parameters."}), 400
    return render_template("index1.html", error="Bad request: Invalid data submitted."), 400


@app.errorhandler(403)
def handle_forbidden(e):
    if request.path.startswith("/api") or request.is_json:
        return jsonify({"status": "error", "error_code": 403, "message": "Access forbidden."}), 403
    return render_template("index1.html", error="Access forbidden."), 403


@app.errorhandler(404)
def handle_not_found(e):
    if request.path.startswith("/api") or request.is_json:
        return jsonify({"status": "error", "error_code": 404, "message": "Requested resource was not found."}), 404
    return render_template("index1.html", error="Page or record not found."), 404


@app.errorhandler(413)
def handle_payload_too_large(e):
    msg = f"Uploaded file exceeds the maximum allowed size limit of {Config.MAX_CONTENT_LENGTH // (1024*1024)}MB."
    if request.path.startswith("/api") or request.is_json or request.path == "/predict":
        return jsonify({"status": "error", "error_code": 413, "message": msg}), 413
    return render_template("index1.html", error=msg), 413


@app.errorhandler(500)
def handle_internal_server_error(e):
    logger.error(f"Internal server error: {e}", exc_info=True)
    if request.path.startswith("/api") or request.is_json or request.path == "/predict":
        return jsonify({"status": "error", "error_code": 500, "message": "An internal server error occurred."}), 500
    return render_template("index1.html", error="An internal server error occurred. Please contact the administrator."), 500


# Application Routes
@app.route("/")
@app.route("/first")
def first():
    return render_template("first.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    from services.db_service import db_manager

    next_url = request.args.get("next") or request.form.get("next")
    auth_required = request.args.get("auth_required")
    error = None

    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()

        if not email or not password:
            error = "Please provide both email address and password."
        else:
            user = db_manager.authenticate_user(email, password)
            if user:
                session["user"] = user
                logger.info(f"User '{email}' ({user['role']}) logged in successfully.")
                if next_url and next_url.startswith("/") and not next_url.startswith("//"):
                    return redirect(next_url)
                return redirect(url_for("dashboard"))
            else:
                error = "Invalid email or password. Please verify your credentials."

    message = None
    if auth_required and not error:
        message = "Please sign in to access the patient screening portal."

    return render_template("login.html", message=message, error=error, next_url=next_url)


@app.route("/register", methods=["GET", "POST"])
def register():
    from services.db_service import db_manager

    error = None
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        role = request.form.get("role", "patient").strip() or "patient"

        if not name or not email or not password:
            error = "All fields are required to register an account."
        elif len(password) < 8:
            error = "Password must be at least 8 characters long."
        elif db_manager.get_user_by_email(email):
            error = "An account with this email address already exists. Please sign in."
        else:
            user = db_manager.create_user(name=name, email=email, password=password, role=role)
            if user:
                session["user"] = user
                logger.info(f"New user '{name}' ({email}) registered and logged in.")
                return redirect(url_for("dashboard"))
            else:
                error = "Could not register user. Please try again."

    return render_template("register.html", error=error)


@app.route("/forgot-password")
def forgot_password():
    return render_template("forgot_password.html")


@app.route("/dashboard")
@login_required
def dashboard():
    """Smart dashboard routing based on authenticated user role."""
    user = session.get("user", {})
    user_email = user.get("email")
    is_admin = user.get("role") in ("admin", "superadmin")

    if is_admin:
        from services.db_service import db_manager
        stats = db_manager.get_admin_dashboard_stats()
        return render_template("admin_dashboard.html", stats=stats)

    # Isolated Patient Dashboard
    records, total_records, _ = get_all_history(
        page=1,
        per_page=5,
        user_email=user_email,
        is_admin=False
    )
    return render_template(
        "patient_portal.html",
        records=records,
        total_records=total_records
    )


@app.route("/admin")
@app.route("/admin-dashboard")
@login_required
def admin_dashboard():
    """Explicit Super Admin Command Center route."""
    from services.db_service import db_manager
    stats = db_manager.get_admin_dashboard_stats()
    return render_template("admin_dashboard.html", stats=stats)


@app.route("/patient-portal")
@login_required
def patient_portal():
    """Explicit Patient Portal route."""
    user = session.get("user", {})
    user_email = user.get("email")
    records, total_records, _ = get_all_history(
        page=1,
        per_page=5,
        user_email=user_email,
        is_admin=False
    )
    return render_template(
        "patient_portal.html",
        records=records,
        total_records=total_records
    )


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    """Handles patient and admin profile display, name/email editing, and secure password changes."""
    from services.db_service import db_manager

    user = session.get("user", {})
    success_msg = None
    error_msg = None

    if request.method == "POST":
        action = request.form.get("action")

        if action == "update_profile":
            new_name = request.form.get("name", "").strip()
            new_email = request.form.get("email", "").strip()
            old_email = user.get("email", "")

            ok, msg = db_manager.update_user_profile(old_email=old_email, new_name=new_name, new_email=new_email)
            if ok:
                user["name"] = new_name
                user["email"] = new_email
                session["user"] = user
                session.modified = True
                success_msg = msg
            else:
                error_msg = msg

        elif action == "update_password":
            current_pwd = request.form.get("current_password", "").strip()
            new_pwd = request.form.get("new_password", "").strip()
            confirm_pwd = request.form.get("confirm_password", "").strip()

            if new_pwd != confirm_pwd:
                error_msg = "New password and confirmation do not match."
            else:
                ok, msg = db_manager.update_user_password(
                    email=user.get("email", ""),
                    current_password=current_pwd,
                    new_password=new_pwd
                )
                if ok:
                    success_msg = msg
                else:
                    error_msg = msg

    return render_template("profile.html", success_msg=success_msg, error_msg=error_msg)


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    """Handles patient and admin profile updates and secure password changes."""
    from services.db_service import db_manager

    user = session.get("user", {})
    success_msg = None
    error_msg = None

    if request.method == "POST":
        action = request.form.get("action")

        if action == "update_profile":
            new_name = request.form.get("name", "").strip()
            new_email = request.form.get("email", "").strip()
            old_email = user.get("email", "")

            ok, msg = db_manager.update_user_profile(old_email=old_email, new_name=new_name, new_email=new_email)
            if ok:
                user["name"] = new_name
                user["email"] = new_email
                session["user"] = user
                session.modified = True
                success_msg = msg
            else:
                error_msg = msg

        elif action == "update_password":
            current_pwd = request.form.get("current_password", "").strip()
            new_pwd = request.form.get("new_password", "").strip()
            confirm_pwd = request.form.get("confirm_password", "").strip()

            if new_pwd != confirm_pwd:
                error_msg = "New password and confirmation do not match."
            else:
                ok, msg = db_manager.update_user_password(
                    email=user.get("email", ""),
                    current_password=current_pwd,
                    new_password=new_pwd
                )
                if ok:
                    success_msg = msg
                else:
                    error_msg = msg

    return render_template("settings.html", success_msg=success_msg, error_msg=error_msg)


@app.route("/logout")
def logout():
    session.pop("user", None)
    session.clear()
    return render_template("login.html", message="You have been signed out safely.")


@app.route("/chart")
def chart():
    eval_data = get_or_create_evaluation(model_path=Config.MODEL_PATH)
    return render_template("chart.html", eval_data=eval_data)


@app.route("/api/evaluation")
def api_evaluation():
    """Returns dynamic model evaluation and validation statistics."""
    eval_data = get_or_create_evaluation(model_path=Config.MODEL_PATH)
    return jsonify(eval_data)


@app.route("/history", endpoint="history")
@app.route("/history", endpoint="history_page")
@login_required
def history_page():
    """Renders paginated historical predictions list, strictly isolated per user."""
    page = request.args.get("page", 1, type=int)
    search_q = request.args.get("q", None, type=str)
    user = session.get("user", {})
    user_email = user.get("email")
    is_admin = user.get("role") in ("admin", "superadmin")

    records, total_records, total_pages = get_all_history(
        page=page,
        per_page=10,
        search_query=search_q,
        user_email=user_email,
        is_admin=is_admin
    )
    return render_template(
        "history.html",
        records=records,
        current_page=page,
        total_records=total_records,
        total_pages=total_pages,
        search_query=search_q
    )


@app.route("/report/<prediction_id>", endpoint="report")
@app.route("/report/<prediction_id>", endpoint="report_page")
@login_required
def report_page(prediction_id):
    """Renders printable clinical report for a specific prediction."""
    rec = get_prediction_by_id(prediction_id)
    if not rec:
        return render_template("index1.html", error=f"Prediction record '{prediction_id}' not found."), 404
    return render_template("report.html", record=rec)


@app.route("/history/images/<prediction_id>/<filename>")
def serve_history_image(prediction_id, filename):
    """Safely serves archived historical images."""
    safe_pred_id = sanitize_id(prediction_id)
    pred_dir = os.path.join(IMAGES_DIR, safe_pred_id)
    if not os.path.exists(pred_dir):
        abort(404)
    return send_from_directory(pred_dir, secure_filename(filename))


@app.route("/api/history")
@login_required
def api_history():
    """Returns JSON array of past prediction records isolated by user."""
    page = request.args.get("page", 1, type=int)
    user = session.get("user", {})
    user_email = user.get("email")
    is_admin = user.get("role") in ("admin", "superadmin")

    records, total_records, total_pages = get_all_history(
        page=page,
        per_page=20,
        user_email=user_email,
        is_admin=is_admin
    )
    return jsonify({
        "records": records,
        "total_records": total_records,
        "total_pages": total_pages,
        "page": page
    })


@app.route("/upload")
@login_required
def upload():
    return render_template("index1.html")


@app.route("/success", methods=["POST"])
@login_required
def success():
    """Handles manual clustering from the clustering page."""
    try:
        k = request.form.get("cluster", 3)
        f = request.files.get("file")
        if not f or f.filename == "":
            return render_template("index1.html", error="Please upload a valid image.")

        filename = secure_filename(f.filename)
        temp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"clust_{uuid.uuid4().hex[:8]}_{filename}")
        f.save(temp_path)

        segment_and_cluster_image(
            image_path=temp_path,
            output_dir=app.config["UPLOAD_FOLDER"],
            n_clusters=int(k)
        )

        if os.path.exists(temp_path) and temp_path != os.path.join(app.config["UPLOAD_FOLDER"], "orig_image.jpg"):
            try:
                os.remove(temp_path)
            except Exception:
                pass

        return render_template("success.html")
    except Exception as e:
        logger.error(f"Error in /success clustering route: {str(e)}", exc_info=True)
        return render_template("index1.html", error=f"Clustering error: {str(e)}")


@app.route("/index")
@login_required
def index():
    """Renders the primary multi-modal prediction and analysis interface."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    """Handles real-time multi-modal risk prediction requests."""
    temp_path = None
    try:
        if "file" not in request.files:
            return jsonify({
                "status": "error",
                "error_type": "missing_file",
                "message": "No retinal fundus image file provided in request."
            }), 400

        f = request.files["file"]
        if f.filename == "":
            return jsonify({
                "status": "error",
                "error_type": "empty_filename",
                "message": "No file selected for upload."
            }), 400

        if not allowed_file(f.filename):
            return jsonify({
                "status": "error",
                "error_type": "invalid_extension",
                "message": "Only JPG, JPEG, and PNG image files are supported."
            }), 400

        safe_orig_name = secure_filename(f.filename)
        unique_prefix = f"upload_{uuid.uuid4().hex[:8]}_"
        temp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{unique_prefix}{safe_orig_name}")
        f.save(temp_path)

        # Collect clinical form fields
        form_data = request.form.to_dict()
        user_email = session.get("user", {}).get("email") if session.get("user") else None

        # Run multi-modal prediction pipeline
        success_flag, result = process_full_prediction_pipeline(
            form_data=form_data,
            image_path=temp_path,
            output_static_dir=app.config["UPLOAD_FOLDER"],
            model_path=Config.MODEL_PATH,
            user_email=user_email
        )

        status_code = 200 if success_flag else 400
        return jsonify(result), status_code

    except Exception as e:
        logger.error(f"Unhandled exception in /predict: {str(e)}", exc_info=True)
        return jsonify({
            "status": "error",
            "error_type": "server_error",
            "message": "An error occurred during prediction processing."
        }), 500

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


if __name__ == "__main__":
    # Watch all backend Python files and services for instant auto-reload
    extra_dirs = ["services", "templates", "static"]
    extra_files = [
        os.path.join(Config.ROOT_DIR, "config.py"),
        os.path.join(Config.ROOT_DIR, ".env")
    ]
    for extra_dir in extra_dirs:
        dir_path = os.path.join(Config.ROOT_DIR, extra_dir)
        if os.path.exists(dir_path):
            for dirname, dirs, files in os.walk(dir_path):
                for filename in files:
                    if filename.endswith((".py", ".html", ".css", ".js", ".env")):
                        extra_files.append(os.path.join(dirname, filename))

    logger.info("Starting RetinaHealth AI Flask server with hot auto-reload enabled...")
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=True,
        extra_files=extra_files
    )