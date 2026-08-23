import os
import secrets

# Load .env file into os.environ if present
_env_file = os.path.join(os.path.abspath(os.path.dirname(__file__)), ".env")
try:
    from dotenv import load_dotenv
    if os.path.exists(_env_file):
        load_dotenv(_env_file, override=False)
except ImportError:
    pass

if os.path.exists(_env_file):
    try:
        with open(_env_file, "r", encoding="utf-8") as _f:
            for _line in _f:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _v = _line.split("=", 1)
                    _v = _v.strip().strip("'").strip('"')
                    os.environ.setdefault(_k.strip(), _v)
    except Exception:
        pass


class Config:
    """Base application configuration loaded from environment variables."""

    # Base Paths
    ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
    STATIC_DIR = os.path.join(ROOT_DIR, "static")
    UPLOAD_FOLDER = os.path.join(STATIC_DIR, "images")
    HISTORY_DIR = os.path.join(ROOT_DIR, "history")
    MODEL_PATH = os.path.join(ROOT_DIR, "retrained_graph.pb")
    LABELS_PATH = os.path.join(ROOT_DIR, "retrained_labels.txt")
    EVALUATION_DIR = os.path.join(ROOT_DIR, "model_evaluation")

    # Database Connection (Loaded strictly from .env)
    DATABASE_URL = os.environ.get("DATABASE_URL")

    # Super Admin Configuration (Loaded from .env)
    SUPER_ADMIN_USERNAME = os.environ.get("SUPER_ADMIN_USERNAME", "admin@retinahealth.org")
    SUPER_ADMIN_PASSWORD = os.environ.get("SUPER_ADMIN_PASSWORD", "Admin@Retina2026!")
    SUPER_ADMIN_NAME = os.environ.get("SUPER_ADMIN_NAME", "Super Admin")

    # Flask Security & Environment
    SECRET_KEY = os.environ.get("SECRET_KEY", secrets.token_hex(32))
    DEBUG = os.environ.get("FLASK_DEBUG", "1").lower() in ("1", "true", "yes")
    ENV = os.environ.get("FLASK_ENV", "development")
    TEMPLATES_AUTO_RELOAD = True
    SEND_FILE_MAX_AGE_DEFAULT = 0

    # Upload Limits (32 MB)
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH", 32 * 1024 * 1024))
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

    # Session & Cookie Security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "0").lower() in ("1", "true", "yes")
    PERMANENT_SESSION_LIFETIME = 3600  # 1 hour

    # Application Metadata
    APP_NAME = "Retinal AI Cardiovascular & Diabetes Risk Screening Platform"
    APP_VERSION = "4.0.0"

    @classmethod
    def init_app(cls, app):
        """Ensures all required runtime directories exist."""
        os.makedirs(cls.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(cls.HISTORY_DIR, exist_ok=True)
        os.makedirs(os.path.join(cls.HISTORY_DIR, "records"), exist_ok=True)
        os.makedirs(os.path.join(cls.HISTORY_DIR, "images"), exist_ok=True)
        os.makedirs(cls.EVALUATION_DIR, exist_ok=True)


class DevelopmentConfig(Config):
    DEBUG = True
    SESSION_COOKIE_SECURE = False


class ProductionConfig(Config):
    DEBUG = False
    SESSION_COOKIE_SECURE = True


class TestingConfig(Config):
    TESTING = True
    DEBUG = False
    SESSION_COOKIE_SECURE = False
