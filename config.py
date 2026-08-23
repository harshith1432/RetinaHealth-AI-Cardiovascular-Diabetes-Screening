import os
import secrets

_env_file = os.path.join(os.path.abspath(os.path.dirname(__file__)), ".env")


def reload_env():
    """Reloads .env file dynamically into os.environ with override."""
    if os.path.exists(_env_file):
        try:
            from dotenv import load_dotenv
            load_dotenv(_env_file, override=True)
        except ImportError:
            pass

        try:
            with open(_env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        v = v.strip().strip("'").strip('"')
                        os.environ[k.strip()] = v
        except Exception:
            pass


# Initial load
reload_env()


class DynamicConfigMeta(type):
    """Metaclass that dynamically fetches fresh environment variables from .env."""

    @property
    def SUPER_ADMIN_USERNAME(cls) -> str:
        reload_env()
        return os.environ.get("SUPER_ADMIN_USERNAME", "admin@retinahealth.org").strip()

    @property
    def SUPER_ADMIN_PASSWORD(cls) -> str:
        reload_env()
        return os.environ.get("SUPER_ADMIN_PASSWORD", "Admin@Retina2026!")

    @property
    def SUPER_ADMIN_NAME(cls) -> str:
        reload_env()
        return os.environ.get("SUPER_ADMIN_NAME", "Super Admin").strip()

    @property
    def DATABASE_URL(cls):
        reload_env()
        return os.environ.get("DATABASE_URL")


class Config(metaclass=DynamicConfigMeta):
    """Base application configuration loaded dynamically from environment variables."""

    # Base Paths
    ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
    STATIC_DIR = os.path.join(ROOT_DIR, "static")
    UPLOAD_FOLDER = os.path.join(STATIC_DIR, "images")
    HISTORY_DIR = os.path.join(ROOT_DIR, "history")
    MODEL_PATH = os.path.join(ROOT_DIR, "retrained_graph.pb")
    LABELS_PATH = os.path.join(ROOT_DIR, "retrained_labels.txt")
    EVALUATION_DIR = os.path.join(ROOT_DIR, "model_evaluation")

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
    def get_super_admin_credentials(cls):
        """Always re-reads fresh Super Admin credentials from .env."""
        reload_env()
        return {
            "username": os.environ.get("SUPER_ADMIN_USERNAME", "admin@retinahealth.org").strip().lower(),
            "password": os.environ.get("SUPER_ADMIN_PASSWORD", "Admin@Retina2026!"),
            "name": os.environ.get("SUPER_ADMIN_NAME", "Super Admin").strip()
        }

    @classmethod
    def update_env_variable(cls, key: str, value: str):
        """Writes or updates a variable directly in the .env file."""
        if not os.path.exists(_env_file):
            return
        lines = []
        found = False
        try:
            with open(_env_file, "r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped.startswith(f"{key}=") or stripped.startswith(f"{key} ="):
                        lines.append(f"{key}={value}\n")
                        found = True
                    else:
                        lines.append(line)
            if not found:
                lines.append(f"{key}={value}\n")
            with open(_env_file, "w", encoding="utf-8") as f:
                f.writelines(lines)
            os.environ[key] = value
            reload_env()
        except Exception:
            pass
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
