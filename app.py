"""Main entrypoint alias for RetinaHealth AI application with automatic hot-reloading."""
import os
from config import Config
from app1 import app

if __name__ == "__main__":
    extra_dirs = ["services", "templates", "static"]
    extra_files = [os.path.join(Config.ROOT_DIR, "config.py")]
    for extra_dir in extra_dirs:
        dir_path = os.path.join(Config.ROOT_DIR, extra_dir)
        if os.path.exists(dir_path):
            for dirname, dirs, files in os.walk(dir_path):
                for filename in files:
                    if filename.endswith((".py", ".html", ".css", ".js", ".env")):
                        extra_files.append(os.path.join(dirname, filename))

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=True,
        extra_files=extra_files
    )
