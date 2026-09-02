"""PostgreSQL Database Layer for RetinaHealth AI.

Provides persistent relational storage for user authentication profiles and
multi-modal patient screening records with automatic schema provisioning,
connection resilience, and bidirectional record synchronization.
"""

import os
import json
import logging
import sqlite3
from datetime import datetime
from urllib.parse import urlparse, unquote
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Try to import psycopg2 for PostgreSQL support
try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False


from config import Config

class DatabaseManager:
    """Manages PostgreSQL connection lifecycle with automated table provisioning."""

    def __init__(self):
        self.db_type = "postgres"
        self.sqlite_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "history", "retina_health.db")
        self._refresh_params()
        
        # Automatically check and create PostgreSQL database if missing on software start
        self.ensure_database_exists()
        self.init_database()

    def _refresh_params(self):
        """Refreshes database credentials dynamically from Config.DATABASE_URL or .env."""
        db_url = Config.DATABASE_URL or os.environ.get("DATABASE_URL")
        if db_url:
            parsed = urlparse(db_url)
            self.user = unquote(parsed.username) if parsed.username else os.environ.get("PGUSER", "postgres")
            self.password = unquote(parsed.password) if parsed.password else os.environ.get("PGPASSWORD", "")
            self.host = parsed.hostname or os.environ.get("PGHOST", "127.0.0.1")
            self.port = parsed.port or int(os.environ.get("PGPORT", 5432))
            self.dbname = parsed.path.lstrip("/") or os.environ.get("PGDATABASE", "Heartdisease")
        else:
            self.user = os.environ.get("PGUSER", "postgres")
            self.password = os.environ.get("PGPASSWORD", "")
            self.host = os.environ.get("PGHOST", "127.0.0.1")
            self.port = int(os.environ.get("PGPORT", 5432))
            self.dbname = os.environ.get("PGDATABASE", "Heartdisease")

    def ensure_database_exists(self) -> bool:
        """Checks PostgreSQL server and automatically creates the target database if not found."""
        if not PSYCOPG2_AVAILABLE:
            return False

        self._refresh_params()
        # First check if direct connection already succeeds
        try:
            conn = psycopg2.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                dbname=self.dbname,
                connect_timeout=3
            )
            conn.close()
            logger.info(f"PostgreSQL connection verified: Database '{self.dbname}' is active.")
            return True
        except Exception as e:
            logger.info(f"Database '{self.dbname}' not directly accessible ({e}). Checking maintenance catalog...")

        # Connect to default PostgreSQL maintenance database to create target database
        for maintenance_db in ("postgres", "template1"):
            try:
                m_conn = psycopg2.connect(
                    host=self.host,
                    port=self.port,
                    user=self.user,
                    password=self.password,
                    dbname=maintenance_db,
                    connect_timeout=5
                )
                m_conn.autocommit = True
                cur = m_conn.cursor()

                # Query pg_database catalog
                cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (self.dbname,))
                if not cur.fetchone():
                    logger.info(f"Database '{self.dbname}' not found in PostgreSQL. Automatically creating database '{self.dbname}'...")
                    from psycopg2 import sql
                    cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(self.dbname)))
                    logger.info(f"PostgreSQL database '{self.dbname}' created successfully!")
                else:
                    logger.info(f"Database '{self.dbname}' exists in PostgreSQL catalog.")

                cur.close()
                m_conn.close()
                return True
            except Exception as m_err:
                logger.warning(f"Maintenance database '{maintenance_db}' connection: {m_err}")

        return False

    def get_connection(self):
        """Returns active PostgreSQL connection, auto-creating database if missing and falling back to SQLite if unreachable."""
        self._refresh_params()
        if PSYCOPG2_AVAILABLE:
            try:
                conn = psycopg2.connect(
                    host=self.host,
                    port=self.port,
                    user=self.user,
                    password=self.password,
                    dbname=self.dbname,
                    connect_timeout=3
                )
                conn.autocommit = True
                self.db_type = "postgres"
                return conn
            except Exception as e:
                # If database does not exist, automatically provision and retry once
                err_str = str(e).lower()
                if "does not exist" in err_str or "database" in err_str:
                    logger.info(f"PostgreSQL database missing. Triggering auto-provisioning...")
                    if self.ensure_database_exists():
                        try:
                            conn = psycopg2.connect(
                                host=self.host,
                                port=self.port,
                                user=self.user,
                                password=self.password,
                                dbname=self.dbname,
                                connect_timeout=3
                            )
                            conn.autocommit = True
                            self.db_type = "postgres"
                            return conn
                        except Exception as e_retry:
                            logger.warning(f"PostgreSQL retry after creation failed: {e_retry}")
                logger.warning(f"PostgreSQL connection exception: {e}")

        # Fallback to local embedded SQL database
        self.db_type = "sqlite"
        os.makedirs(os.path.dirname(self.sqlite_path), exist_ok=True)
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_database(self):
        """Provisions schema tables if they do not exist."""
        try:
            conn = self.get_connection()
            cur = conn.cursor()

            if self.db_type == "postgres":
                # PostgreSQL Schema
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS users (
                        id SERIAL PRIMARY KEY,
                        name VARCHAR(120) NOT NULL,
                        email VARCHAR(180) UNIQUE NOT NULL,
                        password_hash VARCHAR(255) NOT NULL,
                        role VARCHAR(50) DEFAULT 'patient',
                        patient_id VARCHAR(64) NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS screening_records (
                        id SERIAL PRIMARY KEY,
                        prediction_id VARCHAR(100) UNIQUE NOT NULL,
                        patient_id VARCHAR(64) NOT NULL,
                        user_email VARCHAR(180),
                        retinal_class VARCHAR(80),
                        retinal_confidence REAL,
                        cvd_probability REAL,
                        cvd_category VARCHAR(50),
                        htn_stage VARCHAR(80),
                        diabetes_category VARCHAR(80),
                        clinical_data JSONB,
                        retinal_analysis JSONB,
                        cardiovascular_risk JSONB,
                        hypertension_risk JSONB,
                        diabetes_risk JSONB,
                        images JSONB,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                cur.execute("ALTER TABLE screening_records ADD COLUMN IF NOT EXISTS user_email VARCHAR(180);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_screen_pat_id ON screening_records(patient_id);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_screen_pred_id ON screening_records(prediction_id);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_screen_email ON screening_records(user_email);")
                cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='public';")
                created_tables = [r[0] for r in cur.fetchall()]
                logger.info(f"PostgreSQL active database '{self.dbname}' schema verified. Tables ready: {created_tables}")
            else:
                # SQLite Schema
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        email TEXT UNIQUE NOT NULL,
                        password_hash TEXT NOT NULL,
                        role TEXT DEFAULT 'patient',
                        patient_id TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS screening_records (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        prediction_id TEXT UNIQUE NOT NULL,
                        patient_id TEXT NOT NULL,
                        user_email TEXT,
                        retinal_class TEXT,
                        retinal_confidence REAL,
                        cvd_probability REAL,
                        cvd_category TEXT,
                        htn_stage TEXT,
                        diabetes_category TEXT,
                        clinical_data TEXT,
                        retinal_analysis TEXT,
                        cardiovascular_risk TEXT,
                        hypertension_risk TEXT,
                        diabetes_risk TEXT,
                        images TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                cur.execute("CREATE INDEX IF NOT EXISTS idx_screen_pat_id ON screening_records(patient_id);")
                cur.execute("CREATE INDEX IF NOT EXISTS idx_screen_pred_id ON screening_records(prediction_id);")

            cur.close()
            conn.close()
            logger.info(f"Database schema initialized successfully using {self.db_type.upper()}.")
        except Exception as e:
            logger.error(f"Error initializing database schema: {e}", exc_info=True)

    def save_screening(self, record: Dict[str, Any]) -> bool:
        """Inserts or updates a patient screening record in the database."""
        try:
            conn = self.get_connection()
            cur = conn.cursor()

            pred_id = record.get("prediction_id")
            pat_id = record.get("patient_id")
            user_email = record.get("user_email") or record.get("clinical_data", {}).get("user_email")
            ret_analysis = record.get("retinal_analysis", {})
            cvd_risk = record.get("cardiovascular_risk", {})
            htn_risk = record.get("hypertension_risk", {})
            diab_risk = record.get("diabetes_risk", {})
            clin_data = record.get("clinical_data", {})
            images = record.get("images", {})

            ret_class = ret_analysis.get("class_label")
            ret_conf = ret_analysis.get("confidence")
            cvd_prob = cvd_risk.get("probability", cvd_risk.get("risk_probability"))
            cvd_cat = cvd_risk.get("risk_category")
            htn_stage = htn_risk.get("stage", htn_risk.get("hypertension_stage"))
            diab_cat = diab_risk.get("risk_category", diab_risk.get("glycemic_status"))

            if self.db_type == "postgres":
                query = """
                    INSERT INTO screening_records (
                        prediction_id, patient_id, user_email, retinal_class, retinal_confidence,
                        cvd_probability, cvd_category, htn_stage, diabetes_category,
                        clinical_data, retinal_analysis, cardiovascular_risk,
                        hypertension_risk, diabetes_risk, images
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (prediction_id) DO UPDATE SET
                        user_email = EXCLUDED.user_email,
                        retinal_class = EXCLUDED.retinal_class,
                        retinal_confidence = EXCLUDED.retinal_confidence,
                        cvd_probability = EXCLUDED.cvd_probability,
                        cvd_category = EXCLUDED.cvd_category,
                        htn_stage = EXCLUDED.htn_stage,
                        diabetes_category = EXCLUDED.diabetes_category,
                        clinical_data = EXCLUDED.clinical_data,
                        retinal_analysis = EXCLUDED.retinal_analysis,
                        cardiovascular_risk = EXCLUDED.cardiovascular_risk,
                        hypertension_risk = EXCLUDED.hypertension_risk,
                        diabetes_risk = EXCLUDED.diabetes_risk,
                        images = EXCLUDED.images;
                """
                cur.execute(query, (
                    pred_id, pat_id, user_email, ret_class, ret_conf, cvd_prob, cvd_cat, htn_stage, diab_cat,
                    json.dumps(clin_data), json.dumps(ret_analysis), json.dumps(cvd_risk),
                    json.dumps(htn_risk), json.dumps(diab_risk), json.dumps(images)
                ))
            else:
                query = """
                    INSERT OR REPLACE INTO screening_records (
                        prediction_id, patient_id, user_email, retinal_class, retinal_confidence,
                        cvd_probability, cvd_category, htn_stage, diabetes_category,
                        clinical_data, retinal_analysis, cardiovascular_risk,
                        hypertension_risk, diabetes_risk, images
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """
                cur.execute(query, (
                    pred_id, pat_id, user_email, ret_class, ret_conf, cvd_prob, cvd_cat, htn_stage, diab_cat,
                    json.dumps(clin_data), json.dumps(ret_analysis), json.dumps(cvd_risk),
                    json.dumps(htn_risk), json.dumps(diab_risk), json.dumps(images)
                ))
                conn.commit()

            cur.close()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"Failed to persist screening record to database: {e}", exc_info=True)
            return False

    def create_user(
        self,
        name: str,
        email: str,
        password: str,
        role: str = "patient",
        patient_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Creates a new registered user with bcrypt/pbkdf2 password hashing."""
        from werkzeug.security import generate_password_hash
        import uuid

        if not patient_id:
            patient_id = f"PAT_{uuid.uuid4().hex[:8].upper()}"

        pwd_hash = generate_password_hash(password)
        email_clean = email.strip().lower()
        name_clean = name.strip()

        try:
            conn = self.get_connection()
            cur = conn.cursor()

            if self.db_type == "postgres":
                query = """
                    INSERT INTO users (name, email, password_hash, role, patient_id)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id, name, email, role, patient_id;
                """
                cur.execute(query, (name_clean, email_clean, pwd_hash, role, patient_id))
                row = cur.fetchone()
                user = {
                    "id": row[0],
                    "name": row[1],
                    "email": row[2],
                    "role": row[3],
                    "patient_id": row[4]
                }
            else:
                query = """
                    INSERT INTO users (name, email, password_hash, role, patient_id)
                    VALUES (?, ?, ?, ?, ?);
                """
                cur.execute(query, (name_clean, email_clean, pwd_hash, role, patient_id))
                conn.commit()
                user = {
                    "id": cur.lastrowid,
                    "name": name_clean,
                    "email": email_clean,
                    "role": role,
                    "patient_id": patient_id
                }

            cur.close()
            conn.close()
            logger.info(f"Created new user account: {email_clean} ({role})")
            return user
        except Exception as e:
            logger.error(f"Failed to create user {email_clean}: {e}")
            return None

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        """Retrieves user record by email address."""
        email_clean = email.strip().lower()
        try:
            conn = self.get_connection()
            cur = conn.cursor()

            if self.db_type == "postgres":
                cur.execute("SELECT id, name, email, password_hash, role, patient_id FROM users WHERE email = %s;", (email_clean,))
                row = cur.fetchone()
            else:
                cur.execute("SELECT id, name, email, password_hash, role, patient_id FROM users WHERE email = ?;", (email_clean,))
                row = cur.fetchone()

            cur.close()
            conn.close()

            if row:
                return {
                    "id": row[0],
                    "name": row[1],
                    "email": row[2],
                    "password_hash": row[3],
                    "role": row[4],
                    "patient_id": row[5]
                }
            return None
        except Exception as e:
            logger.error(f"Error fetching user by email {email_clean}: {e}")
            return None

    def authenticate_user(self, email: str, password: str) -> Optional[Dict[str, Any]]:
        """Authenticates user against Super Admin environment config or PostgreSQL hashed records."""
        from werkzeug.security import check_password_hash
        from config import Config

        email_clean = email.strip().lower()
        creds = Config.get_super_admin_credentials()
        admin_email = creds["username"]
        admin_pwd = creds["password"]
        admin_name = creds["name"]

        # 1. Super Admin Authentication strictly from .env (no stale database fallback)
        if email_clean == admin_email:
            if password == admin_pwd:
                logger.info(f"Super Admin '{admin_email}' authenticated successfully from .env configuration.")
                return {
                    "name": admin_name,
                    "email": admin_email,
                    "role": "admin",
                    "patient_id": "ADMIN_001"
                }
            else:
                logger.warning(f"Failed Super Admin login attempt for: {email_clean}")
                return None

        # 2. Database User Authentication (Patients, Clinicians, Staff)
        user = self.get_user_by_email(email_clean)
        if user and check_password_hash(user["password_hash"], password):
            logger.info(f"User '{email_clean}' authenticated successfully against PostgreSQL database.")
            return {
                "id": user["id"],
                "name": user["name"],
                "email": user["email"],
                "role": user["role"],
                "patient_id": user["patient_id"]
            }

        logger.warning(f"Failed authentication attempt for: {email_clean}")
        return None

    def update_user_profile(self, old_email: str, new_name: str, new_email: str) -> Tuple[bool, str]:
        """Updates user's full name and email address in database and syncs records."""
        from config import Config
        old_email_clean = old_email.strip().lower()
        new_email_clean = new_email.strip().lower()
        new_name_clean = new_name.strip()

        if not new_name_clean or not new_email_clean:
            return False, "Full Name and Email Address cannot be empty."

        # Super Admin Profile update via .env sync
        creds = Config.get_super_admin_credentials()
        if old_email_clean == creds["username"]:
            Config.update_env_variable("SUPER_ADMIN_NAME", new_name_clean)
            if new_email_clean != old_email_clean:
                Config.update_env_variable("SUPER_ADMIN_USERNAME", new_email_clean)
            logger.info(f"Super Admin profile updated in .env: {old_email_clean} -> {new_email_clean}")
            return True, "Super Admin profile updated successfully in .env."

        try:
            conn = self.get_connection()
            cur = conn.cursor()

            # If email changed, verify new email is not taken by another user
            if new_email_clean != old_email_clean:
                if self.db_type == "postgres":
                    cur.execute("SELECT id FROM users WHERE email = %s AND email != %s;", (new_email_clean, old_email_clean))
                else:
                    cur.execute("SELECT id FROM users WHERE email = ? AND email != ?;", (new_email_clean, old_email_clean))
                if cur.fetchone():
                    cur.close()
                    conn.close()
                    return False, "An account with this new email address already exists."

            # Update users table
            if self.db_type == "postgres":
                cur.execute("UPDATE users SET name = %s, email = %s WHERE email = %s;", (new_name_clean, new_email_clean, old_email_clean))
                cur.execute("UPDATE screening_records SET user_email = %s WHERE user_email = %s;", (new_email_clean, old_email_clean))
            else:
                cur.execute("UPDATE users SET name = ?, email = ? WHERE email = ?;", (new_name_clean, new_email_clean, old_email_clean))
                cur.execute("UPDATE screening_records SET user_email = ? WHERE user_email = ?;", (new_email_clean, old_email_clean))
                conn.commit()

            cur.close()
            conn.close()
            logger.info(f"User profile updated successfully: {old_email_clean} -> {new_email_clean}")
            return True, "Profile details updated successfully."
        except Exception as e:
            logger.error(f"Error updating profile for {old_email_clean}: {e}")
            return False, f"Could not update profile: {str(e)}"

    def update_user_password(self, email: str, current_password: str, new_password: str) -> Tuple[bool, str]:
        """Validates current password and updates to new password hash."""
        from werkzeug.security import check_password_hash, generate_password_hash
        from config import Config

        email_clean = email.strip().lower()
        if len(new_password) < 8:
            return False, "New password must be at least 8 characters long."

        # Super Admin password update via .env sync
        creds = Config.get_super_admin_credentials()
        if email_clean == creds["username"]:
            if current_password != creds["password"]:
                return False, "Current Super Admin password is incorrect."
            Config.update_env_variable("SUPER_ADMIN_PASSWORD", new_password)
            logger.info("Super Admin password updated in .env.")
            return True, "Super Admin password updated successfully in .env."

        # Database user password update
        user = self.get_user_by_email(email_clean)
        if not user:
            return False, "User account not found."

        if not check_password_hash(user["password_hash"], current_password):
            return False, "Current password is incorrect. Please try again."

        new_hash = generate_password_hash(new_password)
        try:
            conn = self.get_connection()
            cur = conn.cursor()
            if self.db_type == "postgres":
                cur.execute("UPDATE users SET password_hash = %s WHERE email = %s;", (new_hash, email_clean))
            else:
                cur.execute("UPDATE users SET password_hash = ? WHERE email = ?;", (new_hash, email_clean))
                conn.commit()
            cur.close()
            conn.close()
            logger.info(f"Password updated successfully for {email_clean}")
            return True, "Password changed successfully."
        except Exception as e:
            logger.error(f"Error changing password for {email_clean}: {e}")
            return False, f"Could not change password: {str(e)}"

    def get_all_users(self) -> List[Dict[str, Any]]:
        """Retrieves list of all enrolled patient and staff users with scan count metrics."""
        users_list: List[Dict[str, Any]] = []
        try:
            conn = self.get_connection()
            cur = conn.cursor()
            if self.db_type == "postgres":
                cur.execute("""
                    SELECT u.id, u.name, u.email, u.role, u.patient_id, u.created_at,
                           COUNT(s.id) AS total_scans,
                           MAX(s.created_at) AS last_scan_date
                    FROM users u
                    LEFT JOIN screening_records s ON (s.user_email = u.email OR s.patient_id = u.patient_id)
                    WHERE u.role NOT IN ('admin', 'superadmin')
                    GROUP BY u.id, u.name, u.email, u.role, u.patient_id, u.created_at
                    ORDER BY u.id DESC;
                """)
                rows = cur.fetchall()
                for r in rows:
                    users_list.append({
                        "id": r[0],
                        "name": r[1],
                        "email": r[2],
                        "role": r[3],
                        "patient_id": r[4],
                        "created_at": r[5].strftime("%B %d, %Y") if hasattr(r[5], "strftime") else str(r[5]),
                        "total_scans": int(r[6] or 0),
                        "last_scan_date": r[7].strftime("%B %d, %Y %I:%M %p") if hasattr(r[7], "strftime") else (str(r[7]) if r[7] else "No scans yet")
                    })
            else:
                cur.execute("""
                    SELECT u.id, u.name, u.email, u.role, u.patient_id, u.created_at,
                           COUNT(s.id) AS total_scans,
                           MAX(s.created_at) AS last_scan_date
                    FROM users u
                    LEFT JOIN screening_records s ON (s.user_email = u.email OR s.patient_id = u.patient_id)
                    WHERE u.role NOT IN ('admin', 'superadmin')
                    GROUP BY u.id, u.name, u.email, u.role, u.patient_id, u.created_at
                    ORDER BY u.id DESC;
                """)
                rows = cur.fetchall()
                for r in rows:
                    users_list.append({
                        "id": r[0],
                        "name": r[1],
                        "email": r[2],
                        "role": r[3],
                        "patient_id": r[4],
                        "created_at": str(r[5]),
                        "total_scans": int(r[6] or 0),
                        "last_scan_date": str(r[7]) if r[7] else "No scans yet"
                    })
            cur.close()
            conn.close()
        except Exception as e:
            logger.error(f"Error listing users: {e}")
        return users_list

    def get_admin_dashboard_stats(self) -> Dict[str, Any]:
        """Calculates high-level statistical summaries for the Super Admin dashboard."""
        users = self.get_all_users()
        from services.history_service import get_all_history

        screenings, total_screenings, _ = get_all_history(page=1, per_page=1000)

        high_risk_count = 0
        moderate_risk_count = 0
        normal_count = 0

        for s in screenings:
            cvd_cat = str(s.get("cvd_risk_category", "")).lower()
            ret_cls = str(s.get("retinal_class", "")).lower()
            if "high" in cvd_cat or "very high" in cvd_cat or "severe" in ret_cls or "pdr" in ret_cls:
                high_risk_count += 1
            elif "moderate" in cvd_cat or "borderline" in cvd_cat or "mild" in ret_cls:
                moderate_risk_count += 1
            else:
                normal_count += 1

        return {
            "total_enrolled_patients": max(len(users), 1),
            "total_screenings_completed": total_screenings,
            "high_risk_count": high_risk_count,
            "moderate_risk_count": moderate_risk_count,
            "normal_count": normal_count,
            "users": users,
            "recent_screenings": screenings[:8],
            "database_type": "PostgreSQL (127.0.0.1:5432)" if self.db_type == "postgres" else "Embedded SQLite",
            "models_status": "Operational"
        }

    def seed_default_users(self):
        """Purges any database admin duplicates so Super Admin is purely governed by .env."""
        try:
            conn = self.get_connection()
            cur = conn.cursor()
            if self.db_type == "postgres":
                cur.execute("DELETE FROM users WHERE role IN ('admin', 'superadmin');")
            else:
                cur.execute("DELETE FROM users WHERE role IN ('admin', 'superadmin');")
                conn.commit()
            cur.close()
            conn.close()
        except Exception as e:
            logger.debug(f"Super Admin table sync: {e}")


# Singleton database instance
db_manager = DatabaseManager()
db_manager.seed_default_users()


