"""Login / signup ka backend: SQLite database, password hashing, session."""
import os
import re
import secrets
import sqlite3
from functools import wraps
from pathlib import Path

from flask import Blueprint, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE_DIR / "data"))
DB_PATH = DATA_DIR / "users.db"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

bp = Blueprint("auth", __name__)


# ---------------- Secret key ----------------
def get_secret_key():
    """Session cookie sign karne ki chaabi. Env mein ho to wahi, warna file mein ek baar banakar yaad rakho."""
    env = os.environ.get("SECRET_KEY")
    if env:
        return env
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / ".secret_key"
    if not path.exists():
        path.write_text(secrets.token_hex(32))
    return path.read_text().strip()


# ---------------- Database ----------------
def _db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _db() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS users (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   name TEXT NOT NULL,
                   email TEXT NOT NULL UNIQUE,
                   password_hash TEXT NOT NULL,
                   created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"""
        )


def create_user(name, email, password):
    """Naya user banao. (user_id, None) ya (None, error_message) lautata hai."""
    name, email = name.strip(), email.strip().lower()
    if not name:
        return None, "Naam likhna zaroori hai."
    if not EMAIL_RE.match(email):
        return None, "Email sahi nahi hai."
    if len(password) < 6:
        return None, "Password kam se kam 6 akshar ka rakhein."
    try:
        with _db() as conn:
            cur = conn.execute(
                "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                (name, email, generate_password_hash(password)),
            )
            return cur.lastrowid, None
    except sqlite3.IntegrityError:
        return None, "Is email se account pehle se hai."


def check_login(email, password):
    """Sahi ho to user row, warna None."""
    with _db() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    if row and check_password_hash(row["password_hash"], password):
        return row
    return None


def current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    with _db() as conn:
        return conn.execute("SELECT id, name, email FROM users WHERE id = ?", (uid,)).fetchone()


# ---------------- Login zaroori karne wala decorator ----------------
def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if not session.get("user_id"):
            if request.path.startswith("/api/"):
                return jsonify({"status": "unauthorized"}), 401      # API ko JSON chahiye
            return redirect(url_for("auth.login"))                  # page ko redirect
        return view(*args, **kwargs)
    return wrapper


# ---------------- Routes ----------------
@bp.route("/signup", methods=["GET", "POST"])
def signup():
    if session.get("user_id"):
        return redirect(url_for("index"))
    error = None
    if request.method == "POST":
        uid, error = create_user(
            request.form.get("name", ""), request.form.get("email", ""), request.form.get("password", "")
        )
        if uid:
            session.clear()
            session["user_id"] = uid
            session.permanent = True
            return redirect(url_for("index"))
    return render_template("signup.html", error=error, form=request.form)


@bp.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("index"))
    error = None
    if request.method == "POST":
        user = check_login(request.form.get("email", ""), request.form.get("password", ""))
        if user:
            session.clear()
            session["user_id"] = user["id"]
            session.permanent = True
            return redirect(url_for("index"))
        error = "Email ya password galat hai."
    return render_template("login.html", error=error, form=request.form)


@bp.route("/logout", methods=["POST", "GET"])
def logout():
    session.clear()
    return redirect(url_for("auth.login"))