"""SQLite storage: people, their face embeddings, and attendance records."""
import sqlite3
from datetime import datetime

import numpy as np

from config import DB_PATH


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    conn = get_conn()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
            vector BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            UNIQUE (person_id, date)
        );
        """
    )
    conn.commit()
    conn.close()


def add_person(name, vectors):
    """Create the person (or reuse them) and store their face embeddings."""
    conn = get_conn()
    row = conn.execute("SELECT id FROM people WHERE name = ?", (name,)).fetchone()
    if row:
        person_id = row["id"]
    else:
        cur = conn.execute(
            "INSERT INTO people (name, created_at) VALUES (?, ?)",
            (name, datetime.now().isoformat(timespec="seconds")),
        )
        person_id = cur.lastrowid
    conn.executemany(
        "INSERT INTO embeddings (person_id, vector) VALUES (?, ?)",
        [(person_id, np.asarray(v, dtype=np.float32).tobytes()) for v in vectors],
    )
    conn.commit()
    conn.close()
    return person_id


def load_gallery():
    """Return {person_id: (name, array[N, 128])} for every registered person."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT p.id, p.name, e.vector FROM people p JOIN embeddings e ON e.person_id = p.id"
    ).fetchall()
    conn.close()
    gallery = {}
    for r in rows:
        vec = np.frombuffer(r["vector"], dtype=np.float32)
        if r["id"] not in gallery:
            gallery[r["id"]] = (r["name"], [])
        gallery[r["id"]][1].append(vec)
    return {pid: (name, np.vstack(vecs)) for pid, (name, vecs) in gallery.items()}


def mark_attendance(person_id):
    """Record attendance once per person per day. Returns True if newly marked."""
    now = datetime.now()
    conn = get_conn()
    cur = conn.execute(
        "INSERT OR IGNORE INTO attendance (person_id, date, time) VALUES (?, ?, ?)",
        (person_id, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")),
    )
    conn.commit()
    created = cur.rowcount == 1
    conn.close()
    return created


def get_attendance(date):
    conn = get_conn()
    rows = conn.execute(
        """SELECT p.name, a.date, a.time FROM attendance a
           JOIN people p ON p.id = a.person_id
           WHERE a.date = ? ORDER BY a.time""",
        (date,),
    ).fetchall()
    conn.close()
    return rows


def get_people():
    conn = get_conn()
    rows = conn.execute(
        """SELECT p.id, p.name, p.created_at, COUNT(e.id) AS samples
           FROM people p LEFT JOIN embeddings e ON e.person_id = p.id
           GROUP BY p.id ORDER BY p.name"""
    ).fetchall()
    conn.close()
    return rows


def delete_person(person_id):
    conn = get_conn()
    conn.execute("DELETE FROM people WHERE id = ?", (person_id,))
    conn.commit()
    conn.close()
