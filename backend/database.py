"""A transaction per operation. Only token digests reach disk."""
from contextlib import contextmanager
import hashlib
import secrets
import sqlite3


class UnknownSession(Exception):
    pass


class SessionFull(Exception):
    pass


class CapacityReached(Exception):
    pass


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self, path, *, bounded=False):
        self.bounded = bounded
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP);
                CREATE TABLE IF NOT EXISTS preferences (
                    session TEXT REFERENCES sessions(id), product TEXT,
                    action TEXT, rating INTEGER, views INTEGER DEFAULT 0,
                    PRIMARY KEY(session, product));
            """)

    @contextmanager
    def connection(self, token=None, write=False):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                if token is not None and not db.execute(
                        "SELECT 1 FROM sessions WHERE id=? AND "
                        "(? OR created > datetime('now', '-1 day'))",
                        (digest(token), not self.bounded)).fetchone():
                    raise UnknownSession
                yield db
        finally:
            db.close()

    def cleanup(self):
        if self.bounded:
            with self.connection(write=True) as db:
                db.execute("DELETE FROM preferences WHERE session IN "
                           "(SELECT id FROM sessions WHERE created <= datetime('now','-1 day'))")
                db.execute("DELETE FROM sessions WHERE created <= datetime('now','-1 day')")

    def create(self):
        token = secrets.token_urlsafe(32)
        with self.connection(write=True) as db:
            if self.bounded and db.execute("SELECT count(*) FROM sessions").fetchone()[0] >= 2000:
                raise CapacityReached
            db.execute("INSERT INTO sessions(id) VALUES (?)", (digest(token),))
        return token

    def reset(self, token):
        with self.connection(token, write=True) as db:
            db.execute("DELETE FROM preferences WHERE session=?", (digest(token),))

    def record(self, token, event):
        key = digest(token)
        with self.connection(token, write=True) as db:
            db.execute("""
                INSERT INTO preferences(session,product,action,rating,views)
                VALUES (?,?,?,?,?)
                ON CONFLICT(session,product) DO UPDATE SET
                views=views+excluded.views,
                action=CASE WHEN excluded.views THEN action ELSE excluded.action END,
                rating=CASE WHEN excluded.views THEN rating ELSE excluded.rating END
            """, (key, event.product_id, event.action, event.rating, int(event.action == "view")))
            if db.execute("SELECT count(*) FROM preferences WHERE session=?",
                          (key,)).fetchone()[0] > 500:
                raise SessionFull

    def preferences(self, token):
        with self.connection(token) as db:
            rows = db.execute("SELECT product,action,coalesce(rating,0) FROM preferences "
                              "WHERE session=? ORDER BY product", (digest(token),)).fetchall()
        likes = [p for p, a, r in rows if a == "like" or r >= 4]
        return likes, {p for p, _, _ in rows}
