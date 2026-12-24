from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    database: Path
    artifacts: Path
    manifest: Path
    origins: tuple[str, ...]

    @classmethod
    def from_env(cls):
        origins = os.getenv("API_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
        allowed = tuple(o.strip() for o in origins.split(",") if o.strip())
        if "*" in allowed:
            raise ValueError("Specify explicit frontend origins")
        return cls(Path(os.getenv("API_DATABASE", "backend/state/sessions.sqlite3")),
                   Path(os.getenv("API_ARTIFACTS", "artifacts")),
                   Path(os.getenv("API_MANIFEST", "results/freeze.json")), allowed)
