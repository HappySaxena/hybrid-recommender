"""Stage an explicit build context without traversing synced data or node_modules."""
from pathlib import Path
import os
import subprocess
import shutil
import tempfile


def build():
    sources = [
        "Dockerfile", ".dockerignore", "requirements-inference.txt",
        "backend/*.py", "src/recommender/__init__.py", "src/recommender/engine.py",
        "src/recommender/fusion.py", "frontend/package.json", "frontend/package-lock.json",
        "frontend/tsconfig.json", "frontend/vite.config.ts", "frontend/index.html",
        "frontend/src/*.ts", "frontend/src/*.tsx", "frontend/src/*.css",
        "frontend/public/hero.png", "frontend/public/categories.png",
    ]
    with tempfile.TemporaryDirectory() as context:
        for pattern in sources:
            for path in Path(".").glob(pattern):
                if path.name == "smoke.py":
                    continue
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Unexpected build input: {path}")
                dest = Path(context) / path
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copy2(path, dest)
                dest.chmod(dest.stat().st_mode & 0o755)
        network = ["--network=host"] if os.getenv("AURA_WSL_HOST") else []
        subprocess.run(["docker", "build", *network, "-t", "auradiscover:local", context], check=True)


if __name__ == "__main__":
    build()
