"""Fetch the two raw All_Beauty archives using only Python's standard library."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = {
    "review_categories/All_Beauty.jsonl.gz": {"user_id", "parent_asin", "timestamp", "rating"},
    "meta_categories/meta_All_Beauty.jsonl.gz": {"parent_asin", "title"},
}


def validate(path, required):
    # Reading through EOF also checks the gzip checksum and catches truncation.
    with gzip.open(path, "rb") as stream:
        record = json.loads(stream.readline())
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError(f"Unexpected first record in {path.name}")
        while stream.read(1024 * 1024):
            pass
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(relative, directory, force=False):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / Path(relative).name
    if target.exists() and not force:
        return validate(target, FILES[relative])

    with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urlopen(BASE + relative, timeout=90) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        digest = validate(partial, FILES[relative])
        partial.replace(target)
        return digest
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--force", action="store_true", help="Refresh existing archives")
    args = parser.parse_args()
    for relative in FILES:
        print(f"Checking {args.output_dir / Path(relative).name}", flush=True)
        try:
            print("SHA-256", download(relative, args.output_dir, args.force))
        except (OSError, ValueError, EOFError) as error:
            parser.exit(1, f"{relative}: {error}. Check connectivity and disk space. "
                           "Use --force to replace a damaged file.\n")


if __name__ == "__main__":
    main()
