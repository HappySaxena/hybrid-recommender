"""Load only explicitly allowed members of a digest-pinned private archive."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import urllib.request
import zipfile

VERSION = 1
FILES = {"catalogue.jsonl", "ranking.json", "text.npz", "cf.npz", "data/study.json",
         *(f"data/{i}.json" for i in range(128)),
         *(f"data/category-{i}.json" for i in range(6))}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def unpack(path, expected, target):
    if not re.fullmatch("[a-f0-9]{64}", expected) or digest(path) != expected:
        raise ValueError("Incorrect deployment bundle SHA-256")
    with zipfile.ZipFile(path) as archive:
        if (set(archive.namelist()) != FILES | {"manifest.json"}
                or len(archive.namelist()) != len(FILES) + 1
                or sum(x.file_size for x in archive.infolist()) > 160_000_000):
            raise ValueError("Invalid bundle contents")
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["version"] != VERSION or set(manifest["sha256"]) != FILES:
            raise ValueError("Unsupported bundle manifest")
        (target / "data").mkdir(parents=True, exist_ok=True)
        for name in sorted(FILES):
            dest = target / name
            with archive.open(name) as source, dest.open("wb") as out:
                shutil.copyfileobj(source, out)
            if digest(dest) != manifest["sha256"][name]:
                raise ValueError(f"Invalid checksum for {name}")


def provision(directory):
    expected = os.environ["AURA_SHA256"]
    url = os.getenv("AURA_BUNDLE_URL")
    if not url:
        unpack(Path(os.environ["AURA_BUNDLE"]), expected, directory)
        return
    if not url.startswith("https://"):
        raise ValueError("Use a private HTTPS object URL")
    archive = directory / "download.zip"
    try:
        # Do not put the signed URL into logs, even on failure.
        client = urllib.request.build_opener(urllib.request.HTTPRedirectHandler)
        with client.open(url, timeout=45) as response, archive.open("wb") as out:
            while chunk := response.read(256 * 1024):
                if out.tell() + len(chunk) > 96_000_000:
                    raise ValueError
                out.write(chunk)
    except Exception:
        raise RuntimeError("Private artifact download failed") from None
    unpack(archive, expected, directory)
    archive.unlink()
