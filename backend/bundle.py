"""Load only explicitly allowed members of a digest-pinned private archive."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import urllib.request
import urllib.error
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


ASSETS = "https://api.github.com/repos/HappySaxena/auradiscover-models/releases/assets/"


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ValueError("Insecure download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def asset_request(url, token):
    if not token:
        return url
    if not url.startswith(ASSETS) or not url[len(ASSETS):].isdigit():
        raise ValueError("Expected a GitHub release asset API URL")
    request = urllib.request.Request(url, headers={"Accept": "application/octet-stream"})
    # Signed storage redirects must never receive the repository credential.
    request.add_unredirected_header("Authorization", "Bearer " + token)
    return request


def provision(directory):
    expected = os.environ["AURA_SHA256"]
    url = os.getenv("AURA_BUNDLE_URL")
    if not url:
        unpack(Path(os.environ["AURA_BUNDLE"]), expected, directory)
        return
    if not url.startswith("https://"):
        raise ValueError("Use a private HTTPS object URL")
    archive = directory / "download.zip"
    token = os.getenv("AURA_GITHUB_TOKEN")
    if url.startswith(ASSETS) and not token:
        raise RuntimeError("Private artifact download failed: GitHub token missing")
    try:
        # Do not put the signed URL into logs, even on failure.
        client = urllib.request.build_opener(SecureRedirect)
        request = asset_request(url, token)
        with client.open(request, timeout=45) as response, archive.open("wb") as out:
            while chunk := response.read(256 * 1024):
                if out.tell() + len(chunk) > 96_000_000:
                    raise ValueError
                out.write(chunk)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Private artifact download failed: HTTP {error.code}") from None
    except urllib.error.URLError:
        raise RuntimeError("Private artifact download failed: network error") from None
    except TimeoutError:
        raise RuntimeError("Private artifact download failed: timeout") from None
    except Exception:
        raise RuntimeError("Private artifact download failed: invalid response or configuration") from None
    unpack(archive, expected, directory)
    archive.unlink()
