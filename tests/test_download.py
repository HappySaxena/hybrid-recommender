import gzip
import hashlib
import io
import json

import pytest

from scripts import download_all_beauty as dataset


@pytest.mark.parametrize("relative", dataset.FILES)
def test_fetch_and_reuse(tmp_path, monkeypatch, relative):
    row = dict.fromkeys(dataset.FILES[relative], "sample")
    archive = gzip.compress(json.dumps(row).encode() + b"\n")
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return io.BytesIO(archive)

    monkeypatch.setattr(dataset, "urlopen", fetch)
    for _ in range(2):
        assert dataset.download(relative, tmp_path) == hashlib.sha256(archive).hexdigest()
    assert calls == [dataset.BASE + relative]


@pytest.mark.parametrize("bad", [b"html", gzip.compress(b"{}"), gzip.compress(b"{}")[:-5]])
def test_failed_refresh_preserves_file(tmp_path, monkeypatch, bad):
    relative = next(iter(dataset.FILES))
    target = tmp_path / "All_Beauty.jsonl.gz"
    target.write_bytes(b"original")
    monkeypatch.setattr(dataset, "urlopen", lambda url, timeout: io.BytesIO(bad))
    with pytest.raises((OSError, ValueError, EOFError)):
        dataset.download(relative, tmp_path, force=True)
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"original"
