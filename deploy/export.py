"""Run python -m deploy.export after preparing Phase 6 display files."""
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scipy.sparse import save_npz

from backend.bundle import VERSION, FILES, digest, unpack
from backend.compact import SessionEngine
from src.evaluation.final import load_locked


def verify(engine, optimized):
    rng = random.Random(42)
    pop = engine.models["popularity"]
    cases = [([], []), ([], [pop.ids[i] for i in pop.order[:10]])]
    cases += [([pop.ids[i]], []) for i in pop.order[:50]]
    for n in [1, 2, 5, 20, 100, 500]:
        for _ in range(10):
            sample = rng.sample(pop.ids, n + 3)
            cases.append((sample[:n], sample[n:]))
    for seeds, excluded in cases:
        left, right = [model.recommend(None, 10, seeds, excluded)
                       for model in (engine, optimized)]
        if left != right:
            raise ValueError(f"Prediction mismatch for {len(seeds)} seeds")
    print(f"Exact top-10 parity for {len(cases)} cases, including scores and reasons")


def export():
    lock, engine = load_locked()
    out = Path("private")
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        directory = Path(temp)
        pop, content, cf, _ = engine.models.values()
        with (directory / "catalogue.jsonl").open("w", encoding="utf8", newline="\n") as f:
            for pid, title, count in zip(pop.ids, pop.titles, pop.counts, strict=True):
                print(json.dumps([pid, title, int(count)], ensure_ascii=False), file=f)
        save_npz(directory / "text.npz", content.features)
        save_npz(directory / "cf.npz", cf.similarity)
        (directory / "ranking.json").write_text(json.dumps(lock["variants"]["hybrid"]))
        paths = {name: (Path("frontend/public") if name.startswith("data/") else directory) / name
                 for name in sorted(FILES)}
        manifest = dict(version=VERSION, sha256={name: digest(p) for name, p in paths.items()})
        (directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
        paths["manifest.json"] = directory / "manifest.json"
        archive = directory / "bundle.zip"
        with ZipFile(archive, "w") as bundle:
            for name, path in paths.items():
                bundle.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)
        sha = digest(archive)
        restored = directory / "check"
        unpack(archive, sha, restored)
        verify(engine, SessionEngine(restored))
        print("Model bytes", {n: p.stat().st_size for n,p in paths.items() if "/" not in n})
        print("Bundle bytes", archive.stat().st_size, "SHA-256", sha)
        archive.replace(out / "bundle.zip")
        (out / "bundle.sha256").write_text(sha)


if __name__ == "__main__":
    export()
