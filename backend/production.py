"""One non-root, CPU-only process for the SPA and API."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .bundle import provision
from .compact import SessionEngine
from .main import create_app
from .routes import health


def application(directory, static):
    app = create_app(loader=lambda _: SessionEngine(directory), prefix="/api")
    app.get("/health")(health)
    app.mount("/data", StaticFiles(directory=directory / "data"))
    # Return the SPA only for React routes. Unknown API paths remain JSON 404s.
    def index():
        return FileResponse(static / "index.html")

    for path in ["/", "/catalogue", "/saved", "/insights", "/product/{product_id}"]:
        app.add_api_route(path, index, include_in_schema=False)
    app.mount("/", StaticFiles(directory=static))
    return app


def main():
    with TemporaryDirectory(prefix="aura-") as tmp:
        root = Path(tmp)
        provision(root)
        app = application(root, Path("static"))
        uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "10000")),
                    access_log=False, limit_concurrency=32)


if __name__ == "__main__":
    main()
