"""Production WSGI entry point using Waitress for the Image Recognition System."""

from __future__ import annotations

import os
from waitress import serve

from app import app


def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"Image Recognition System running at http://{host}:{port}")
    serve(app, host=host, port=port, threads=4)


if __name__ == "__main__":
    main()
