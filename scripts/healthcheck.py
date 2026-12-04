"""Healthcheck untuk container Docker.

Dipakai oleh HEALTHCHECK di Dockerfile. Sengaja hanya memakai standard
library agar tidak perlu memasang curl di image.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def main() -> int:
    port = os.getenv("APP_PORT", "5000")
    url = f"http://127.0.0.1:{port}/api/health"

    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            payload = json.load(response)
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        print(f"healthcheck gagal: {exc}", file=sys.stderr)
        return 1

    if not payload.get("success"):
        print("healthcheck gagal: respons tidak sukses", file=sys.stderr)
        return 1

    if not payload.get("model_loaded"):
        # Server hidup tetapi model belum siap: laporkan agar container
        # tidak dianggap sehat untuk melayani prediksi.
        print(f"healthcheck: model belum siap {payload.get('models')}", file=sys.stderr)
        return 1

    print("healthcheck OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
