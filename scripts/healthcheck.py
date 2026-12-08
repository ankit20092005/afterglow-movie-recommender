"""Container liveness/readiness check using only Python's standard library."""

import os
from urllib.request import urlopen


def main() -> None:
    role = os.getenv("SERVICE_ROLE", "api")
    port = int(os.getenv("PORT", "8501" if role == "app" else "8000"))
    path = "/_stcore/health" if role == "app" else "/health"
    with urlopen(f"http://127.0.0.1:{port}{path}", timeout=4) as response:
        if response.status != 200:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
