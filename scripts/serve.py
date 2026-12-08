"""Start one container service and pass termination signals directly to its server."""

from __future__ import annotations

import os
import sys


def server_command(role: str, port: int) -> list[str]:
    """Construct an argument list without a shell or secret interpolation."""
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535")
    if role == "api":
        return [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", str(port)]
    if role == "app":
        return [sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
                "--server.address", "0.0.0.0", "--server.port", str(port), "--server.headless", "true"]
    raise ValueError("SERVICE_ROLE must be api or app")


def main() -> None:
    role = os.getenv("SERVICE_ROLE", "api")
    port = int(os.getenv("PORT", "8501" if role == "app" else "8000"))
    command = server_command(role, port)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
