import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
EXAMPLE_FILE = BASE_DIR / ".env.example"


def ensure_local_env():
    if not ENV_FILE.exists():
        content = EXAMPLE_FILE.read_text(encoding="utf-8")
        local_key = "local-dev-" + secrets.token_hex(8)
        content = content.replace("CAMBIA_ESTA_CLAVE_LOCAL_PRIVADA", local_key)
        ENV_FILE.write_text(content, encoding="utf-8")
        print(f"[Setup] Se creó .env local con tu AGENT_API_KEY: {local_key}")
    else:
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if line.startswith("AGENT_API_KEY="):
                print(f"[Setup] Usa tu AGENT_API_KEY de .env para controlar el agente en la UI: {line.split('=', 1)[1]}")
                break


def main():
    ensure_local_env()
    print("[1/2] Iniciando Backend FastAPI en http://127.0.0.1:8000 ...")
    back = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(BASE_DIR),
    )
    time.sleep(2)
    print("[2/2] Iniciando UI Vue + Vite en http://localhost:5173 ...")
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    front = subprocess.Popen([npm_cmd, "run", "dev", "--", "--port", "5173"], cwd=str(BASE_DIR))

    try:
        back.wait()
        front.wait()
    except KeyboardInterrupt:
        print("\nDeteniendo Backend y Frontend...")
        front.terminate()
        back.terminate()


if __name__ == "__main__":
    main()
