"""Download a model (or any file) from the AutoDL box over SFTP."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]


def creds() -> dict:
    import json
    path = ROOT / "tools" / "cloud.json"
    cfg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {
        "host": os.environ.get("SAKURA_SSH_HOST", cfg.get("host")),
        "port": int(os.environ.get("SAKURA_SSH_PORT", cfg.get("port", 22))),
        "user": os.environ.get("SAKURA_SSH_USER", cfg.get("user", "root")),
        "password": os.environ.get("SAKURA_SSH_PASSWORD", cfg.get("password")),
    }


def main() -> None:
    remote = sys.argv[1] if len(sys.argv) > 1 else "/root/SakuraGo/runs/sakura9/models/best.pt"
    local = Path(sys.argv[2] if len(sys.argv) > 2 else "models/best.pt")
    local.parent.mkdir(parents=True, exist_ok=True)
    c = creds()
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(c["host"], port=c["port"], username=c["user"], password=c["password"], timeout=30)
    sftp = client.open_sftp()
    sftp.get(remote, str(local))
    sftp.close()
    client.close()
    print(f"saved {local} ({local.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
