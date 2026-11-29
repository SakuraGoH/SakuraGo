"""Sync the SakuraGo workspace to the AutoDL box over SFTP.

Usage: python scripts/sync_up.py
Credentials come from tools/cloud.json or SAKURA_SSH_* environment variables.
"""
from __future__ import annotations

import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {"data", "models", "logs", "runs", ".git", "__pycache__", ".pytest_cache", ".venv"}
EXCLUDE_FILES = {"tools/cloud.json"}


def creds() -> dict:
    path = ROOT / "tools" / "cloud.json"
    cfg = {}
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf-8"))
    return {
        "host": os.environ.get("SAKURA_SSH_HOST", cfg.get("host")),
        "port": int(os.environ.get("SAKURA_SSH_PORT", cfg.get("port", 22))),
        "user": os.environ.get("SAKURA_SSH_USER", cfg.get("user", "root")),
        "password": os.environ.get("SAKURA_SSH_PASSWORD", cfg.get("password")),
        "root": os.environ.get("SAKURA_REMOTE_ROOT", cfg.get("root", "/root/SakuraGo")),
    }


def main() -> None:
    c = creds()
    if not c["password"]:
        sys.exit("no SSH password (set SAKURA_SSH_PASSWORD)")
    tmp = Path(tempfile.gettempdir()) / "sakuragp_code.tar.gz"
    with tarfile.open(tmp, "w:gz") as tar:
        for p in ROOT.rglob("*"):
            rel = p.relative_to(ROOT)
            parts = set(rel.parts)
            if parts & EXCLUDE_DIRS:
                continue
            if str(rel).replace("\\", "/") in EXCLUDE_FILES:
                continue
            if p.is_file():
                tar.add(p, arcname=str(rel).replace("\\", "/"))

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(c["host"], port=c["port"], username=c["user"], password=c["password"], timeout=30)
    sftp = client.open_sftp()
    client.exec_command(f"mkdir -p {c['root']}")[1].channel.recv_exit_status()
    remote_tar = f"{c['root']}/code.tar.gz"
    sftp.put(str(tmp), remote_tar)
    cmd = f"cd {c['root']} && tar xzf code.tar.gz && rm -f code.tar.gz && echo OK"
    stdin, stdout, stderr = client.exec_command(cmd, timeout=120)
    out = stdout.read().decode()
    err = stderr.read().decode()
    print(out.strip())
    if err.strip():
        print(err, file=sys.stderr)
    sftp.close()
    client.close()
    tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
