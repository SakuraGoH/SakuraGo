"""Run a shell command on the AutoDL box.

Usage: python scripts/remote.py "nvidia-smi"
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]


def creds() -> dict:
    path = ROOT / "tools" / "cloud.json"
    cfg = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {
        "host": os.environ.get("SAKURA_SSH_HOST", cfg.get("host")),
        "port": int(os.environ.get("SAKURA_SSH_PORT", cfg.get("port", 22))),
        "user": os.environ.get("SAKURA_SSH_USER", cfg.get("user", "root")),
        "password": os.environ.get("SAKURA_SSH_PASSWORD", cfg.get("password")),
        "root": os.environ.get("SAKURA_REMOTE_ROOT", cfg.get("root", "/root/SakuraGo")),
    }


def main() -> None:
    c = creds()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "hostname"
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(c["host"], port=c["port"], username=c["user"], password=c["password"], timeout=30, banner_timeout=180, auth_timeout=180)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=600)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    code = stdout.channel.recv_exit_status()
    sys.stdout.write(out)
    if err:
        sys.stderr.write("\n[stderr]\n" + err)
    print(f"\n[exit {code}]")
    client.close()


if __name__ == "__main__":
    main()
