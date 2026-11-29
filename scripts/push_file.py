"""Upload a local file to the AutoDL box over SFTP (pipelined, large chunks)."""
from __future__ import annotations

import os
import sys
import time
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
    local = Path(sys.argv[1])
    remote = sys.argv[2]
    if not local.exists():
        raise SystemExit(f"missing {local}")
    c = creds()
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(c["host"], port=c["port"], username=c["user"], password=c["password"], timeout=30)
    transport = client.get_transport()
    if transport is not None:
        transport.default_window_size = 64 * 1024 * 1024
        transport.packetizer.REKEY_BYTES = 1 << 30
    sftp = client.open_sftp()
    total = local.stat().st_size
    chunk_size = 4 * 1024 * 1024
    done = 0
    last = 0.0
    t0 = time.time()
    with local.open("rb") as src, sftp.open(remote, "wb") as dst:
        dst.set_pipelined(True)
        while True:
            chunk = src.read(chunk_size)
            if not chunk:
                break
            dst.write(chunk)
            done += len(chunk)
            now = time.time()
            if now - last > 30 or done == total:
                last = now
                print(f"{done/1e9:.2f}/{total/1e9:.2f} GB "
                      f"({done/max(total,1)*100:.1f}%) {done/max(now-t0,1)/1e6:.2f} MB/s",
                      flush=True)
    sftp.close()
    client.close()
    print(f"uploaded {local} -> {remote} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
