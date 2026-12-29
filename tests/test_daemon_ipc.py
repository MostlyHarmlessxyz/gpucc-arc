#!/usr/bin/env python3
"""Check that gpucc --daemon rejects malformed or stalled IPC frames and keeps serving."""

import argparse
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_backend import ENV, compare, reference, require, run, wait_socket

DAEMON_MAGIC = 0x47505543
DCMD_COMPILE = 1
MAX_DAEMON_ENVS = 64
MAX_DAEMON_ARGC = 65536
MAX_DAEMON_REQ_BYTES = 64 << 20


def pack_u32(value: int) -> bytes:
    return struct.pack("<I", value)


def pack_str(text: bytes) -> bytes:
    return pack_u32(len(text)) + text


def send_malformed(sock_path: Path, payload: bytes, label: str) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(5.0)
        conn.connect(str(sock_path))
        try:
            conn.sendall(payload)
        except BrokenPipeError:
            pass
        reply = conn.recv(4)
        require(reply == b"", f"{label}: expected daemon to close without reply, got {reply!r}")


def verify_compile(tmp: Path, client: Path, env: dict, src: Path, expected, tag: str) -> None:
    exe = tmp / f"out_{tag}"
    run([client, "-nostdinc", src, "-o", exe], env, timeout=60)
    compare(exe, expected)


def exercise(tmp: Path, client: Path, sock: Path, env: dict) -> None:
    src = tmp / "hello.c"
    src.write_text("int main(void) { return 42; }\n")
    expected = reference(tmp, [src], status=42)

    verify_compile(tmp, client, env, src, expected, "baseline")

    # 1. Oversized nenv
    for bad_nenv in (MAX_DAEMON_ENVS + 1, 0xFFFFFFFF):
        frame = (
            pack_u32(DAEMON_MAGIC)
            + pack_u32(DCMD_COMPILE)
            + pack_str(str(tmp).encode())
            + pack_u32(bad_nenv)
        )
        send_malformed(sock, frame, f"nenv={bad_nenv}")
        verify_compile(tmp, client, env, src, expected, f"nenv_{bad_nenv}")

    # 2. Oversized rargc and rargc == 0
    for bad_rargc in (0, MAX_DAEMON_ARGC + 1, 0xFFFFFFFF):
        frame = (
            pack_u32(DAEMON_MAGIC)
            + pack_u32(DCMD_COMPILE)
            + pack_str(str(tmp).encode())
            + pack_u32(0)
            + pack_u32(bad_rargc)
        )
        send_malformed(sock, frame, f"rargc={bad_rargc}")
        verify_compile(tmp, client, env, src, expected, f"rargc_{bad_rargc}")

    # 3. The cwd and four arguments exceed the aggregate 64 MiB budget.
    # Stop at the first over-budget length. Sending its body would leave
    # unread bytes on close, turning the expected EOF into ECONNRESET.
    chunk = b"a" * (MAX_DAEMON_REQ_BYTES // 4)
    frame = (
        pack_u32(DAEMON_MAGIC)
        + pack_u32(DCMD_COMPILE)
        + pack_str(str(tmp).encode())
        + pack_u32(0)
        + pack_u32(4)
        + (pack_str(chunk) * 3)
        + pack_u32(len(chunk))
    )
    start = time.monotonic()
    send_malformed(sock, frame, "oversized-bytes")
    require(time.monotonic() - start < 3.0, "daemon waited for the over-budget body")
    verify_compile(tmp, client, env, src, expected, "after_bytes")

    # 4. Stalled half-open socket (must time out after ~5s and close cleanly)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(12.0)
        conn.connect(str(sock))
        t0 = time.monotonic()
        reply = conn.recv(1)
        elapsed = time.monotonic() - t0
        require(reply == b"", f"stalled socket: expected EOF, got {reply!r}")
        require(3.0 <= elapsed <= 10.0, f"stalled socket timeout unexpected: {elapsed:.2f}s")
    verify_compile(tmp, client, env, src, expected, "after_stall")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpucc", type=Path, default=ROOT / "build/gpucc")
    parser.add_argument("--client", type=Path, default=ROOT / "build/gpucc-client")
    options = parser.parse_args()
    gpucc, client = (path.resolve(strict=True) for path in (options.gpucc, options.client))
    with tempfile.TemporaryDirectory(prefix="gpucc-ipc-") as directory:
        tmp = Path(directory)
        sock = tmp / "daemon.sock"
        env = {**ENV, "GPUCC_DAEMON_SOCK": str(sock), "GPUCC_DAEMON_BIN": str(gpucc)}
        server = subprocess.Popen([gpucc, "--daemon", "--daemon-sock", sock], cwd=ROOT, env=env)
        try:
            wait_socket(sock, True, server)
            exercise(tmp, client, sock, env)
            run([client, "--daemon-stop"], env, timeout=30)
            require(server.wait(timeout=30) == 0, "daemon failed to stop cleanly")
        finally:
            if server.poll() is None:
                server.kill()
                server.wait()
    print("PASS daemon IPC malformed frame rejection and stalled socket timeout")
