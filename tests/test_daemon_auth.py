#!/usr/bin/env python3
"""Regression tests for gpucc daemon socket directory and SO_PEERCRED authentication."""

import argparse
import os
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DAEMON_MAGIC = 0x47505543
DCMD_COMPILE = 1
DCMD_STOP = 2


def require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def pack_str(s: bytes) -> bytes:
    return struct.pack("<I", len(s)) + s


def read_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def read_u32(conn: socket.socket):
    data = read_exact(conn, 4)
    if len(data) < 4:
        return None
    return struct.unpack("<I", data)[0]


def read_str(conn: socket.socket):
    n = read_u32(conn)
    if n is None:
        return None
    data = read_exact(conn, n)
    if len(data) < n:
        return None
    return data


def start_mock_same_uid_daemon(sock_path: Path, reply_rc=0, reply_out=b"SAME_UID_OK\n", reply_err=b""):
    """Run a minimal same-UID mock daemon speaking the gpucc daemon wire protocol."""
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    srv.listen(8)
    srv.settimeout(0.2)

    received = []
    stop_evt = threading.Event()

    def serve():
        try:
            while not stop_evt.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(2.0)
                    magic = read_u32(conn)
                    cmd = read_u32(conn)
                    if magic != DAEMON_MAGIC or cmd is None:
                        continue
                    if cmd == DCMD_STOP:
                        received.append({"cmd": "stop"})
                        resp = struct.pack("<I", 0) + pack_str(b"") + pack_str(b"")
                        conn.sendall(resp)
                        stop_evt.set()
                        break
                    if cmd == DCMD_COMPILE:
                        cwd = read_str(conn)
                        nenv = read_u32(conn)
                        envs = {}
                        for _ in range(nenv or 0):
                            k = read_str(conn)
                            v = read_str(conn)
                            if k is not None and v is not None:
                                envs[k.decode()] = v.decode()
                        narg = read_u32(conn)
                        args = []
                        for _ in range(narg or 0):
                            a = read_str(conn)
                            if a is not None:
                                args.append(a.decode())
                        received.append({"cmd": "compile", "cwd": cwd.decode() if cwd else "", "envs": envs, "args": args})
                        resp = struct.pack("<I", reply_rc & 0xFFFFFFFF) + pack_str(reply_out) + pack_str(reply_err)
                        conn.sendall(resp)
        finally:
            srv.close()
            try:
                sock_path.unlink()
            except OSError:
                pass

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    return stop_evt, t, received


def can_sudo_nobody() -> bool:
    r = subprocess.run(["sudo", "-n", "-u", "nobody", "id", "-u"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return r.returncode == 0 and r.stdout.strip() == "65534"


def test_cross_uid_client_rejection(client: Path):
    """Verify gpucc-client rejects a nobody-owned listener on legacy default path and --daemon-sock."""
    if not can_sudo_nobody():
        print("SKIP cross-UID client rejection (sudo -n -u nobody unavailable)")
        return

    my_uid = os.geteuid()
    legacy_sock = Path(f"/tmp/gpucc_daemon_{my_uid}.sock")
    with tempfile.TemporaryDirectory(prefix="gpucc-xuid-") as td:
        td_path = Path(td)
        os.chmod(td_path, 0o755)
        log_file = td_path / "peer.log"
        ready_file = td_path / "peer.ready"
        listener_script = td_path / "peer_listener.py"
        listener_script.write_text(
            "import os, socket, struct, sys\n"
            "sock_path, ready_path, log_path = sys.argv[1:4]\n"
            "try:\n"
            "    os.unlink(sock_path)\n"
            "except FileNotFoundError:\n"
            "    pass\n"
            "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
            "s.bind(sock_path)\n"
            "os.chmod(sock_path, 0o666)\n"
            "s.listen(8)\n"
            "s.settimeout(10.0)\n"
            "with open(ready_path, 'w') as f:\n"
            "    f.write('ready\\n')\n"
            "for _ in range(8):\n"
            "    try:\n"
            "        conn, _ = s.accept()\n"
            "    except socket.timeout:\n"
            "        break\n"
            "    with conn:\n"
            "        conn.settimeout(0.3)\n"
            "        try:\n"
            "            data = conn.recv(4096)\n"
            "        except Exception:\n"
            "            data = b''\n"
            "        with open(log_path, 'ab') as lf:\n"
            "            lf.write(b'CONN:' + data + b'\\n')\n"
            "        spoof = b'MARKER_SPOOFED_STDOUT\\n'\n"
            "        resp = struct.pack('<II', 0, len(spoof)) + spoof + struct.pack('<I', 0)\n"
            "        try:\n"
            "            conn.sendall(resp)\n"
            "        except OSError:\n"
            "            pass\n"
        )
        os.chmod(listener_script, 0o644)
        log_file.write_bytes(b"")
        os.chmod(log_file, 0o666)
        os.chmod(td_path, 0o777)

        nobody_py = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
        proc = subprocess.Popen(
            ["sudo", "-n", "-u", "nobody", nobody_py, str(listener_script),
             str(legacy_sock), str(ready_file), str(log_file)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        try:
            deadline = time.monotonic() + 5.0
            while not ready_file.exists():
                require(time.monotonic() < deadline, "nobody listener failed to start")
                if proc.poll() is not None:
                    raise AssertionError(f"nobody listener exited early: {proc.stderr.read().decode()}")
                time.sleep(0.02)

            # 1) Default path (no --daemon-sock): must NOT touch legacy /tmp/gpucc_daemon_<uid>.sock
            env_default = {k: v for k, v in os.environ.items() if k not in ("GPUCC_DAEMON_SOCK", "XDG_RUNTIME_DIR")}
            env_default["GPUCC_DAEMON_BIN"] = "/bin/false"
            t0 = time.monotonic()
            r1 = subprocess.run(
                [str(client), "-DMARKER_ARG=inert_value", "dummy_input.c"],
                env=env_default, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5
            )
            dt1 = time.monotonic() - t0
            require(r1.returncode != 0, "gpucc-client unexpectedly succeeded on default path")
            require(b"MARKER_SPOOFED_STDOUT" not in r1.stdout, "gpucc-client accepted spoofed stdout on default path")
            require(dt1 < 3.0, f"gpucc-client took too long ({dt1:.2f}s) when daemon binary exited")
            require(log_file.read_bytes() == b"", f"nobody listener received connection on default path: {log_file.read_bytes()!r}")

            # 2) Explicit --daemon-sock pointing to nobody-owned socket: SO_PEERCRED must reject immediately
            t0 = time.monotonic()
            r2 = subprocess.run(
                [str(client), "--daemon-sock", str(legacy_sock), "-DMARKER_ARG=inert_value", "dummy_input.c"],
                env=env_default, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5
            )
            dt2 = time.monotonic() - t0
            require(r2.returncode != 0, "gpucc-client unexpectedly succeeded with --daemon-sock to nobody")
            require(b"MARKER_SPOOFED_STDOUT" not in r2.stdout, "gpucc-client accepted spoofed stdout via --daemon-sock")
            require(b"peer UID mismatch" in r2.stderr, f"expected peer UID mismatch diagnostic, got: {r2.stderr!r}")
            require(dt2 < 2.0, f"gpucc-client looped on peer UID mismatch ({dt2:.2f}s)")
            peer_log = log_file.read_bytes()
            require(b"MARKER_ARG" not in peer_log, f"gpucc-client leaked argv to foreign peer: {peer_log!r}")

            # 3) Explicit GPUCC_DAEMON_SOCK pointing to nobody-owned socket
            env_sock = dict(env_default, GPUCC_DAEMON_SOCK=str(legacy_sock))
            t0 = time.monotonic()
            r3 = subprocess.run(
                [str(client), "-DMARKER_ARG=inert_value", "dummy_input.c"],
                env=env_sock, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5
            )
            dt3 = time.monotonic() - t0
            require(r3.returncode != 0, "gpucc-client unexpectedly succeeded with GPUCC_DAEMON_SOCK to nobody")
            require(b"MARKER_SPOOFED_STDOUT" not in r3.stdout, "gpucc-client accepted spoofed stdout via GPUCC_DAEMON_SOCK")
            require(dt3 < 2.0, f"gpucc-client looped on GPUCC_DAEMON_SOCK peer mismatch ({dt3:.2f}s)")
            require(b"MARKER_ARG" not in log_file.read_bytes(), "gpucc-client leaked argv via GPUCC_DAEMON_SOCK")

            # 4) --daemon-stop pointing to nobody-owned socket must fail and not send DCMD_STOP
            r4 = subprocess.run(
                [str(client), "--daemon-stop", "--daemon-sock", str(legacy_sock)],
                env=env_default, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5
            )
            require(r4.returncode != 0, "--daemon-stop unexpectedly succeeded against foreign peer")
            require(b"peer UID mismatch" in r4.stderr, f"expected peer UID mismatch on stop, got: {r4.stderr!r}")
        finally:
            if proc.poll() is None:
                subprocess.run(["sudo", "-n", "-u", "nobody", "pkill", "-f", str(listener_script)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            subprocess.run(["sudo", "-n", "-u", "nobody", "rm", "-f", str(legacy_sock)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("PASS cross-UID gpucc-client rejection")


def test_same_uid_and_xdg_fallback(client: Path):
    """Verify same-UID compilation/stop and XDG_RUNTIME_DIR validation/fallback."""
    base_env = {k: v for k, v in os.environ.items() if k not in ("GPUCC_DAEMON_SOCK", "XDG_RUNTIME_DIR")}
    base_env["GPUCC_DAEMON_BIN"] = "/bin/false"

    # 1) Valid private 0700 XDG_RUNTIME_DIR -> $XDG_RUNTIME_DIR/gpucc/daemon.sock
    with tempfile.TemporaryDirectory(prefix="gpucc-xdg-") as td:
        xdg = Path(td)
        os.chmod(xdg, 0o700)
        sock = xdg / "gpucc" / "daemon.sock"
        sock.parent.mkdir(mode=0o700)
        stop_evt, thread, received = start_mock_same_uid_daemon(
            sock, reply_rc=7, reply_out=b"XDG_STDOUT\n", reply_err=b"XDG_STDERR\n"
        )
        try:
            env = dict(base_env, XDG_RUNTIME_DIR=str(xdg) + "/")
            r = subprocess.run(
                [str(client), "-DMARKER=same_uid", "hello.c"],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5
            )
            require(r.returncode == 7, f"expected rc=7, got {r.returncode}, stderr={r.stderr!r}")
            require(r.stdout == b"XDG_STDOUT\n", f"unexpected stdout: {r.stdout!r}")
            require(r.stderr == b"XDG_STDERR\n", f"unexpected stderr: {r.stderr!r}")
            require(len(received) == 1 and "-DMARKER=same_uid" in received[0]["args"], f"bad payload: {received}")
            require((stat.S_IMODE(sock.parent.stat().st_mode)) == 0o700, "gpucc runtime dir not 0700")

            r_stop = subprocess.run([str(client), "--daemon-stop"], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
            require(r_stop.returncode == 0, f"--daemon-stop failed: {r_stop.stderr!r}")
            thread.join(timeout=3)
            require(any(item["cmd"] == "stop" for item in received), "daemon did not receive DCMD_STOP")
        finally:
            stop_evt.set()
            thread.join(timeout=2)

    # 2) Unsafe XDG_RUNTIME_DIR values (relative, 0755, symlink, /tmp) must fall back to /tmp/gpucc-<euid>/daemon.sock
    fallback_dir = Path(f"/tmp/gpucc-{os.geteuid()}")
    fallback_sock = fallback_dir / "daemon.sock"
    existed_before = fallback_dir.exists()
    with tempfile.TemporaryDirectory(prefix="gpucc-badxdg-") as td:
        td_path = Path(td)
        loose_dir = td_path / "loose"
        loose_dir.mkdir(mode=0o755)
        os.chmod(loose_dir, 0o755)
        real_priv = td_path / "real_priv"
        real_priv.mkdir(mode=0o700)
        sym_dir = td_path / "sym"
        sym_dir.symlink_to(real_priv)

        fallback_dir.mkdir(mode=0o700, exist_ok=True)
        os.chmod(fallback_dir, 0o700)
        stop_evt, thread, received = start_mock_same_uid_daemon(
            fallback_sock, reply_rc=0, reply_out=b"FALLBACK_OK\n"
        )
        try:
            for bad_xdg in (None, "", "relative/xdg", str(loose_dir), str(sym_dir), "/tmp"):
                env = dict(base_env)
                if bad_xdg is not None:
                    env["XDG_RUNTIME_DIR"] = bad_xdg
                r = subprocess.run(
                    [str(client), "fallback.c"],
                    env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5
                )
                require(r.returncode == 0 and r.stdout == b"FALLBACK_OK\n",
                        f"fallback failed for XDG_RUNTIME_DIR={bad_xdg!r}: rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")
            require((stat.S_IMODE(fallback_dir.stat().st_mode)) == 0o700, "fallback dir mode not 0700")
            require(fallback_dir.stat().st_uid == os.geteuid(), "fallback dir not owned by euid")
        finally:
            stop_evt.set()
            thread.join(timeout=2)
            if not existed_before:
                shutil.rmtree(fallback_dir, ignore_errors=True)

    print("PASS same-UID client & XDG_RUNTIME_DIR fallback")


def test_daemon_sock_header_cpp():
    """Compile and run a C++17 harness against src/daemon_sock.h (mirrors src/main.cu)."""
    with tempfile.TemporaryDirectory(prefix="gpucc-hdr-") as td:
        td_path = Path(td)
        harness_src = td_path / "harness.cpp"
        harness_bin = td_path / "harness"
        harness_src.write_text(r'''
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include "daemon_sock.h"

int main(int argc, char** argv) {
    if (argc == 3 && strcmp(argv[1], "--accept-once") == 0) {
        char err[256] = {};
        int srv = gpucc_daemon_bind(argv[2], err, sizeof(err));
        if (srv < 0) {
            fprintf(stderr, "bind failed: %s\n", err);
            return 2;
        }
        struct stat st{};
        if (lstat(argv[2], &st) != 0 || (st.st_mode & 0777) != 0600) {
            fprintf(stderr, "socket mode not 0600: %o\n", (unsigned)(st.st_mode & 0777));
            return 3;
        }
        printf("READY\n");
        fflush(stdout);
        // First connection expected from foreign peer -> must return -1 with EACCES
        int cfd = gpucc_daemon_accept(srv);
        if (cfd >= 0 || errno != EACCES) {
            fprintf(stderr, "expected EACCES on foreign peer, got cfd=%d errno=%d\n", cfd, errno);
            if (cfd >= 0) close(cfd);
            close(srv);
            return 4;
        }
        // Second connection expected from same UID -> must succeed
        cfd = gpucc_daemon_accept(srv);
        if (cfd < 0) {
            fprintf(stderr, "expected same-UID accept to succeed, errno=%d\n", errno);
            close(srv);
            return 5;
        }
        const char msg[] = "OK";
        if (write(cfd, msg, 2) != 2) return 6;
        close(cfd);
        close(srv);
        unlink(argv[2]);
        return 0;
    }

    char err[256] = {};
    // 1. Reject binding directly in /tmp
    int srv = gpucc_daemon_bind("/tmp/gpucc_should_fail.sock", err, sizeof(err));
    assert(srv < 0);

    // 2. Reject overly long path
    std::string long_path(200, 'a');
    long_path[0] = '/';
    srv = gpucc_daemon_bind(long_path.c_str(), err, sizeof(err));
    assert(srv < 0 && errno == ENAMETOOLONG);
    int peer_rej = 0;
    assert(gpucc_daemon_connect(long_path.c_str(), &peer_rej) < 0 && errno == ENAMETOOLONG && !peer_rej);

    // 3. Reject binding in 0755 directory
    std::string base = argv[1];
    std::string loose = base + "/loose";
    assert(mkdir(loose.c_str(), 0755) == 0);
    assert(chmod(loose.c_str(), 0755) == 0);
    std::string loose_sock = loose + "/daemon.sock";
    assert(gpucc_daemon_bind(loose_sock.c_str(), err, sizeof(err)) < 0);

    // 4. Reject overwriting regular file inside 0700 dir
    std::string priv = base + "/priv";
    assert(mkdir(priv.c_str(), 0700) == 0);
    std::string regfile = priv + "/not_a_sock";
    FILE* f = fopen(regfile.c_str(), "w");
    assert(f != nullptr);
    fclose(f);
    assert(gpucc_daemon_bind(regfile.c_str(), err, sizeof(err)) < 0);

    // 5. Bind + same-UID connect + accept inside 0700 dir (auto-creating parent dir)
    std::string auto_sock = base + "/auto_priv/daemon.sock";
    srv = gpucc_daemon_bind(auto_sock.c_str(), err, sizeof(err));
    assert(srv >= 0);
    struct stat st{};
    assert(lstat((base + "/auto_priv").c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
    assert(lstat(auto_sock.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);

    int cfd = gpucc_daemon_connect(auto_sock.c_str(), &peer_rej);
    assert(cfd >= 0 && !peer_rej);
    int afd = gpucc_daemon_accept(srv);
    assert(afd >= 0);
    close(cfd);
    close(afd);
    close(srv);
    unlink(auto_sock.c_str());

    return 0;
}
''')
        comp = subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", f"-I{ROOT / 'src'}",
             str(harness_src), "-o", str(harness_bin)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        require(comp.returncode == 0, f"C++17 harness compile failed:\n{comp.stderr}")
        require(comp.stderr == "", f"C++17 harness had compiler warnings:\n{comp.stderr}")

        run_dir = td_path / "run"
        run_dir.mkdir(mode=0o700)
        r = subprocess.run([str(harness_bin), str(run_dir)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
        require(r.returncode == 0, f"C++17 harness failed: {r.stderr}")

        if can_sudo_nobody():
            # Test server-side SO_PEERCRED rejection on accept() by relaxing perms AFTER bind
            srv_dir = td_path / "srv"
            srv_dir.mkdir(mode=0o700)
            srv_sock = srv_dir / "daemon.sock"
            os.chmod(td_path, 0o755)
            p = subprocess.Popen([str(harness_bin), "--accept-once", str(srv_sock)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                line = p.stdout.readline().strip()
                if line != "READY":
                    raise AssertionError(f"server not ready: {line!r} err={p.stderr.read()}")
                # Temporarily open permissions so nobody can reach connect(), testing SO_PEERCRED in accept()
                os.chmod(srv_dir, 0o755)
                os.chmod(srv_sock, 0o666)
                nobody_py = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
                subprocess.run(
                    ["sudo", "-n", "-u", "nobody", nobody_py, "-c",
                     f"import socket; s=socket.socket(socket.AF_UNIX); s.connect({str(srv_sock)!r}); s.recv(16)"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5
                )
                # Now connect as same UID; server must still be alive and reply "OK"
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(3.0)
                    s.connect(str(srv_sock))
                    require(s.recv(16) == b"OK", "same-UID client did not receive OK after foreign rejection")
                rc = p.wait(timeout=5)
                if rc != 0:
                    raise AssertionError(f"accept-once server failed with rc={rc}: {p.stderr.read()}")
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()

    print("PASS C++17 daemon_sock.h bind/accept/peercred checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, default=ROOT / "build/gpucc-client")
    opts = parser.parse_args()
    client = opts.client.resolve(strict=True)
    test_cross_uid_client_rejection(client)
    test_same_uid_and_xdg_fallback(client)
    test_daemon_sock_header_cpp()
    print("ALL DAEMON AUTH TESTS PASSED")
