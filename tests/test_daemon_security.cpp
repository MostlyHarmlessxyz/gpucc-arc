#include "daemon_security.h"

#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

static constexpr uint32_t DAEMON_MAGIC = 0x47505543u;
static constexpr uint32_t DCMD_COMPILE = 1u;
static constexpr uint32_t DCMD_STOP    = 2u;

#define REQUIRE(cond, msg)                                                     \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static bool write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

static bool read_all_fd(int fd, void *buf, size_t n) {
    uint8_t *p = static_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::read(fd, p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

static void write_u32(std::vector<uint8_t> &b, uint32_t v) {
    uint8_t t[4] = {
        static_cast<uint8_t>(v),
        static_cast<uint8_t>(v >> 8),
        static_cast<uint8_t>(v >> 16),
        static_cast<uint8_t>(v >> 24),
    };
    b.insert(b.end(), t, t + 4);
}

static void write_str(std::vector<uint8_t> &b, const std::string &s) {
    write_u32(b, static_cast<uint32_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}

static bool read_u32_fd(int fd, uint32_t &out) {
    uint8_t t[4];
    if (!read_all_fd(fd, t, 4)) return false;
    out = static_cast<uint32_t>(t[0]) |
          (static_cast<uint32_t>(t[1]) << 8) |
          (static_cast<uint32_t>(t[2]) << 16) |
          (static_cast<uint32_t>(t[3]) << 24);
    return true;
}

static bool read_str_fd(int fd, std::string &out) {
    uint32_t len = 0;
    if (!read_u32_fd(fd, len) || len > (1u << 20)) return false;
    out.resize(len);
    if (len > 0 && !read_all_fd(fd, &out[0], len)) return false;
    return true;
}

static int connect_unix(const std::string &sock_path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        ::close(fd);
        return -1;
    }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static int test_env_allowlist() {
    for (size_t i = 0; i < GPUCC_DAEMON_ENV_KEY_COUNT; i++) {
        const char *k = GPUCC_DAEMON_ENV_KEYS[i];
        REQUIRE(gpucc_daemon_env_key_allowed(k, strlen(k)) == 1, "expected allowlisted key to pass");
    }
    const char *disallowed[] = {
        "PATH",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "GPUCC_DAEMON_SOCK",
        "GPUCC_DAEMON",
        "GPUCC_TRACE_EXTRA",
        "",
    };
    for (const char *k : disallowed) {
        REQUIRE(gpucc_daemon_env_key_allowed(k, strlen(k)) == 0, "expected disallowed key to be rejected");
    }
    std::string embedded_nul("GPUCC_TRACE\0EVIL", 16);
    REQUIRE(gpucc_daemon_env_key_allowed(embedded_nul.data(), embedded_nul.size()) == 0,
            "expected key with embedded NUL to be rejected");
    return 0;
}

static int test_private_dir_and_sock_resolution(const fs::path &tmp) {
    // 1. Reject symlink
    fs::path real_target = tmp / "real_dir";
    fs::create_directory(real_target);
    fs::path sym = tmp / "sym_dir";
    fs::create_directory_symlink(real_target, sym);
    REQUIRE(gpucc_ensure_private_dir(sym.c_str()) == 0, "symlink must be rejected by gpucc_ensure_private_dir");

    // 2. Reject regular file
    fs::path reg = tmp / "reg_file";
    {
        FILE *f = fopen(reg.c_str(), "w");
        REQUIRE(f != nullptr, "create regular file");
        fclose(f);
    }
    REQUIRE(gpucc_ensure_private_dir(reg.c_str()) == 0, "regular file must be rejected");

    // 3. Tighten loose 0755 user-owned dir to 0700
    fs::path loose = tmp / "loose_dir";
    REQUIRE(::mkdir(loose.c_str(), 0755) == 0, "mkdir loose_dir");
    REQUIRE(::chmod(loose.c_str(), 0755) == 0, "chmod loose_dir 0755");
    REQUIRE(gpucc_ensure_private_dir(loose.c_str()) == 1, "loose user dir should be accepted and tightened");
    struct stat st{};
    REQUIRE(::lstat(loose.c_str(), &st) == 0, "lstat loose_dir");
    REQUIRE((st.st_mode & 0777) == 0700, "loose dir must be tightened to 0700");
    REQUIRE(st.st_uid == ::geteuid(), "loose dir must be owned by geteuid()");

    // 4. XDG_RUNTIME_DIR preference + trailing slash handling
    ::unsetenv("GPUCC_DAEMON_SOCK");
    fs::path xdg = tmp / "xdg";
    REQUIRE(::mkdir(xdg.c_str(), 0700) == 0, "mkdir xdg");
    std::string xdg_slash = xdg.string() + "///";
    ::setenv("XDG_RUNTIME_DIR", xdg_slash.c_str(), 1);
    char sock[256];
    REQUIRE(gpucc_resolve_default_daemon_sock(sock, sizeof(sock)) == 1, "resolve with XDG_RUNTIME_DIR");
    std::string expected_xdg = (xdg / "gpucc" / "daemon.sock").string();
    REQUIRE(std::string(sock) == expected_xdg, "resolved path must be $XDG_RUNTIME_DIR/gpucc/daemon.sock");
    REQUIRE(::lstat((xdg / "gpucc").c_str(), &st) == 0, "lstat $XDG_RUNTIME_DIR/gpucc");
    REQUIRE(S_ISDIR(st.st_mode) && (st.st_mode & 0777) == 0700 && st.st_uid == ::geteuid(),
            "$XDG_RUNTIME_DIR/gpucc must be 0700 owned by geteuid()");

    // 5. Fallback to /tmp/gpucc-<euid>/daemon.sock when XDG_RUNTIME_DIR is unset
    ::unsetenv("XDG_RUNTIME_DIR");
    REQUIRE(gpucc_resolve_default_daemon_sock(sock, sizeof(sock)) == 1, "resolve with unset XDG_RUNTIME_DIR");
    char expected_tmp[128];
    snprintf(expected_tmp, sizeof(expected_tmp), "/tmp/gpucc-%u/daemon.sock", (unsigned)::geteuid());
    REQUIRE(std::string(sock) == std::string(expected_tmp), "fallback path must be /tmp/gpucc-<euid>/daemon.sock");
    char expected_tmp_dir[128];
    snprintf(expected_tmp_dir, sizeof(expected_tmp_dir), "/tmp/gpucc-%u", (unsigned)::geteuid());
    REQUIRE(::lstat(expected_tmp_dir, &st) == 0, "lstat /tmp/gpucc-<euid>");
    REQUIRE(S_ISDIR(st.st_mode) && (st.st_mode & 0777) == 0700 && st.st_uid == ::geteuid(),
            "/tmp/gpucc-<euid> must be 0700 owned by geteuid()");

    // 6. Fallback when XDG_RUNTIME_DIR is invalid (relative path)
    ::setenv("XDG_RUNTIME_DIR", "relative/path", 1);
    REQUIRE(gpucc_resolve_default_daemon_sock(sock, sizeof(sock)) == 1, "resolve with relative XDG_RUNTIME_DIR");
    REQUIRE(std::string(sock) == std::string(expected_tmp), "relative XDG_RUNTIME_DIR must fall back to /tmp");

    // 7. GPUCC_DAEMON_SOCK override preserved
    std::string custom = (tmp / "custom.sock").string();
    ::setenv("GPUCC_DAEMON_SOCK", custom.c_str(), 1);
    REQUIRE(gpucc_resolve_default_daemon_sock(sock, sizeof(sock)) == 1, "resolve with GPUCC_DAEMON_SOCK");
    REQUIRE(std::string(sock) == custom, "GPUCC_DAEMON_SOCK override must be preserved");
    ::unsetenv("GPUCC_DAEMON_SOCK");
    return 0;
}

static int test_socket_bind_and_peercred(const fs::path &tmp) {
    fs::path dir = tmp / "sockdir";
    REQUIRE(gpucc_ensure_private_dir(dir.c_str()) == 1, "create private sockdir");
    std::string sock_path = (dir / "daemon.sock").string();

    // Set a known umask and verify it is restored after bind
    mode_t prev = ::umask(0022);
    int srv = gpucc_bind_private_unix_sock(sock_path.c_str());
    mode_t after = ::umask(prev);
    REQUIRE(srv >= 0, "gpucc_bind_private_unix_sock must succeed");
    REQUIRE(after == 0022, "umask must be restored after gpucc_bind_private_unix_sock");

    struct stat st{};
    REQUIRE(::lstat(sock_path.c_str(), &st) == 0, "lstat bound socket");
    REQUIRE(S_ISSOCK(st.st_mode), "bound path must be a socket");
    REQUIRE((st.st_mode & 0777) == 0600, "bound socket must have exact mode 0600");
    REQUIRE(st.st_uid == ::geteuid(), "bound socket must be owned by geteuid()");

    // Verify SO_PEERCRED on same-UID connection
    int cfd_client = connect_unix(sock_path);
    REQUIRE(cfd_client >= 0, "client connect");
    int cfd_srv = ::accept(srv, nullptr, nullptr);
    REQUIRE(cfd_srv >= 0, "server accept");
    REQUIRE(gpucc_verify_peer_euid(cfd_srv) == 1, "same-UID peer must pass SO_PEERCRED");
    ::close(cfd_srv);
    ::close(cfd_client);

    // Non-socket fd must fail SO_PEERCRED
    int pipefd[2];
    REQUIRE(::pipe(pipefd) == 0, "pipe");
    REQUIRE(gpucc_verify_peer_euid(pipefd[0]) == 0, "pipe fd must fail SO_PEERCRED");
    REQUIRE(gpucc_verify_peer_euid(-1) == 0, "invalid fd must fail SO_PEERCRED");
    ::close(pipefd[0]);
    ::close(pipefd[1]);

    // Overlong socket path must fail with ENAMETOOLONG
    std::string too_long(200, 'a');
    errno = 0;
    REQUIRE(gpucc_bind_private_unix_sock(too_long.c_str()) < 0 && errno == ENAMETOOLONG,
            "overlong socket path must fail with ENAMETOOLONG");

    ::close(srv);
    ::unlink(sock_path.c_str());
    return 0;
}

static bool send_compile_frame(
    const std::string &sock_path,
    uint32_t declared_nenv,
    const std::vector<std::pair<std::string, std::string>> &envs,
    const std::vector<std::string> &args,
    uint32_t &rc_out,
    std::string &out_str,
    std::string &err_str)
{
    int fd = connect_unix(sock_path);
    if (fd < 0) return false;

    std::vector<uint8_t> req;
    write_u32(req, DAEMON_MAGIC);
    write_u32(req, DCMD_COMPILE);
    write_str(req, ".");
    write_u32(req, declared_nenv);
    for (const auto &kv : envs) {
        write_str(req, kv.first);
        write_str(req, kv.second);
    }
    write_u32(req, static_cast<uint32_t>(args.size()));
    for (const auto &a : args) write_str(req, a);

    bool ok = write_all_fd(fd, req.data(), req.size());
    if (ok) {
        ok = read_u32_fd(fd, rc_out) && read_str_fd(fd, out_str) && read_str_fd(fd, err_str);
    }
    ::close(fd);
    return ok;
}

static int test_ipc_rejection_and_client(const fs::path &tmp, const char *client_bin) {
    fs::path xdg = tmp / "ipc_xdg";
    REQUIRE(::mkdir(xdg.c_str(), 0700) == 0, "mkdir ipc_xdg");
    ::unsetenv("GPUCC_DAEMON_SOCK");
    ::setenv("XDG_RUNTIME_DIR", xdg.c_str(), 1);

    char sock_buf[256];
    REQUIRE(gpucc_resolve_default_daemon_sock(sock_buf, sizeof(sock_buf)) == 1, "resolve ipc sock");
    std::string sock_path(sock_buf);

    int srv = gpucc_bind_private_unix_sock(sock_path.c_str());
    REQUIRE(srv >= 0, "bind ipc server sock");

    // Preserve baseline PATH and ensure LD_PRELOAD is unset
    const char *orig_path_c = ::getenv("PATH");
    std::string orig_path = orig_path_c ? orig_path_c : "";
    ::unsetenv("LD_PRELOAD");
    ::unsetenv("GPUCC_TRACE");

    std::thread server_thread([&]() {
        while (true) {
            int cfd = ::accept(srv, nullptr, nullptr);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (!gpucc_verify_peer_euid(cfd)) {
                ::close(cfd);
                continue;
            }
            uint32_t magic = 0, cmd = 0;
            if (!read_u32_fd(cfd, magic) || magic != DAEMON_MAGIC || !read_u32_fd(cfd, cmd)) {
                ::close(cfd);
                continue;
            }
            if (cmd == DCMD_STOP) {
                std::vector<uint8_t> resp;
                write_u32(resp, 0u);
                write_str(resp, "");
                write_str(resp, "");
                write_all_fd(cfd, resp.data(), resp.size());
                ::close(cfd);
                break;
            }
            if (cmd != DCMD_COMPILE) {
                ::close(cfd);
                continue;
            }
            std::string cwd;
            uint32_t nenv = 0, rargc = 0;
            if (!read_str_fd(cfd, cwd) || !read_u32_fd(cfd, nenv)) {
                ::close(cfd);
                continue;
            }
            if (nenv > GPUCC_DAEMON_ENV_KEY_COUNT) {
                std::vector<uint8_t> resp;
                write_u32(resp, 1u);
                write_str(resp, "");
                write_str(resp, "gpucc: daemon rejected request: too many environment variables\n");
                write_all_fd(cfd, resp.data(), resp.size());
                ::close(cfd);
                continue;
            }
            std::vector<std::pair<std::string, std::string>> envs(nenv);
            bool ok = true;
            for (uint32_t i = 0; i < nenv && ok; i++) {
                ok = read_str_fd(cfd, envs[i].first) && read_str_fd(cfd, envs[i].second);
            }
            if (ok) ok = read_u32_fd(cfd, rargc);
            std::vector<std::string> args(rargc);
            for (uint32_t i = 0; i < rargc && ok; i++) {
                ok = read_str_fd(cfd, args[i]);
            }
            if (!ok) {
                ::close(cfd);
                continue;
            }
            bool env_allowed = true;
            for (const auto &kv : envs) {
                if (!gpucc_daemon_env_key_allowed(kv.first.data(), kv.first.size())) {
                    env_allowed = false;
                    break;
                }
            }
            if (!env_allowed) {
                std::vector<uint8_t> resp;
                write_u32(resp, 1u);
                write_str(resp, "");
                write_str(resp, "gpucc: daemon rejected request: disallowed environment variable\n");
                write_all_fd(cfd, resp.data(), resp.size());
                ::close(cfd);
                continue;
            }
            for (size_t i = 0; i < GPUCC_DAEMON_ENV_KEY_COUNT; i++) ::unsetenv(GPUCC_DAEMON_ENV_KEYS[i]);
            for (const auto &kv : envs) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);

            std::vector<uint8_t> resp;
            write_u32(resp, 0u);
            write_str(resp, "OK\n");
            write_str(resp, "");
            write_all_fd(cfd, resp.data(), resp.size());
            ::close(cfd);
        }
    });

    uint32_t rc = 0;
    std::string out, err;

    // 1. Disallowed PATH must be rejected and must not alter environ
    REQUIRE(send_compile_frame(sock_path, 1, {{"PATH", "/tmp/attacker"}}, {"gpucc"}, rc, out, err),
            "send PATH attack frame");
    REQUIRE(rc == 1, "PATH frame must return rc=1");
    REQUIRE(err.find("disallowed environment variable") != std::string::npos, "expected error message for PATH");
    const char *cur_path = ::getenv("PATH");
    REQUIRE((cur_path ? std::string(cur_path) : std::string()) == orig_path, "PATH must remain unchanged");

    // 2. Disallowed LD_PRELOAD must be rejected and must not alter environ
    REQUIRE(send_compile_frame(sock_path, 1, {{"LD_PRELOAD", "/tmp/evil.so"}}, {"gpucc"}, rc, out, err),
            "send LD_PRELOAD attack frame");
    REQUIRE(rc == 1, "LD_PRELOAD frame must return rc=1");
    REQUIRE(::getenv("LD_PRELOAD") == nullptr, "LD_PRELOAD must remain unset");

    // 3. nenv > GPUCC_DAEMON_ENV_KEY_COUNT must be rejected
    REQUIRE(send_compile_frame(sock_path, GPUCC_DAEMON_ENV_KEY_COUNT + 1, {}, {}, rc, out, err),
            "send excessive nenv frame");
    REQUIRE(rc == 1, "excessive nenv frame must return rc=1");
    REQUIRE(err.find("too many environment variables") != std::string::npos, "expected error message for excessive nenv");

    // 4. Valid allowlisted key must succeed
    REQUIRE(send_compile_frame(sock_path, 1, {{"GPUCC_TRACE", "1"}}, {"gpucc"}, rc, out, err),
            "send valid GPUCC_TRACE frame");
    REQUIRE(rc == 0 && out == "OK\n", "valid allowlisted frame must succeed");
    const char *trace_v = ::getenv("GPUCC_TRACE");
    REQUIRE(trace_v && std::string(trace_v) == "1", "GPUCC_TRACE should be set to 1");

    // 5. Real gpucc-client connects via default XDG_RUNTIME_DIR socket and stops cleanly
    if (client_bin && client_bin[0]) {
        pid_t pid = ::fork();
        REQUIRE(pid >= 0, "fork gpucc-client compile");
        if (pid == 0) {
            ::setenv("XDG_RUNTIME_DIR", xdg.c_str(), 1);
            ::unsetenv("GPUCC_DAEMON_SOCK");
            ::setenv("GPUCC_TRACE", "1", 1);
            ::setenv("ATTACKER_EXTRA_VAR", "nope", 1);
            char *argv[] = { const_cast<char *>(client_bin), const_cast<char *>("--version"), nullptr };
            ::execv(client_bin, argv);
            _exit(127);
        }
        int status = 0;
        REQUIRE(::waitpid(pid, &status, 0) == pid, "waitpid gpucc-client compile");
        REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 0, "gpucc-client compile request must succeed");
        REQUIRE(::getenv("ATTACKER_EXTRA_VAR") == nullptr, "server must not inherit non-allowlisted client env");

        pid = ::fork();
        REQUIRE(pid >= 0, "fork gpucc-client stop");
        if (pid == 0) {
            ::setenv("XDG_RUNTIME_DIR", xdg.c_str(), 1);
            ::unsetenv("GPUCC_DAEMON_SOCK");
            char *argv[] = { const_cast<char *>(client_bin), const_cast<char *>("--daemon-stop"), nullptr };
            ::execv(client_bin, argv);
            _exit(127);
        }
        status = 0;
        REQUIRE(::waitpid(pid, &status, 0) == pid, "waitpid gpucc-client stop");
        REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 0, "gpucc-client --daemon-stop must succeed");
    } else {
        int fd = connect_unix(sock_path);
        REQUIRE(fd >= 0, "connect for stop");
        std::vector<uint8_t> req;
        write_u32(req, DAEMON_MAGIC);
        write_u32(req, DCMD_STOP);
        REQUIRE(write_all_fd(fd, req.data(), req.size()), "send stop");
        ::close(fd);
    }

    server_thread.join();
    ::close(srv);
    ::unlink(sock_path.c_str());
    return 0;
}

int main(int argc, char **argv) {
    const char *client_bin = (argc > 1) ? argv[1] : nullptr;

    char tmp_pat[] = "/tmp/gpucc_sec_test_XXXXXX";
    REQUIRE(::mkdtemp(tmp_pat) != nullptr, "mkdtemp");
    fs::path tmp(tmp_pat);

    int rc = 0;
    if (rc == 0) rc = test_env_allowlist();
    if (rc == 0) rc = test_private_dir_and_sock_resolution(tmp);
    if (rc == 0) rc = test_socket_bind_and_peercred(tmp);
    if (rc == 0) rc = test_ipc_rejection_and_client(tmp, client_bin);

    std::error_code ec;
    fs::remove_all(tmp, ec);

    if (rc == 0) {
        printf("PASS daemon security tests (0700 dir, 0600 socket, SO_PEERCRED, ENV_KEYS allowlist)\n");
    }
    return rc;
}
