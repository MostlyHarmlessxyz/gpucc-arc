#include "../src/daemon_ipc.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <signal.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

static void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

static bool send_valid_and_expect_ok(const std::string& sock_path, const std::string& marker) {
    int fd = connect_daemon_sock(sock_path);
    if (fd < 0) return false;
    std::vector<uint8_t> req;
    write_u32(req, DAEMON_MAGIC);
    write_u32(req, DCMD_COMPILE);
    write_str(req, "/tmp");
    write_u32(req, 1);
    write_str(req, "GPUCC_TRACE");
    write_str(req, "1");
    write_u32(req, 2);
    write_str(req, "gpucc");
    write_str(req, marker);
    if (!write_all_fd(fd, req.data(), req.size())) {
        ::close(fd);
        return false;
    }
    uint32_t rc = 1;
    std::string out, err;
    size_t rem = MAX_DAEMON_REQ_BYTES;
    bool ok = read_u32_fd(fd, rc) && read_str_fd(fd, out, rem) && read_str_fd(fd, err, rem);
    ::close(fd);
    return ok && rc == 0 && out == marker && err.empty();
}

static bool expect_rejected(const std::string& sock_path, const std::vector<uint8_t>& frame) {
    int fd = connect_daemon_sock(sock_path);
    if (fd < 0) return false;
    (void)write_all_fd(fd, frame.data(), frame.size());
    uint32_t rc = 0;
    bool got_reply = read_u32_fd(fd, rc);
    ::close(fd);
    return !got_reply;
}

static void test_default_socket_timeouts() {
    int sv[2] = {-1, -1};
    check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair failed");
    check(configure_daemon_client_socket(sv[0]), "configure_daemon_client_socket failed");

    struct timeval rcv{}, snd{};
    socklen_t len = sizeof(rcv);
    check(::getsockopt(sv[0], SOL_SOCKET, SO_RCVTIMEO, &rcv, &len) == 0, "getsockopt SO_RCVTIMEO failed");
    len = sizeof(snd);
    check(::getsockopt(sv[0], SOL_SOCKET, SO_SNDTIMEO, &snd, &len) == 0, "getsockopt SO_SNDTIMEO failed");
    check(rcv.tv_sec == DAEMON_IO_TIMEOUT_SEC && rcv.tv_usec == 0, "unexpected default SO_RCVTIMEO");
    check(snd.tv_sec == DAEMON_IO_TIMEOUT_SEC && snd.tv_usec == 0, "unexpected default SO_SNDTIMEO");
    ::close(sv[0]);
    ::close(sv[1]);
}

static void test_byte_budget_bounds() {
    // 1. Single string exceeding byte budget must be rejected without reading payload.
    {
        int sv[2] = {-1, -1};
        check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair failed");
        std::vector<uint8_t> frame;
        write_str(frame, "/tmp"); // 4 bytes
        write_u32(frame, 0);      // nenv = 0
        write_u32(frame, 1);      // rargc = 1
        write_u32(frame, 1024);   // exceeds 256-byte test budget
        check(write_all_fd(sv[1], frame.data(), frame.size()), "write failed");
        ::shutdown(sv[1], SHUT_WR);

        DaemonCompileRequest req;
        check(!read_daemon_compile_request(sv[0], req, 256), "expected single oversized string rejection");
        ::close(sv[0]);
        ::close(sv[1]);
    }

    // 2. Multiple smaller strings whose aggregate exceeds the byte budget must be rejected.
    {
        int sv[2] = {-1, -1};
        check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair failed");
        std::vector<uint8_t> frame;
        write_str(frame, "/tmp"); // 4 bytes
        write_u32(frame, 0);      // nenv = 0
        write_u32(frame, 4);      // rargc = 4
        std::string chunk(80, 'a');
        for (int i = 0; i < 4; ++i) write_str(frame, chunk); // 4 * 80 + 4 = 324 > 256
        check(write_all_fd(sv[1], frame.data(), frame.size()), "write failed");
        ::shutdown(sv[1], SHUT_WR);

        DaemonCompileRequest req;
        check(!read_daemon_compile_request(sv[0], req, 256), "expected aggregate budget rejection");
        ::close(sv[0]);
        ::close(sv[1]);
    }

    // 3. Request within budget succeeds.
    {
        int sv[2] = {-1, -1};
        check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair failed");
        std::vector<uint8_t> frame;
        write_str(frame, "/tmp"); // 4 bytes
        write_u32(frame, 1);
        write_str(frame, "GPUCC_TRACE");
        write_str(frame, "1");
        write_u32(frame, 2);
        write_str(frame, "gpucc");
        write_str(frame, "foo.c");
        check(write_all_fd(sv[1], frame.data(), frame.size()), "write failed");
        ::shutdown(sv[1], SHUT_WR);

        DaemonCompileRequest req;
        check(read_daemon_compile_request(sv[0], req, 256), "expected valid request within budget");
        check(req.cwd == "/tmp", "cwd mismatch");
        check(req.envs.size() == 1 && req.envs[0].first == "GPUCC_TRACE" && req.envs[0].second == "1", "env mismatch");
        check(req.args.size() == 2 && req.args[0] == "gpucc" && req.args[1] == "foo.c", "args mismatch");
        ::close(sv[0]);
        ::close(sv[1]);
    }
}

static void test_server_loop_and_timeouts() {
    char tmpdir[] = "/tmp/gpucc-ipc-test-XXXXXX";
    check(::mkdtemp(tmpdir) != nullptr, "mkdtemp failed");
    std::string sock_path = std::string(tmpdir) + "/daemon.sock";

    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    check(srv >= 0, "socket failed");
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    check(sock_path.size() < sizeof(addr.sun_path), "sock path too long");
    std::memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    check(::bind(srv, (struct sockaddr*)&addr, sizeof(addr)) == 0, "bind failed");
    check(::listen(srv, 16) == 0, "listen failed");

    // Use a 200ms timeout and 4 KiB request budget in the test server so stalled-socket
    // and byte-budget tests execute quickly while exercising the exact production code.
    constexpr int TEST_TIMEOUT_USEC = 200000;
    constexpr size_t TEST_MAX_BYTES = 4096;
    std::atomic<int> rejected_count{0};

    std::thread server([&]() {
        while (true) {
            int cfd = ::accept(srv, nullptr, nullptr);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                break;
            }
            struct FdGuard {
                int fd;
                ~FdGuard() { if (fd >= 0) ::close(fd); }
            } cfd_guard{cfd};

            if (!configure_daemon_client_socket(cfd, 0, TEST_TIMEOUT_USEC)) {
                rejected_count++;
                continue;
            }

            bool should_stop = false;
            try {
                uint32_t magic = 0, cmd = 0;
                if (!read_u32_fd(cfd, magic) || magic != DAEMON_MAGIC || !read_u32_fd(cfd, cmd)) {
                    rejected_count++;
                    continue;
                }
                if (cmd == DCMD_STOP) {
                    std::vector<uint8_t> resp;
                    write_u32(resp, 0);
                    write_str(resp, "");
                    write_str(resp, "");
                    write_all_fd(cfd, resp.data(), resp.size());
                    should_stop = true;
                } else if (cmd == DCMD_COMPILE) {
                    DaemonCompileRequest req;
                    if (!read_daemon_compile_request(cfd, req, TEST_MAX_BYTES)) {
                        rejected_count++;
                        continue;
                    }
                    std::vector<uint8_t> resp;
                    write_u32(resp, 0);
                    write_str(resp, req.args.size() > 1 ? req.args[1] : req.args[0]);
                    write_str(resp, "");
                    write_all_fd(cfd, resp.data(), resp.size());
                } else {
                    rejected_count++;
                }
            } catch (const std::bad_alloc&) {
                rejected_count++;
                continue;
            }
            if (should_stop) break;
        }
    });

    // Baseline valid request
    check(send_valid_and_expect_ok(sock_path, "baseline-ok"), "baseline valid request failed");

    // 1. Oversized nenv (MAX_DAEMON_ENVS + 1 and UINT32_MAX)
    for (uint32_t bad_nenv : {MAX_DAEMON_ENVS + 1u, UINT32_MAX}) {
        std::vector<uint8_t> frame;
        write_u32(frame, DAEMON_MAGIC);
        write_u32(frame, DCMD_COMPILE);
        write_str(frame, "/tmp");
        write_u32(frame, bad_nenv);
        check(expect_rejected(sock_path, frame), "oversized nenv should be rejected");
        check(send_valid_and_expect_ok(sock_path, "after-bad-nenv"), "daemon failed after oversized nenv");
    }

    // 2. Oversized rargc (MAX_DAEMON_ARGC + 1 and UINT32_MAX) and rargc == 0
    for (uint32_t bad_rargc : {0u, MAX_DAEMON_ARGC + 1u, UINT32_MAX}) {
        std::vector<uint8_t> frame;
        write_u32(frame, DAEMON_MAGIC);
        write_u32(frame, DCMD_COMPILE);
        write_str(frame, "/tmp");
        write_u32(frame, 0);
        write_u32(frame, bad_rargc);
        check(expect_rejected(sock_path, frame), "invalid rargc should be rejected");
        check(send_valid_and_expect_ok(sock_path, "after-bad-rargc"), "daemon failed after invalid rargc");
    }

    // 3. Aggregate request exceeding byte budget
    {
        std::vector<uint8_t> frame;
        write_u32(frame, DAEMON_MAGIC);
        write_u32(frame, DCMD_COMPILE);
        write_str(frame, "/tmp");
        write_u32(frame, 0);
        write_u32(frame, 5);
        std::string payload(1024, 'x');
        for (int i = 0; i < 5; ++i) write_str(frame, payload); // 5120 + 4 > 4096
        check(expect_rejected(sock_path, frame), "oversized aggregate request should be rejected");
        check(send_valid_and_expect_ok(sock_path, "after-oversized-bytes"), "daemon failed after oversized request");
    }

    // 4. Stalled half-open socket (connects, sends nothing)
    {
        int stalled = connect_daemon_sock(sock_path);
        check(stalled >= 0, "stalled connect failed");
        auto t0 = std::chrono::steady_clock::now();
        // Wait for server to time out and close its side.
        uint8_t b = 0;
        ssize_t r = ::read(stalled, &b, 1);
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        ::close(stalled);
        check(r == 0, "expected EOF after server receive timeout");
        check(elapsed_ms >= 150 && elapsed_ms < 2000, "stalled socket timeout duration out of expected range");
        check(send_valid_and_expect_ok(sock_path, "after-stalled-empty"), "daemon failed after stalled socket");
    }

    // 5. Partially sent frame that stalls mid-request
    {
        int stalled = connect_daemon_sock(sock_path);
        check(stalled >= 0, "partial stalled connect failed");
        std::vector<uint8_t> partial;
        write_u32(partial, DAEMON_MAGIC);
        write_u32(partial, DCMD_COMPILE);
        write_u32(partial, 100); // claims 100-byte cwd, sends only 4 bytes
        partial.insert(partial.end(), {'/', 't', 'm', 'p'});
        check(write_all_fd(stalled, partial.data(), partial.size()), "partial write failed");
        uint8_t b = 0;
        ssize_t r = ::read(stalled, &b, 1);
        ::close(stalled);
        check(r == 0, "expected EOF after partial-frame receive timeout");
        check(send_valid_and_expect_ok(sock_path, "after-stalled-partial"), "daemon failed after partial stall");
    }

    // 6. Real build/gpucc-client binary interoperability (if present)
    if (::access("build/gpucc-client", X_OK) == 0) {
        int pipefd[2];
        check(::pipe(pipefd) == 0, "pipe failed");
        pid_t pid = ::fork();
        check(pid >= 0, "fork failed");
        if (pid == 0) {
            ::close(pipefd[0]);
            ::dup2(pipefd[1], STDOUT_FILENO);
            ::close(pipefd[1]);
            ::setenv("GPUCC_DAEMON_SOCK", sock_path.c_str(), 1);
            char* argv[] = {(char*)"build/gpucc-client", (char*)"client-interop-ok", nullptr};
            ::execv("build/gpucc-client", argv);
            _exit(127);
        }
        ::close(pipefd[1]);
        std::string output;
        char buf[256];
        ssize_t n;
        while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0) output.append(buf, (size_t)n);
        ::close(pipefd[0]);
        int status = 0;
        check(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "build/gpucc-client exited with failure");
        check(output == "client-interop-ok", "build/gpucc-client output mismatch");
    }

    // Stop server cleanly
    {
        int fd = connect_daemon_sock(sock_path);
        check(fd >= 0, "stop connect failed");
        std::vector<uint8_t> stop_req;
        write_u32(stop_req, DAEMON_MAGIC);
        write_u32(stop_req, DCMD_STOP);
        check(write_all_fd(fd, stop_req.data(), stop_req.size()), "stop write failed");
        uint32_t rc = 1;
        check(read_u32_fd(fd, rc) && rc == 0, "stop reply failed");
        ::close(fd);
    }

    server.join();
    ::close(srv);
    ::unlink(sock_path.c_str());
    ::rmdir(tmpdir);
    check(rejected_count.load() == 8, "unexpected rejected request count");
}

int main() {
    signal(SIGPIPE, SIG_IGN);
    try {
        test_default_socket_timeouts();
        test_byte_budget_bounds();
        test_server_loop_and_timeouts();
    } catch (const std::exception& e) {
        fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    printf("PASS daemon IPC bounds, timeouts, and recovery\n");
    return 0;
}
