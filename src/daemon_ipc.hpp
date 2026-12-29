#pragma once

#include "daemon_security.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <errno.h>
#include <new>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#include <utility>
#include <vector>

static constexpr uint32_t DAEMON_MAGIC = 0x47505543u; // "GPUC"
static constexpr uint32_t DCMD_COMPILE = 1u;
static constexpr uint32_t DCMD_STOP    = 2u;

static constexpr uint32_t MAX_DAEMON_ENVS      = 64u;
static constexpr uint32_t MAX_DAEMON_ARGC      = 65536u;
static constexpr size_t   MAX_DAEMON_REQ_BYTES = size_t(64u) << 20; // 64 MiB
static constexpr int      DAEMON_IO_TIMEOUT_SEC = 5;

static_assert(MAX_DAEMON_ARGC <= static_cast<uint32_t>(INT_MAX),
              "MAX_DAEMON_ARGC must fit in int for parse_cli_opts");

struct DaemonCompileRequest {
    std::string cwd;
    std::vector<std::pair<std::string, std::string>> envs;
    std::vector<std::string> args;
};

static inline bool configure_daemon_client_socket(int fd,
                                                  int timeout_sec = DAEMON_IO_TIMEOUT_SEC,
                                                  int timeout_usec = 0) {
    struct timeval tv{};
    tv.tv_sec = timeout_sec;
    tv.tv_usec = timeout_usec;
    if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0) return false;
    if (::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) return false;
    return true;
}

static inline bool write_all_fd(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

static inline bool read_all_fd(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::read(fd, p + done, n - done);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

static inline void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t t[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    b.insert(b.end(), t, t + 4);
}

static inline void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u32(b, (uint32_t)s.size());
    b.insert(b.end(), s.begin(), s.end());
}

static inline bool read_u32_fd(int fd, uint32_t& out) {
    uint8_t t[4];
    if (!read_all_fd(fd, t, 4)) return false;
    out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return true;
}

static inline bool read_str_fd(int fd, std::string& out, size_t& rem_bytes) {
    uint32_t len = 0;
    if (!read_u32_fd(fd, len)) return false;
    if ((size_t)len > rem_bytes) return false;
    rem_bytes -= (size_t)len;
    out.clear();
    char buf[16384];
    uint32_t left = len;
    while (left > 0) {
        uint32_t chunk = std::min<uint32_t>(left, sizeof(buf));
        if (!read_all_fd(fd, buf, chunk)) return false;
        out.append(buf, chunk);
        left -= chunk;
    }
    return true;
}

static inline void send_error_response(int fd, const std::string& msg) {
    std::vector<uint8_t> resp;
    write_u32(resp, 1u);
    write_str(resp, "");
    write_str(resp, msg);
    write_all_fd(fd, resp.data(), resp.size());
}

static inline bool read_daemon_compile_request(int fd,
                                               DaemonCompileRequest& req,
                                               size_t max_bytes = MAX_DAEMON_REQ_BYTES) {
    req.cwd.clear();
    req.envs.clear();
    req.args.clear();
    size_t rem_bytes = max_bytes;

    uint32_t nenv = 0;
    if (!read_str_fd(fd, req.cwd, rem_bytes) || !read_u32_fd(fd, nenv)) return false;
    if (nenv > MAX_DAEMON_ENVS) return false;
    if (nenv > GPUCC_DAEMON_ENV_KEY_COUNT) {
        send_error_response(fd, "gpucc: daemon rejected request: too many environment variables\n");
        return false;
    }

    for (uint32_t i = 0; i < nenv; i++) {
        std::string key, val;
        if (!read_str_fd(fd, key, rem_bytes) || !read_str_fd(fd, val, rem_bytes)) return false;
        req.envs.emplace_back(std::move(key), std::move(val));
    }

    uint32_t rargc = 0;
    if (!read_u32_fd(fd, rargc)) return false;
    if (rargc == 0 || rargc > MAX_DAEMON_ARGC) return false;

    for (uint32_t i = 0; i < rargc; i++) {
        std::string arg;
        if (!read_str_fd(fd, arg, rem_bytes)) return false;
        req.args.push_back(std::move(arg));
    }
    return true;
}

// Requests carry small arguments. A response can contain an entire -E
// batch, so relay the full wire length without allocating a second copy.
static inline bool relay_bytes(int src, int dst, uint32_t len) {
    uint8_t buf[16384];
    while (len) {
        uint32_t n = std::min<uint32_t>(len, sizeof(buf));
        if (!read_all_fd(src, buf, n) || !write_all_fd(dst, buf, n)) return false;
        len -= n;
    }
    return true;
}

static inline bool relay_response(int fd, int dst) {
    uint32_t len = 0;
    return read_u32_fd(fd, len) && relay_bytes(fd, dst, len);
}

static inline void send_response(int fd, int rc, int out, int err) {
    off_t out_len = ::lseek(out, 0, SEEK_END);
    off_t err_len = ::lseek(err, 0, SEEK_END);
    std::vector<uint8_t> header;
    if (out_len < 0 || err_len < 0 || out_len > UINT32_MAX || err_len > UINT32_MAX ||
        ::lseek(out, 0, SEEK_SET) < 0 || ::lseek(err, 0, SEEK_SET) < 0) {
        write_u32(header, 1);
        write_str(header, "");
        write_str(header, "gpucc: cannot send captured output within the daemon's 32-bit length limit\n");
        write_all_fd(fd, header.data(), header.size());
        return;
    }
    write_u32(header, (uint32_t)rc);
    write_u32(header, (uint32_t)out_len);
    if (!write_all_fd(fd, header.data(), header.size()) || !relay_bytes(out, fd, (uint32_t)out_len)) return;
    header.clear();
    write_u32(header, (uint32_t)err_len);
    if (write_all_fd(fd, header.data(), header.size())) relay_bytes(err, fd, (uint32_t)err_len);
}

static inline int connect_daemon_sock(const std::string& sock_path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) { ::close(fd); return -1; }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}
