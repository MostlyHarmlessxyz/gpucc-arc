#ifndef GPUCC_DAEMON_SECURITY_H
#define GPUCC_DAEMON_SECURITY_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

static const char *const GPUCC_DAEMON_ENV_KEYS[] = {
    "GPUCC_TRACE",
    "GPUCC_NO_PCH",
    "GPUCC_MAX_PCHS",
    "GPUCC_NO_COMP_PCH",
    "GPUCC_KEEP_ASM",
    "GPUCC_NO_INPROC_ASM",
    "GPUCC_NO_TAIL_SCHED",
    "GPUCC_DISK_THREADS",
};

#define GPUCC_DAEMON_ENV_KEY_COUNT \
    (sizeof(GPUCC_DAEMON_ENV_KEYS) / sizeof(GPUCC_DAEMON_ENV_KEYS[0]))

static inline int gpucc_daemon_env_key_allowed(const char *key, size_t key_len) {
    for (size_t i = 0; i < GPUCC_DAEMON_ENV_KEY_COUNT; i++) {
        const char *allowed = GPUCC_DAEMON_ENV_KEYS[i];
        if (strlen(allowed) == key_len && memcmp(key, allowed, key_len) == 0) {
            return 1;
        }
    }
    return 0;
}

/* Create (if absent) and verify a private 0700 directory owned by geteuid().
 * Rejects symlinks and non-directories via O_DIRECTORY | O_NOFOLLOW. */
static inline int gpucc_ensure_private_dir(const char *dir) {
    if (!dir || !dir[0]) return 0;
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
        return 0;
    }
    int dfd = open(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) {
        return 0;
    }
    struct stat st;
    if (fstat(dfd, &st) != 0) {
        close(dfd);
        return 0;
    }
    if (!S_ISDIR(st.st_mode) || st.st_uid != geteuid()) {
        close(dfd);
        return 0;
    }
    if ((st.st_mode & 0777) != 0700) {
        if (fchmod(dfd, 0700) != 0) {
            close(dfd);
            return 0;
        }
    }
    close(dfd);
    return 1;
}

/* Resolve the default daemon socket path into `out`.
 * 1. Honor GPUCC_DAEMON_SOCK if set and non-empty.
 * 2. Prefer $XDG_RUNTIME_DIR/gpucc/daemon.sock when XDG_RUNTIME_DIR is a
 *    user-owned directory and the path fits in sockaddr_un::sun_path.
 * 3. Fall back to a verified user-owned 0700 /tmp/gpucc-<euid>/daemon.sock.
 * Returns 1 on success, 0 if no verified private socket path can be established. */
static inline int gpucc_resolve_default_daemon_sock(char *out, size_t out_sz) {
    if (!out || out_sz == 0) return 0;

    const char *env_s = getenv("GPUCC_DAEMON_SOCK");
    if (env_s && env_s[0]) {
        size_t n = strlen(env_s);
        if (n >= out_sz) return 0;
        memcpy(out, env_s, n + 1);
        return 1;
    }

    const size_t sun_cap = sizeof(((struct sockaddr_un *)0)->sun_path);
    const size_t max_len = out_sz < sun_cap ? out_sz : sun_cap;

    const char *xdg = getenv("XDG_RUNTIME_DIR");
    if (xdg && xdg[0] == '/') {
        size_t xlen = strlen(xdg);
        while (xlen > 1 && xdg[xlen - 1] == '/') xlen--;
        if (xlen > 1 && xlen < 256) {
            char xdg_clean[256];
            memcpy(xdg_clean, xdg, xlen);
            xdg_clean[xlen] = '\0';

            struct stat xst;
            if (stat(xdg_clean, &xst) == 0 && S_ISDIR(xst.st_mode) && xst.st_uid == geteuid()) {
                char dir[256];
                char sock[256];
                int dlen = snprintf(dir, sizeof(dir), "%s/gpucc", xdg_clean);
                int slen = snprintf(sock, sizeof(sock), "%s/gpucc/daemon.sock", xdg_clean);
                if (dlen > 0 && (size_t)dlen < sizeof(dir) &&
                    slen > 0 && (size_t)slen < sizeof(sock) &&
                    (size_t)slen < max_len &&
                    gpucc_ensure_private_dir(dir)) {
                    memcpy(out, sock, (size_t)slen + 1);
                    return 1;
                }
            }
        }
    }

    char dir[128];
    char sock[128];
    unsigned euid = (unsigned)geteuid();
    int dlen = snprintf(dir, sizeof(dir), "/tmp/gpucc-%u", euid);
    int slen = snprintf(sock, sizeof(sock), "/tmp/gpucc-%u/daemon.sock", euid);
    if (dlen > 0 && (size_t)dlen < sizeof(dir) &&
        slen > 0 && (size_t)slen < sizeof(sock) &&
        (size_t)slen < max_len &&
        gpucc_ensure_private_dir(dir)) {
        memcpy(out, sock, (size_t)slen + 1);
        return 1;
    }

    return 0;
}

/* Bind and listen on a Unix domain socket with restrictive 0600 permissions.
 * Wraps bind() with umask(0077) (restoring the previous umask immediately) and
 * calls chmod(sock_path, 0600) after binding. Returns listening fd or -1. */
static inline int gpucc_bind_private_unix_sock(const char *sock_path) {
    if (!sock_path || !sock_path[0]) {
        errno = EINVAL;
        return -1;
    }
    struct sockaddr_un addr;
    size_t slen = strlen(sock_path);
    if (slen >= sizeof(addr.sun_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }

    unlink(sock_path);
    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) return -1;

    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, sock_path, slen + 1);

    mode_t old_umask = umask(0077);
    int bind_rc = bind(srv, (struct sockaddr *)&addr, sizeof(addr));
    int bind_err = errno;
    umask(old_umask);
    if (bind_rc != 0) {
        close(srv);
        errno = bind_err;
        return -1;
    }

    if (chmod(sock_path, 0600) != 0) {
        int err = errno;
        close(srv);
        unlink(sock_path);
        errno = err;
        return -1;
    }

    if (listen(srv, 64) != 0) {
        int err = errno;
        close(srv);
        unlink(sock_path);
        errno = err;
        return -1;
    }

    return srv;
}

/* Verify that the peer on a Unix domain socket has the same UID as geteuid(). */
static inline int gpucc_verify_peer_euid(int cfd) {
    struct ucred cred;
    socklen_t len = sizeof(cred);
    if (getsockopt(cfd, SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0) {
        return 0;
    }
    if (len != sizeof(cred)) {
        return 0;
    }
    return cred.uid == geteuid();
}

#endif /* GPUCC_DAEMON_SECURITY_H */
