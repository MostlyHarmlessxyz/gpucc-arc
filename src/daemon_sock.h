#ifndef GPUCC_DAEMON_SOCK_H
#define GPUCC_DAEMON_SOCK_H

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

static inline int gpucc_is_private_dir(const char *dir) {
    struct stat st;
    if (!dir || !dir[0]) return 0;
    if (lstat(dir, &st) != 0) return 0;
    if (!S_ISDIR(st.st_mode)) return 0;
    if (st.st_uid != geteuid()) return 0;
    if ((st.st_mode & 0777) != 0700) return 0;
    return 1;
}

static inline int gpucc_ensure_strict_private_dir(const char *dir) {
    if (!dir || !dir[0]) return 0;
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
        return 0;
    }
    return gpucc_is_private_dir(dir);
}

static inline int gpucc_default_daemon_sock(char *out, size_t out_sz) {
    struct sockaddr_un addr_check;
    size_t max_len = sizeof(addr_check.sun_path);
    if (out_sz < max_len) max_len = out_sz;
    if (!out || max_len < 2) return 0;

    const char *xdg = getenv("XDG_RUNTIME_DIR");
    if (xdg && xdg[0] == '/') {
        size_t xlen = strlen(xdg);
        while (xlen > 1 && xdg[xlen - 1] == '/') xlen--;
        if (xlen > 1 && xlen < 4096) {
            char xdir[4096];
            memcpy(xdir, xdg, xlen);
            xdir[xlen] = '\0';
            if (gpucc_is_private_dir(xdir)) {
                char subdir[4096];
                int n_dir = snprintf(subdir, sizeof(subdir), "%s/gpucc", xdir);
                int n_sock = snprintf(out, max_len, "%s/gpucc/daemon.sock", xdir);
                if (n_dir > 0 && (size_t)n_dir < sizeof(subdir) &&
                    n_sock > 0 && (size_t)n_sock < max_len &&
                    gpucc_ensure_strict_private_dir(subdir)) {
                    return 1;
                }
            }
        }
    }

    char fallback_dir[128];
    int n_dir = snprintf(fallback_dir, sizeof(fallback_dir), "/tmp/gpucc-%u", (unsigned)geteuid());
    if (n_dir <= 0 || (size_t)n_dir >= sizeof(fallback_dir)) return 0;
    if (!gpucc_ensure_strict_private_dir(fallback_dir)) return 0;
    int n_sock = snprintf(out, max_len, "%s/daemon.sock", fallback_dir);
    if (n_sock <= 0 || (size_t)n_sock >= max_len) return 0;
    return 1;
}

static inline int gpucc_daemon_verify_peer(int fd) {
    struct ucred cred;
    socklen_t len = (socklen_t)sizeof(cred);
    memset(&cred, 0, sizeof(cred));
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0) {
        return 0;
    }
    if (len != (socklen_t)sizeof(cred)) {
        return 0;
    }
    return cred.uid == geteuid();
}

static inline int gpucc_daemon_connect(const char *sock_path, int *peer_rejected) {
    struct sockaddr_un addr;
    if (peer_rejected) *peer_rejected = 0;
    if (!sock_path || !sock_path[0]) {
        errno = EINVAL;
        return -1;
    }
    size_t slen = strlen(sock_path);
    if (slen >= sizeof(addr.sun_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, sock_path, slen + 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        int saved_errno = errno;
        close(fd);
        errno = saved_errno;
        return -1;
    }
    if (!gpucc_daemon_verify_peer(fd)) {
        close(fd);
        if (peer_rejected) *peer_rejected = 1;
        errno = EACCES;
        return -1;
    }
    return fd;
}

static inline int gpucc_daemon_bind(const char *sock_path, char *err_buf, size_t err_sz) {
    struct sockaddr_un addr;
    if (!sock_path || !sock_path[0]) {
        if (err_buf && err_sz) snprintf(err_buf, err_sz, "empty socket path");
        errno = EINVAL;
        return -1;
    }
    size_t slen = strlen(sock_path);
    if (slen >= sizeof(addr.sun_path)) {
        if (err_buf && err_sz) snprintf(err_buf, err_sz, "socket path too long");
        errno = ENAMETOOLONG;
        return -1;
    }

    char parent[sizeof(addr.sun_path)];
    const char *slash = strrchr(sock_path, '/');
    if (!slash) {
        memcpy(parent, ".", 2);
    } else if (slash == sock_path) {
        memcpy(parent, "/", 2);
    } else {
        size_t plen = (size_t)(slash - sock_path);
        memcpy(parent, sock_path, plen);
        parent[plen] = '\0';
    }
    if (!gpucc_ensure_strict_private_dir(parent)) {
        int saved_errno = errno ? errno : EACCES;
        if (err_buf && err_sz) {
            snprintf(err_buf, err_sz,
                     "socket parent directory '%s' must be a private 0700 directory owned by uid %u",
                     parent, (unsigned)geteuid());
        }
        errno = saved_errno;
        return -1;
    }

    struct stat st;
    if (lstat(sock_path, &st) == 0) {
        if (!S_ISSOCK(st.st_mode) || st.st_uid != geteuid()) {
            if (err_buf && err_sz) {
                snprintf(err_buf, err_sz,
                         "refusing to overwrite non-socket or foreign path '%s'",
                         sock_path);
            }
            errno = EACCES;
            return -1;
        }
        if (unlink(sock_path) != 0) {
            int saved_errno = errno;
            if (err_buf && err_sz) {
                snprintf(err_buf, err_sz, "unlink '%s': %s", sock_path, strerror(saved_errno));
            }
            errno = saved_errno;
            return -1;
        }
    } else if (errno != ENOENT) {
        int saved_errno = errno;
        if (err_buf && err_sz) {
            snprintf(err_buf, err_sz, "lstat '%s': %s", sock_path, strerror(saved_errno));
        }
        errno = saved_errno;
        return -1;
    }

    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) {
        int saved_errno = errno;
        if (err_buf && err_sz) snprintf(err_buf, err_sz, "socket: %s", strerror(saved_errno));
        errno = saved_errno;
        return -1;
    }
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
        if (err_buf && err_sz) snprintf(err_buf, err_sz, "bind '%s': %s", sock_path, strerror(bind_err));
        return -1;
    }
    if (chmod(sock_path, 0600) != 0) {
        int chmod_err = errno;
        close(srv);
        unlink(sock_path);
        errno = chmod_err;
        if (err_buf && err_sz) snprintf(err_buf, err_sz, "chmod '%s': %s", sock_path, strerror(chmod_err));
        return -1;
    }
    if (listen(srv, 64) != 0) {
        int listen_err = errno;
        close(srv);
        unlink(sock_path);
        errno = listen_err;
        if (err_buf && err_sz) snprintf(err_buf, err_sz, "listen: %s", strerror(listen_err));
        return -1;
    }
    return srv;
}

static inline int gpucc_daemon_accept(int srv) {
    int cfd = accept(srv, NULL, NULL);
    if (cfd < 0) return -1;
    if (!gpucc_daemon_verify_peer(cfd)) {
        close(cfd);
        errno = EACCES;
        return -1;
    }
    return cfd;
}

#endif /* GPUCC_DAEMON_SOCK_H */
