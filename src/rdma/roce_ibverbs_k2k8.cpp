/* ============================================================================
 * src/rdma/roce_ibverbs_k2k8.cpp
 *
 * Production 16-Node K_2 □ K_8 ConnectX-7 4-HCA RoCEv2 `libibverbs` Transport
 * (`IbverbsK2K8Fabric`) + Skew-Tolerant (180s) Wired 8-Neighbor TCP Bootstrap.
 *
 * Key GB10 / ConnectX-7 Hardware Invariants Enforced:
 *   - Resolves role-indexed 4 HCAs (`sw_r0, sw_r1, dr_r0, dr_r1`) per rank via
 *     `S16ClusterTopology`, handling non-uniform `P1=Switch, P0=Direct` cabling
 *     on `spark-06` (R1), `spark-09` (R2), `spark-10` (R8), `spark-08` (R9).
 *   - Verifies `IBV_PORT_ACTIVE` and sysfs `gid_attrs/types/3 == "RoCE v2"`.
 *   - Configures `path_mtu = IBV_MTU_1024` (default for 1500B Ethernet CRS804
 *     bridge; overridable to `IBV_MTU_4096` via `S16_IBV_PATH_MTU=4096`),
 *     `sgid_index = 3`, `hop_limit = 1`, `traffic_class = 0`, `timeout = 10`,
 *     `retry_cnt = 7`, `rnr_retry = 7`.
 *   - Registers a single contiguous 3-slot `HOST_NUMA` Direct-MR slab across
 *     all 4 `ibv_pd*` domains with lockless `ibv_alloc_td` + `ibv_create_qp_ex`
 *     (`EOPNOTSUPP` fallback to `ibv_create_qp`), BlueFlame inline probe
 *     `{512, 256, 64, 0}`, and strict reverse-order teardown:
 *       `qp -> mr -> cq -> parent_pd -> td -> base_pd -> ctx`.
 * ============================================================================ */

#include "s16_roce_td_verbs.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif

namespace s16 {

/* ============================================================================
 * 1. Grace ARM64 CPU Thread Pinning
 * ============================================================================ */

bool pin_current_thread_to_cpu(int32_t cpu_id) noexcept {
    if (cpu_id < 0 || cpu_id >= 4096) {
        return false;
    }
#if defined(__linux__)
    if (cpu_id >= CPU_SETSIZE) {
        return false;
    }
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(static_cast<int>(cpu_id), &cpuset);
    const int rc = ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset);
    return (rc == 0 || rc == EINVAL);
#else
    return true;
#endif
}

/* ============================================================================
 * 2. Skew-Tolerant (180s) Wired 8-Neighbor K_2 □ K_8 TCP Bootstrap Mesh
 * ============================================================================ */

namespace {

struct BootstrapHelloPacket {
    uint32_t magic;
    uint32_t src_rank;
    uint32_t dst_rank;
    uint32_t world_size;
};
static_assert(sizeof(BootstrapHelloPacket) == 16, "BootstrapHelloPacket must be 16 bytes");

struct TwoEntryAgreementPacket {
    uint32_t         rank_a;
    uint32_t         rank_b;
    StartupAgreement agree_a;
    StartupAgreement agree_b;
};
static_assert(sizeof(TwoEntryAgreementPacket) == 136, "TwoEntryAgreementPacket must be 136 bytes");

#if defined(__linux__) || defined(__APPLE__)

void set_socket_nodelay_nosigpipe(int fd) noexcept {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
    (void)::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

bool send_exact_fd(int fd, const void* buf, size_t len, uint32_t timeout_ms) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0u;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    int send_flags = 0;
#if defined(MSG_NOSIGNAL)
    send_flags |= MSG_NOSIGNAL;
#endif

    while (sent < len) {
        const ssize_t n = ::send(fd, p + sent, len - sent, send_flags);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return false;
            const int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            struct pollfd pfd{};
            pfd.fd     = fd;
            pfd.events = POLLOUT;
            if (::poll(&pfd, 1, std::min(rem_ms, 50)) < 0 && errno != EINTR) {
                return false;
            }
            continue;
        }
        return false;
    }
    return true;
}

bool recv_exact_fd(int fd, void* buf, size_t len, uint32_t timeout_ms) noexcept {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0u;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    while (got < len) {
        const ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n > 0) {
            got += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) return false;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return false;
            const int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            struct pollfd pfd{};
            pfd.fd     = fd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, std::min(rem_ms, 50)) < 0 && errno != EINTR) {
                return false;
            }
            continue;
        }
        return false;
    }
    return true;
}

int create_bound_listener(const std::string& bind_ipv4, uint16_t port, std::string* out_err) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        if (out_err) *out_err = "K2K8WiredBootstrapMesh: socket() failed";
        return -1;
    }
    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    set_socket_nodelay_nosigpipe(fd);

    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) {
        (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    if (::inet_pton(AF_INET, bind_ipv4.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        if (out_err) *out_err = "K2K8WiredBootstrapMesh: invalid bind IPv4 " + bind_ipv4;
        return -1;
    }
    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        const int e = errno;
        ::close(fd);
        if (out_err) {
            *out_err = "K2K8WiredBootstrapMesh: bind(" + bind_ipv4 + ":" +
                       std::to_string(port) + ") failed: " + std::strerror(e);
        }
        return -1;
    }
    if (::listen(fd, 32) != 0) {
        ::close(fd);
        if (out_err) *out_err = "K2K8WiredBootstrapMesh: listen() failed";
        return -1;
    }
    return fd;
}

int try_nonblocking_dial_with_hello(
    const std::string& dst_ipv4,
    uint16_t dst_port,
    uint32_t my_rank,
    uint32_t dst_rank,
    uint32_t world_size) noexcept
{
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    set_socket_nodelay_nosigpipe(fd);

    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(dst_port);
    if (::inet_pton(AF_INET, dst_ipv4.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        return -1;
    }

    int rc = ::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
    if (rc != 0) {
        if (errno != EINPROGRESS) {
            ::close(fd);
            return -1;
        }
        struct pollfd pfd{};
        pfd.fd     = fd;
        pfd.events = POLLOUT;
        if (::poll(&pfd, 1, 80) <= 0) {
            ::close(fd);
            return -1;
        }
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0 || so_err != 0) {
            ::close(fd);
            return -1;
        }
    }

    /* Restore blocking mode with bounded poll helpers for framed payloads */
    if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);

    BootstrapHelloPacket hello{kBootstrapWireMagic, my_rank, dst_rank, world_size};
    if (!send_exact_fd(fd, &hello, sizeof(hello), 10000u)) {
        ::close(fd);
        return -1;
    }
    BootstrapHelloPacket reply{};
    if (!recv_exact_fd(fd, &reply, sizeof(reply), 10000u)) {
        ::close(fd);
        return -1;
    }
    if (reply.magic != kBootstrapWireMagic ||
        reply.src_rank != dst_rank ||
        reply.dst_rank != my_rank ||
        reply.world_size != world_size) {
        ::close(fd);
        return -1;
    }
    return fd;
}

#endif /* __linux__ || __APPLE__ */

} // namespace

void K2K8WiredBootstrapMesh::close_all() noexcept {
#if defined(__linux__) || defined(__APPLE__)
    for (int& fd : peer_fds_) {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
#endif
    neighbors_.clear();
    active_direct_mask_ = 0xFFu;
    initialized_ = false;
}

bool K2K8WiredBootstrapMesh::connect_8neighbor_mesh(
    const S16ClusterTopology& topo,
    uint32_t my_rank,
    uint32_t timeout_ms,
    bool use_loopback,
    uint16_t loopback_port_base,
    std::string* out_err)
{
    uint8_t mask = 0xFFu;
    return connect_mesh_with_direct_state(
        topo, my_rank, true, mask, timeout_ms, use_loopback, loopback_port_base, out_err);
}

bool K2K8WiredBootstrapMesh::connect_mesh_with_direct_state(
    const S16ClusterTopology& topo,
    uint32_t my_rank,
    bool local_direct_up,
    uint8_t& out_active_direct_mask,
    uint32_t timeout_ms,
    bool use_loopback,
    uint16_t loopback_port_base,
    std::string* out_err)
{
    close_all();
    out_active_direct_mask = 0u;
#if !defined(__linux__) && !defined(__APPLE__)
    (void)topo; (void)my_rank; (void)local_direct_up;
    (void)timeout_ms; (void)use_loopback; (void)loopback_port_base;
    if (out_err) *out_err = "K2K8WiredBootstrapMesh: POSIX sockets unavailable";
    return false;
#else
    if (topo.world_size == 0u || topo.world_size > S16_DEFAULT_WORLD_SIZE || my_rank >= topo.world_size) {
        if (out_err) *out_err = "K2K8WiredBootstrapMesh: invalid world_size or rank";
        return false;
    }
    topo_    = topo;
    my_rank_ = my_rank;

    if (const char* lb = std::getenv("S16_BOOTSTRAP_LOOPBACK"); lb && std::atoi(lb) != 0) {
        use_loopback = true;
    }

    auto port_for_rank = [&](uint32_t r) -> uint16_t {
        if (use_loopback && loopback_port_base != 0u) {
            return static_cast<uint16_t>(loopback_port_base + r);
        }
        return topo.entry(r).ctrl_tcp_port;
    };

    auto target_ip_for_neighbor = [&](uint32_t peer) -> std::string {
        if (use_loopback) return "127.0.0.1";
        if (topo.world_size == 16u && peer == topo.entry(my_rank).direct_peer_rank) {
            return strip_ipv4_cidr_prefix(topo.entry(peer).hca(S16HcaRole::kDirectRail0).ipv4_cidr);
        }
        return strip_ipv4_cidr_prefix(topo.entry(peer).hca(S16HcaRole::kSwitchRail0).ipv4_cidr);
    };

    std::vector<int> listen_fds;
    auto close_listeners = [&]() {
        for (int lfd : listen_fds) {
            if (lfd >= 0) ::close(lfd);
        }
        listen_fds.clear();
    };

    /* Resilient 16-node hardware path: connect 7 intra-switch peers first, then
     * opportunistically connect direct DAC partner so a NO-CARRIER direct cable
     * degrades gracefully to 3-hop 200GbE Switch+Direct RDMA relay. */
    if (topo.world_size == 16u && !use_loopback) {
        const uint8_t  my_grp  = topo.entry(my_rank).island_group;
        const uint8_t  my_pos  = topo.entry(my_rank).island_pos;
        const uint32_t dp      = topo.entry(my_rank).direct_peer_rank;
        const uint16_t my_port = port_for_rank(my_rank);

        std::array<bool, 16> is_allowed{};
        std::vector<uint32_t> sw_peers;
        for (uint32_t p = 0u; p < 16u; ++p) {
            if (p == my_rank) continue;
            if (topo.entry(p).island_group == my_grp) {
                is_allowed[p] = true;
                sw_peers.push_back(p);
            }
        }
        if (local_direct_up) {
            is_allowed[dp] = true;
        }

        const std::string sw_ip =
            strip_ipv4_cidr_prefix(topo.entry(my_rank).hca(S16HcaRole::kSwitchRail0).ipv4_cidr);
        const std::string dr_ip =
            strip_ipv4_cidr_prefix(topo.entry(my_rank).hca(S16HcaRole::kDirectRail0).ipv4_cidr);
        const int fd_sw = create_bound_listener(sw_ip, my_port, out_err);
        if (fd_sw < 0) return false;
        listen_fds.push_back(fd_sw);
        if (local_direct_up && dr_ip != sw_ip) {
            const int fd_dr = create_bound_listener(dr_ip, my_port, nullptr);
            if (fd_dr >= 0) {
                listen_fds.push_back(fd_dr);
            } else {
                local_direct_up = false;
                is_allowed[dp]  = false;
            }
        }

        auto accept_pending = [&]() {
            for (int lfd : listen_fds) {
                while (true) {
                    struct sockaddr_in caddr{};
                    socklen_t clen = sizeof(caddr);
                    const int cfd = ::accept(lfd, reinterpret_cast<struct sockaddr*>(&caddr), &clen);
                    if (cfd < 0) break;

                    set_socket_nodelay_nosigpipe(cfd);
                    const int cfl = ::fcntl(cfd, F_GETFL, 0);
                    if (cfl >= 0) (void)::fcntl(cfd, F_SETFL, cfl & ~O_NONBLOCK);

                    BootstrapHelloPacket hello{};
                    if (!recv_exact_fd(cfd, &hello, sizeof(hello), 10000u) ||
                        hello.magic != kBootstrapWireMagic ||
                        hello.dst_rank != my_rank ||
                        hello.world_size != topo.world_size ||
                        hello.src_rank >= 16u ||
                        !is_allowed[hello.src_rank] ||
                        hello.src_rank >= my_rank ||
                        peer_fds_[hello.src_rank] >= 0) {
                        ::close(cfd);
                        continue;
                    }
                    BootstrapHelloPacket reply{
                        kBootstrapWireMagic, my_rank, hello.src_rank, topo.world_size};
                    if (!send_exact_fd(cfd, &reply, sizeof(reply), 10000u)) {
                        ::close(cfd);
                        continue;
                    }
                    peer_fds_[hello.src_rank] = cfd;
                }
            }
        };

        const auto sw_deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (true) {
            accept_pending();
            size_t sw_ok = 0u;
            for (uint32_t peer : sw_peers) {
                if (peer_fds_[peer] >= 0) {
                    ++sw_ok;
                } else if (my_rank < peer) {
                    const int dfd = try_nonblocking_dial_with_hello(
                        target_ip_for_neighbor(peer),
                        port_for_rank(peer),
                        my_rank,
                        peer,
                        topo.world_size);
                    if (dfd >= 0) {
                        peer_fds_[peer] = dfd;
                        ++sw_ok;
                    }
                }
            }
            if (sw_ok == sw_peers.size()) break;
            if (std::chrono::steady_clock::now() >= sw_deadline) {
                close_listeners();
                close_all();
                if (out_err) {
                    *out_err = "K2K8WiredBootstrapMesh: timed out connecting 7 intra-switch peers on rank " +
                               std::to_string(my_rank);
                }
                return false;
            }
            AdaptiveIdleNapController::sleep_us(5000u);
        }

        /* Synchronize intra-switch readiness before bounded direct-cable dial */
        const uint8_t sw_ready_byte = local_direct_up ? 1u : 0u;
        for (uint32_t peer : sw_peers) {
            if (!send_exact_fd(peer_fds_[peer], &sw_ready_byte, 1u, 15000u)) {
                close_listeners();
                close_all();
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: intra-switch pre-direct sync failed";
                return false;
            }
        }
        for (uint32_t peer : sw_peers) {
            uint8_t tmp = 0u;
            if (!recv_exact_fd(peer_fds_[peer], &tmp, 1u, 15000u)) {
                close_listeners();
                close_all();
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: intra-switch pre-direct recv failed";
                return false;
            }
        }

        if (local_direct_up && peer_fds_[dp] < 0) {
            const uint32_t dr_wait_ms = std::min<uint32_t>(timeout_ms, 4000u);
            const auto dr_deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(dr_wait_ms);
            while (peer_fds_[dp] < 0 && std::chrono::steady_clock::now() < dr_deadline) {
                accept_pending();
                if (peer_fds_[dp] >= 0) break;
                if (my_rank < dp) {
                    const int dfd = try_nonblocking_dial_with_hello(
                        target_ip_for_neighbor(dp),
                        port_for_rank(dp),
                        my_rank,
                        dp,
                        topo.world_size);
                    if (dfd >= 0) {
                        peer_fds_[dp] = dfd;
                        break;
                    }
                }
                AdaptiveIdleNapController::sleep_us(5000u);
            }
        }
        close_listeners();

        const uint8_t my_pair_ok = (peer_fds_[dp] >= 0) ? 1u : 0u;
        uint8_t mask = static_cast<uint8_t>(my_pair_ok << my_pos);
        for (uint32_t peer : sw_peers) {
            if (!send_exact_fd(peer_fds_[peer], &my_pair_ok, 1u, 15000u)) {
                close_all();
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: direct-mask switch send failed";
                return false;
            }
        }
        for (uint32_t peer : sw_peers) {
            uint8_t p_ok = 0u;
            if (!recv_exact_fd(peer_fds_[peer], &p_ok, 1u, 15000u)) {
                close_all();
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: direct-mask switch recv failed";
                return false;
            }
            const uint8_t p_pos = topo.entry(peer).island_pos;
            if (p_ok != 0u) mask = static_cast<uint8_t>(mask | (1u << p_pos));
        }

        if (mask == 0u) {
            close_all();
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: 0/8 cross-island direct links active";
            return false;
        }

        if (peer_fds_[dp] >= 0) {
            uint8_t peer_mask = 0u;
            if (!send_exact_fd(peer_fds_[dp], &mask, 1u, 15000u) ||
                !recv_exact_fd(peer_fds_[dp], &peer_mask, 1u, 15000u)) {
                close_all();
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: cross-island mask exchange failed";
                return false;
            }
            mask = static_cast<uint8_t>(mask & peer_mask);
        }
        /* Reconcile final intersected mask across local switch island */
        uint8_t agreed_mask = mask;
        for (uint32_t peer : sw_peers) {
            if (!send_exact_fd(peer_fds_[peer], &mask, 1u, 15000u)) {
                close_all();
                return false;
            }
        }
        for (uint32_t peer : sw_peers) {
            uint8_t pm = 0u;
            if (!recv_exact_fd(peer_fds_[peer], &pm, 1u, 15000u)) {
                close_all();
                return false;
            }
            agreed_mask = static_cast<uint8_t>(agreed_mask & pm);
        }
        if (agreed_mask == 0u) {
            close_all();
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: cross-island agreed mask is zero";
            return false;
        }
        if (((agreed_mask >> my_pos) & 1u) == 0u && peer_fds_[dp] >= 0) {
            ::close(peer_fds_[dp]);
            peer_fds_[dp] = -1;
        }

        for (uint32_t p = 0u; p < 16u; ++p) {
            if (peer_fds_[p] >= 0) neighbors_.push_back(p);
        }
        active_direct_mask_    = agreed_mask;
        out_active_direct_mask = agreed_mask;
        initialized_           = true;
        return true;
    }

    /* Loopback / small world_size (< 16) standard mesh path */
    std::array<bool, 16> is_expected_neighbor{};
    if (topo.world_size == 16u) {
        const uint8_t my_grp = topo.entry(my_rank).island_group;
        for (uint32_t p = 0u; p < 16u; ++p) {
            if (p == my_rank) continue;
            const bool is_dp = (p == topo.entry(my_rank).direct_peer_rank);
            if (topo.entry(p).island_group == my_grp || (is_dp && local_direct_up)) {
                is_expected_neighbor[p] = true;
                neighbors_.push_back(p);
            }
        }
    } else {
        for (uint32_t p = 0u; p < topo.world_size; ++p) {
            if (p != my_rank) {
                is_expected_neighbor[p] = true;
                neighbors_.push_back(p);
            }
        }
    }

    if (neighbors_.empty()) {
        active_direct_mask_    = 0xFFu;
        out_active_direct_mask = 0xFFu;
        initialized_           = true;
        return true;
    }

    const uint16_t my_port = port_for_rank(my_rank);
    const int fd = create_bound_listener("127.0.0.1", my_port, out_err);
    if (fd < 0) return false;
    listen_fds.push_back(fd);

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    size_t connected_count = 0u;

    while (connected_count < neighbors_.size()) {
        for (int lfd : listen_fds) {
            while (true) {
                struct sockaddr_in caddr{};
                socklen_t clen = sizeof(caddr);
                const int cfd = ::accept(lfd, reinterpret_cast<struct sockaddr*>(&caddr), &clen);
                if (cfd < 0) break;

                set_socket_nodelay_nosigpipe(cfd);
                const int cfl = ::fcntl(cfd, F_GETFL, 0);
                if (cfl >= 0) (void)::fcntl(cfd, F_SETFL, cfl & ~O_NONBLOCK);

                BootstrapHelloPacket hello{};
                if (!recv_exact_fd(cfd, &hello, sizeof(hello), 10000u) ||
                    hello.magic != kBootstrapWireMagic ||
                    hello.dst_rank != my_rank ||
                    hello.world_size != topo.world_size ||
                    hello.src_rank >= 16u ||
                    !is_expected_neighbor[hello.src_rank] ||
                    hello.src_rank >= my_rank ||
                    peer_fds_[hello.src_rank] >= 0) {
                    ::close(cfd);
                    continue;
                }
                BootstrapHelloPacket reply{kBootstrapWireMagic, my_rank, hello.src_rank, topo.world_size};
                if (!send_exact_fd(cfd, &reply, sizeof(reply), 10000u)) {
                    ::close(cfd);
                    continue;
                }
                peer_fds_[hello.src_rank] = cfd;
                ++connected_count;
            }
        }

        for (uint32_t peer : neighbors_) {
            if (my_rank < peer && peer_fds_[peer] < 0) {
                const int dfd = try_nonblocking_dial_with_hello(
                    target_ip_for_neighbor(peer),
                    port_for_rank(peer),
                    my_rank,
                    peer,
                    topo.world_size);
                if (dfd >= 0) {
                    peer_fds_[peer] = dfd;
                    ++connected_count;
                }
            }
        }

        if (connected_count == neighbors_.size()) break;
        if (std::chrono::steady_clock::now() >= deadline) {
            close_listeners();
            close_all();
            if (out_err) {
                *out_err = "K2K8WiredBootstrapMesh: timed out connecting loopback mesh on rank " +
                           std::to_string(my_rank);
            }
            return false;
        }
        AdaptiveIdleNapController::sleep_us(5000u);
    }

    close_listeners();
    uint8_t lb_mask = 0xFFu;
    if (topo.world_size == 16u && !local_direct_up) {
        lb_mask = static_cast<uint8_t>(~(1u << topo.entry(my_rank).island_pos));
    }
    active_direct_mask_    = lb_mask;
    out_active_direct_mask = lb_mask;
    initialized_           = true;
    return true;
#endif
}

bool K2K8WiredBootstrapMesh::allgather_16_fixed_blobs(
    const void* local_blob,
    void* out_all_16_blobs,
    size_t blob_bytes,
    std::string* out_err)
{
#if !defined(__linux__) && !defined(__APPLE__)
    (void)local_blob; (void)out_all_16_blobs; (void)blob_bytes;
    if (out_err) *out_err = "K2K8WiredBootstrapMesh: POSIX sockets unavailable";
    return false;
#else
    if (!initialized_ || blob_bytes == 0u) {
        if (out_err) *out_err = "K2K8WiredBootstrapMesh: mesh not connected";
        return false;
    }
    uint8_t* dst = static_cast<uint8_t*>(out_all_16_blobs);
    std::memset(dst, 0, S16_DEFAULT_WORLD_SIZE * blob_bytes);
    std::memcpy(dst + my_rank_ * blob_bytes, local_blob, blob_bytes);

    if (topo_.world_size < 16u) {
        for (uint32_t peer : neighbors_) {
            if (!send_exact_fd(peer_fds_[peer], local_blob, blob_bytes, 15000u)) {
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: blob send failed";
                return false;
            }
        }
        for (uint32_t peer : neighbors_) {
            if (!recv_exact_fd(peer_fds_[peer], dst + peer * blob_bytes, blob_bytes, 15000u)) {
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: blob recv failed";
                return false;
            }
        }
        return true;
    }

    const uint8_t  my_grp = topo_.entry(my_rank_).island_group;
    const uint8_t  my_pos = topo_.entry(my_rank_).island_pos;
    const uint32_t dp     = topo_.entry(my_rank_).direct_peer_rank;

    /* 1. Intra-switch AllGather across all 7 switch peers */
    for (uint8_t pos = 0u; pos < 8u; ++pos) {
        const uint32_t peer = topo_.rank_at(my_grp, pos);
        if (peer == my_rank_) continue;
        if (!send_exact_fd(peer_fds_[peer], local_blob, blob_bytes, 15000u)) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: switch allgather send failed";
            return false;
        }
    }
    for (uint8_t pos = 0u; pos < 8u; ++pos) {
        const uint32_t peer = topo_.rank_at(my_grp, pos);
        if (peer == my_rank_) continue;
        if (!recv_exact_fd(peer_fds_[peer], dst + peer * blob_bytes, blob_bytes, 15000u)) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: switch allgather recv failed";
            return false;
        }
    }

    /* 2. Cross-island exchange on active direct links */
    std::vector<uint8_t> local_island(8u * blob_bytes);
    std::vector<uint8_t> remote_island(8u * blob_bytes);
    for (uint8_t pos = 0u; pos < 8u; ++pos) {
        std::memcpy(
            local_island.data() + pos * blob_bytes,
            dst + topo_.rank_at(my_grp, pos) * blob_bytes,
            blob_bytes);
    }

    if (((active_direct_mask_ >> my_pos) & 1u) != 0u) {
        if (peer_fds_[dp] < 0 ||
            !send_exact_fd(peer_fds_[dp], local_island.data(), 8u * blob_bytes, 15000u) ||
            !recv_exact_fd(peer_fds_[dp], remote_island.data(), 8u * blob_bytes, 15000u)) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: cross-island allgather exchange failed";
            return false;
        }
    }

    /* 3. Forward remote-island bundle over Switch TCP to any bypassed rank on this island */
    uint8_t primary_pos = 0u;
    while (primary_pos < 8u && ((active_direct_mask_ >> primary_pos) & 1u) == 0u) {
        ++primary_pos;
    }
    if (primary_pos >= 8u) {
        if (out_err) *out_err = "K2K8WiredBootstrapMesh: no active cross-island relay rank";
        return false;
    }
    const uint32_t primary_rank = topo_.rank_at(my_grp, primary_pos);
    if (my_pos == primary_pos) {
        for (uint8_t pos = 0u; pos < 8u; ++pos) {
            if (((active_direct_mask_ >> pos) & 1u) == 0u) {
                const uint32_t dst_peer = topo_.rank_at(my_grp, pos);
                if (!send_exact_fd(peer_fds_[dst_peer], remote_island.data(), 8u * blob_bytes, 15000u)) {
                    if (out_err) *out_err = "K2K8WiredBootstrapMesh: relay allgather send failed";
                    return false;
                }
            }
        }
    } else if (((active_direct_mask_ >> my_pos) & 1u) == 0u) {
        if (!recv_exact_fd(peer_fds_[primary_rank], remote_island.data(), 8u * blob_bytes, 15000u)) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: relay allgather recv failed";
            return false;
        }
    }

    for (uint8_t pos = 0u; pos < 8u; ++pos) {
        std::memcpy(
            dst + topo_.rank_at(1u - my_grp, pos) * blob_bytes,
            remote_island.data() + pos * blob_bytes,
            blob_bytes);
    }
    return true;
#endif
}

bool K2K8WiredBootstrapMesh::exchange_neighbor_qp_bundles(
    const RoceNeighborWireBundle outgoing_by_peer[S16_DEFAULT_WORLD_SIZE],
    RoceNeighborWireBundle out_incoming_by_peer[S16_DEFAULT_WORLD_SIZE],
    std::string* out_err)
{
#if !defined(__linux__) && !defined(__APPLE__)
    (void)outgoing_by_peer; (void)out_incoming_by_peer;
    if (out_err) *out_err = "K2K8WiredBootstrapMesh: POSIX sockets unavailable";
    return false;
#else
    if (!initialized_) {
        if (out_err) *out_err = "K2K8WiredBootstrapMesh: mesh not connected";
        return false;
    }
    for (uint32_t peer : neighbors_) {
        if (!send_exact_fd(peer_fds_[peer], &outgoing_by_peer[peer], sizeof(RoceNeighborWireBundle), 15000u)) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: failed sending QP bundle to peer " + std::to_string(peer);
            return false;
        }
    }
    for (uint32_t peer : neighbors_) {
        RoceNeighborWireBundle in{};
        if (!recv_exact_fd(peer_fds_[peer], &in, sizeof(in), 15000u)) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: failed receiving QP bundle from peer " + std::to_string(peer);
            return false;
        }
        if (in.magic != kBootstrapWireMagic || in.src_rank != peer ||
            in.dst_rank != my_rank_ || in.world_size != topo_.world_size) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: malformed QP bundle header";
            return false;
        }
        out_incoming_by_peer[peer] = in;
    }
    return true;
#endif
}

bool K2K8WiredBootstrapMesh::allgather_startup_agreements_2hop(
    const StartupAgreement& local_agree,
    StartupAgreement out_all_peers[S16_DEFAULT_WORLD_SIZE],
    std::string* out_err)
{
    if (!allgather_16_fixed_blobs(&local_agree, out_all_peers, sizeof(StartupAgreement), out_err)) {
        return false;
    }
    for (uint32_t r = 1u; r < topo_.world_size; ++r) {
        if (!verify_startup_agreement(out_all_peers[0], out_all_peers[r], r, out_err)) {
            return false;
        }
    }
    return true;
}

bool K2K8WiredBootstrapMesh::barrier_2hop(std::string* out_err) {
    const uint32_t my_tok = kBootstrapWireMagic ^ my_rank_;
    uint32_t all_toks[S16_DEFAULT_WORLD_SIZE]{};
    if (!allgather_16_fixed_blobs(&my_tok, all_toks, sizeof(uint32_t), out_err)) {
        return false;
    }
    for (uint32_t r = 0u; r < topo_.world_size; ++r) {
        if (all_toks[r] != (kBootstrapWireMagic ^ r)) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: barrier token mismatch";
            return false;
        }
    }
    return true;
}

/* ============================================================================
 * 3. `IbverbsK2K8Fabric` Implementation (`#ifdef S16_HAS_IBVERBS` + Host Guard)
 * ============================================================================ */

#if defined(S16_HAS_IBVERBS)

namespace {

ibv_mtu to_ibv_mtu_enum(S16IbvMtu m) noexcept {
    switch (m) {
        case S16IbvMtu::kMtu256:  return IBV_MTU_256;
        case S16IbvMtu::kMtu512:  return IBV_MTU_512;
        case S16IbvMtu::kMtu1024: return IBV_MTU_1024;
        case S16IbvMtu::kMtu2048: return IBV_MTU_2048;
        case S16IbvMtu::kMtu4096: return IBV_MTU_4096;
    }
    return IBV_MTU_1024;
}

bool verify_sysfs_roce_v2_gid(
    const char* hca_name,
    uint8_t ib_port_num,
    uint8_t gid_index,
    std::string* out_err)
{
    const std::string sysfs_path =
        std::string("/sys/class/infiniband/") + hca_name + "/ports/" +
        std::to_string(static_cast<uint32_t>(ib_port_num)) + "/gid_attrs/types/" +
        std::to_string(static_cast<uint32_t>(gid_index));
    std::ifstream ifs(sysfs_path);
    if (!ifs.is_open()) {
        if (out_err) {
            *out_err = "IbverbsK2K8Fabric: cannot read RoCEv2 GID sysfs attribute " + sysfs_path;
        }
        return false;
    }
    std::string line;
    std::getline(ifs, line);
    if (!is_roce_v2_gid_type_string(line)) {
        if (out_err) {
            *out_err = "IbverbsK2K8Fabric: GID type mismatch on " + sysfs_path +
                       " (expected 'RoCE v2', found '" + line + "')";
        }
        return false;
    }
    return true;
}

bool transition_rc_qp_to_rts(
    ibv_qp* qp,
    uint8_t ib_port_num,
    uint32_t local_psn,
    const RoceQpWireEndpoint& remote_ep,
    ibv_mtu path_mtu,
    uint8_t sgid_index,
    uint8_t hop_limit,
    uint8_t traffic_class,
    uint8_t timeout,
    uint8_t retry_cnt,
    uint8_t rnr_retry,
    std::string* out_err) noexcept
{
    /* 1. RESET -> INIT */
    ibv_qp_attr init_attr{};
    init_attr.qp_state        = IBV_QPS_INIT;
    init_attr.pkey_index      = 0u;
    init_attr.port_num        = ib_port_num;
    init_attr.qp_access_flags =
        static_cast<int>(IBV_ACCESS_LOCAL_WRITE) | static_cast<int>(IBV_ACCESS_REMOTE_WRITE);
    if (ibv_modify_qp(
            qp,
            &init_attr,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        if (out_err) *out_err = "IbverbsK2K8Fabric: ibv_modify_qp(RESET->INIT) failed";
        return false;
    }

    /* 2. INIT -> RTR (RoCEv2 global GRH, GID index 3, hop_limit=1, traffic_class=0) */
    ibv_qp_attr rtr_attr{};
    rtr_attr.qp_state              = IBV_QPS_RTR;
    rtr_attr.path_mtu              = path_mtu;
    rtr_attr.dest_qp_num           = remote_ep.qpn;
    rtr_attr.rq_psn                = remote_ep.psn;
    rtr_attr.max_dest_rd_atomic    = 1u;
    rtr_attr.min_rnr_timer         = 12u;
    rtr_attr.ah_attr.is_global     = 1u;
    rtr_attr.ah_attr.dlid          = remote_ep.lid;
    rtr_attr.ah_attr.sl            = 0u;
    rtr_attr.ah_attr.src_path_bits = 0u;
    rtr_attr.ah_attr.port_num      = ib_port_num;
    std::memcpy(rtr_attr.ah_attr.grh.dgid.raw, remote_ep.gid, 16u);
    rtr_attr.ah_attr.grh.flow_label    = 0u;
    rtr_attr.ah_attr.grh.sgid_index    = sgid_index;
    rtr_attr.ah_attr.grh.hop_limit     = hop_limit;
    rtr_attr.ah_attr.grh.traffic_class = traffic_class;

    const int rtr_mask =
        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    if (ibv_modify_qp(qp, &rtr_attr, rtr_mask) != 0) {
        if (out_err) *out_err = "IbverbsK2K8Fabric: ibv_modify_qp(INIT->RTR) failed";
        return false;
    }

    /* 3. RTR -> RTS (fast RoCE recovery timeout=10, retry_cnt=7, rnr_retry=7) */
    ibv_qp_attr rts_attr{};
    rts_attr.qp_state      = IBV_QPS_RTS;
    rts_attr.timeout       = timeout;
    rts_attr.retry_cnt     = retry_cnt;
    rts_attr.rnr_retry     = rnr_retry;
    rts_attr.sq_psn        = local_psn;
    rts_attr.max_rd_atomic = 1u;

    const int rts_mask =
        IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
        IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    if (ibv_modify_qp(qp, &rts_attr, rts_mask) != 0) {
        if (out_err) *out_err = "IbverbsK2K8Fabric: ibv_modify_qp(RTR->RTS) failed";
        return false;
    }
    return true;
}

bool is_rank_in_bypass_env(uint32_t rank) noexcept {
    const char* env = std::getenv("S16_BYPASS_DIRECT_RANKS");
    if (!env || env[0] == '\0') return false;
    const char* p = env;
    while (*p != '\0') {
        while (*p == ',' || *p == ' ' || *p == '\t') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end != p && v >= 0L && static_cast<uint32_t>(v) == rank) {
            return true;
        }
        if (end == p) {
            while (*p != '\0' && *p != ',') ++p;
        } else {
            p = end;
        }
    }
    return false;
}

} // namespace

class IbverbsK2K8Fabric final : public K2K8BaseFabric {
public:
    IbverbsK2K8Fabric() = default;

    ~IbverbsK2K8Fabric() override {
        shutdown();
    }

    bool init(
        const S16ClusterTopology& topo,
        uint32_t my_rank,
        void* coherent_slab_base,
        const DirectSlabLayout& layout,
        const AdaptiveProxyNapConfig& nap_cfg,
        std::string* out_err) override
    {
        shutdown();
        if (topo.world_size != S16_DEFAULT_WORLD_SIZE || !topo.validate_k2k8_invariants()) {
            if (out_err) *out_err = "IbverbsK2K8Fabric: requires valid 16-node K2xK8 topology";
            return false;
        }

        const AdaptiveProxyNapConfig resolved_nap = resolve_proxy_nap_config_env(nap_cfg);
        if (!init_base_slab_state(topo, my_rank, coherent_slab_base, layout, resolved_nap, out_err)) {
            return false;
        }

        bool allow_td = true;
        if (const char* td_env = std::getenv("S16_ROCE_TD_VERBS"); td_env && td_env[0] != '\0') {
            allow_td = (std::atoi(td_env) != 0);
        }

        const S16IbvMtu active_mtu = resolve_roce_path_mtu(topo_);
        const auto& my_entry = topo_.entry(my_rank_);

        /* 1. Open both Switch ConnectX-7 HCAs (mandatory on all 16 ranks),
         *    and opportunistically probe Direct DAC ConnectX-7 HCAs (`dr_r0, dr_r1`). */
        for (uint32_t rl = 0u; rl < 2u; ++rl) {
            const auto role = static_cast<S16HcaRole>(rl);
            const S16HcaEndpoint& ep = my_entry.hca(role);

            if (!hcas_[rl].init_hca_and_direct_mr(
                    ep.hca_name,
                    slab_base_,
                    layout_.total_slab_bytes,
                    kRoceDefaultCqEntries,
                    allow_td,
                    out_err)) {
                shutdown();
                return false;
            }
            hca_active_[rl] = true;

            ibv_port_attr port_attr{};
            if (ibv_query_port(hcas_[rl].ctx(), ep.ib_port_num, &port_attr) != 0 ||
                port_attr.state != IBV_PORT_ACTIVE) {
                if (out_err) {
                    *out_err = std::string("IbverbsK2K8Fabric: Switch HCA ") + ep.hca_name +
                               " port is not IBV_PORT_ACTIVE on " + my_entry.logical_name;
                }
                shutdown();
                return false;
            }
            local_lids_[rl] = port_attr.lid;

            if (!verify_sysfs_roce_v2_gid(ep.hca_name, ep.ib_port_num, topo_.gid_index, out_err)) {
                shutdown();
                return false;
            }
            if (ibv_query_gid(hcas_[rl].ctx(), ep.ib_port_num, topo_.gid_index, &local_gids_[rl]) != 0) {
                if (out_err) {
                    *out_err = std::string("IbverbsK2K8Fabric: ibv_query_gid failed on ") + ep.hca_name;
                }
                shutdown();
                return false;
            }
        }

        bool local_direct_up = !is_rank_in_bypass_env(my_rank_);
        if (local_direct_up) {
            std::string dr_err;
            for (uint32_t rl = 2u; rl < kMaxHcaRails; ++rl) {
                const auto role = static_cast<S16HcaRole>(rl);
                const S16HcaEndpoint& ep = my_entry.hca(role);
                if (!hcas_[rl].init_hca_and_direct_mr(
                        ep.hca_name,
                        slab_base_,
                        layout_.total_slab_bytes,
                        kRoceDefaultCqEntries,
                        allow_td,
                        &dr_err)) {
                    local_direct_up = false;
                    break;
                }
                hca_active_[rl] = true;
                ibv_port_attr port_attr{};
                if (ibv_query_port(hcas_[rl].ctx(), ep.ib_port_num, &port_attr) != 0 ||
                    port_attr.state != IBV_PORT_ACTIVE ||
                    !verify_sysfs_roce_v2_gid(ep.hca_name, ep.ib_port_num, topo_.gid_index, &dr_err) ||
                    ibv_query_gid(hcas_[rl].ctx(), ep.ib_port_num, topo_.gid_index, &local_gids_[rl]) != 0) {
                    local_direct_up = false;
                    break;
                }
                local_lids_[rl] = port_attr.lid;
            }
            if (!local_direct_up) {
                for (uint32_t rl = kMaxHcaRails; rl > 2u; --rl) {
                    if (hca_active_[rl - 1u]) {
                        hcas_[rl - 1u].teardown_reverse_order();
                        hca_active_[rl - 1u] = false;
                    }
                }
                std::fprintf(
                    stderr,
                    "[fabric] rank=%u (%s) direct DAC carrier down (%s); routing cross-island traffic via 3-hop 200GbE Switch+Direct relay\n",
                    my_rank_,
                    my_entry.logical_name,
                    dr_err.empty() ? "PORT_DOWN" : dr_err.c_str());
            }
        }

        /* 2. Connect skew-tolerant wired TCP bootstrap mesh & agree on active 8-bit direct mask */
        if (!bootstrap_mesh_.connect_mesh_with_direct_state(
                topo_,
                my_rank_,
                local_direct_up,
                active_direct_mask_,
                kBootstrapSkewTimeoutSecs * 1000u,
                false,
                0u,
                out_err)) {
            shutdown();
            return false;
        }

        const uint8_t my_grp = my_entry.island_group;
        const uint8_t my_pos = my_entry.island_pos;
        const bool my_direct_active = (((active_direct_mask_ >> my_pos) & 1u) != 0u);
        if (!my_direct_active) {
            for (uint32_t rl = kMaxHcaRails; rl > 2u; --rl) {
                if (hca_active_[rl - 1u]) {
                    hcas_[rl - 1u].teardown_reverse_order();
                    hca_active_[rl - 1u] = false;
                }
            }
        }

        local_mr_info_.rkey_sw[0] = hcas_[0].rkey();
        local_mr_info_.rkey_sw[1] = hcas_[1].rkey();
        local_mr_info_.rkey_dr[0] = my_direct_active ? hcas_[2].rkey() : 0u;
        local_mr_info_.rkey_dr[1] = my_direct_active ? hcas_[3].rkey() : 0u;

        std::array<DirectSlabMrInfo, kMaxFabricPeers> peer_mrs{};
        if (!bootstrap_mesh_.allgather_16_fixed_blobs(
                &local_mr_info_, peer_mrs.data(), sizeof(DirectSlabMrInfo), out_err)) {
            shutdown();
            return false;
        }
        for (uint32_t peer = 0u; peer < 16u; ++peer) {
            if (peer_mrs[peer].layout_checksum != local_mr_info_.layout_checksum ||
                peer_mrs[peer].slab_bytes != local_mr_info_.slab_bytes) {
                if (out_err) {
                    *out_err = "IbverbsK2K8Fabric: DirectSlabMrInfo layout mismatch with peer " +
                               std::to_string(peer);
                }
                shutdown();
                return false;
            }
        }

        /* 3. Compute deterministic 1-to-1 relay sibling assignment when < 8 direct cables are UP */
        relay_ctrl_ = reinterpret_cast<DirectRelayControl*>(slab_base_ + layout_.relay_ctrl_offset);
        std::memset(relay_ctrl_, 0, sizeof(DirectRelayControl));

        if (active_direct_mask_ != 0xFFu) {
            std::array<int, 8> relay_for_bypassed;
            relay_for_bypassed.fill(-1);
            std::array<int, 8> bypassed_for_relay;
            bypassed_for_relay.fill(-1);

            for (uint32_t p = 0u; p < 8u; ++p) {
                if (((active_direct_mask_ >> p) & 1u) == 0u) {
                    const uint32_t sib = p ^ 1u;
                    if (((active_direct_mask_ >> sib) & 1u) != 0u && bypassed_for_relay[sib] < 0) {
                        relay_for_bypassed[p]   = static_cast<int>(sib);
                        bypassed_for_relay[sib] = static_cast<int>(p);
                    }
                }
            }
            for (uint32_t p = 0u; p < 8u; ++p) {
                if (((active_direct_mask_ >> p) & 1u) == 0u && relay_for_bypassed[p] < 0) {
                    for (uint32_t q = 0u; q < 8u; ++q) {
                        if (((active_direct_mask_ >> q) & 1u) != 0u && bypassed_for_relay[q] < 0) {
                            relay_for_bypassed[p]   = static_cast<int>(q);
                            bypassed_for_relay[q]   = static_cast<int>(p);
                            break;
                        }
                    }
                    if (relay_for_bypassed[p] < 0) {
                        if (out_err) {
                            *out_err = "IbverbsK2K8Fabric: fewer than 4/8 cross-island direct links active";
                        }
                        shutdown();
                        return false;
                    }
                }
            }

            if (!my_direct_active) {
                my_direct_bypassed_ = true;
                my_relay_sib_rank_ =
                    topo_.rank_at(my_grp, static_cast<uint8_t>(relay_for_bypassed[my_pos]));
            } else if (bypassed_for_relay[my_pos] >= 0) {
                serving_bypassed_sib_ = true;
                bypassed_sib_rank_ =
                    topo_.rank_at(my_grp, static_cast<uint8_t>(bypassed_for_relay[my_pos]));
            }
        }

        /* 4. Create RC Extended QPs for all active connected neighbors */
        RoceQpInitConfig qp_cfg{};
        // A single busy QP (especially a direct rail) can supply the whole
        // CQ batch. Allow two WRs per post through the 16th signal.
        qp_cfg.max_send_wr = std::max(qp_cfg.max_send_wr, 2u * kSignalInterval * kPollThreshold);
        qp_cfg.sq_sig_all       = false;
        switch_pair_sge_        = true;

        RoceNeighborWireBundle outgoing[S16_DEFAULT_WORLD_SIZE]{};
        for (uint32_t peer = 0u; peer < 16u; ++peer) {
            if (!bootstrap_mesh_.is_connected_neighbor(peer)) continue;
            const bool same_island = (topo_.entry(peer).island_group == my_grp);

            outgoing[peer].magic      = kBootstrapWireMagic;
            outgoing[peer].src_rank   = my_rank_;
            outgoing[peer].dst_rank   = peer;
            outgoing[peer].world_size = topo_.world_size;
            outgoing[peer].mr_info    = local_mr_info_;

            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t rl = same_island ? sub : (2u + sub);
                uint32_t slot_idx = 0u;
                qp_cfg.max_send_sge = same_island && switch_pair_sge_ ? 2u : 1u;
                if (qp_cfg.max_send_sge == 2u && !hcas_[rl].create_peer_qp(peer, qp_cfg, slot_idx)) {
                    // Pair staging changes only the local source. Single-SGE
                    // providers use the same remote layout and flag schedule.
                    switch_pair_sge_ = false;
                    qp_cfg.max_send_sge = 1u;
                }
                if (qp_cfg.max_send_sge == 1u && !hcas_[rl].create_peer_qp(peer, qp_cfg, slot_idx, out_err)) {
                    shutdown();
                    return false;
                }
                // The MR keys and remote slab base stay fixed for the QP lifetime.
                const auto& mr = peer_mrs[peer];
                auto& post = qp_posts_[rl][peer];
                post.slot = slot_idx;
                post.remote_base = mr.vaddr;
                post.rkey = same_island ? mr.rkey_sw[sub] : mr.rkey_dr[sub];
                post.lkey = hcas_[rl].lkey();
                // Use four of the reserved local scratch cells after the
                // control-ring ACK targets. The rail mutex protects reuse.
                static_assert(kMaxHcaRails <= kMaxFabricPeers);
                const size_t flag_offset = layout_.control_offset + sizeof(GpuDirectRingControl) +
                    (kMaxFabricPeers + rl) * sizeof(GpuDirectSeqCell);
                post.flag_source = hcas_[rl].qp_slot(slot_idx).max_inline_data < sizeof(uint64_t)
                    ? reinterpret_cast<uint64_t*>(slab_base_ + flag_offset) : nullptr;

                const uint32_t psn =
                    ((my_rank_ * 257u + peer * 17u + rl * 4099u + 0x13579Bu) & 0x00FFFFFFu);
                local_psn_[peer][rl] = psn;

                RoceQpWireEndpoint& wep = outgoing[peer].rail_qp[sub];
                wep.qpn      = hcas_[rl].qp_slot(slot_idx).qp->qp_num;
                wep.psn      = psn;
                wep.lid      = local_lids_[rl];
                wep.port_num = my_entry.hcas[rl].ib_port_num;
                wep.mtu_enum = static_cast<uint8_t>(active_mtu);
                std::memcpy(wep.gid, local_gids_[rl].raw, 16u);
            }
        }

        min_inline_bytes_ = kBlueFlameInlineProbeOrder.front();
        for (uint32_t rl = 0u; rl < kMaxHcaRails; ++rl) {
            if (hca_active_[rl] && hcas_[rl].num_qps()) {
                min_inline_bytes_ = std::min(min_inline_bytes_, hcas_[rl].stats().probed_inline_bytes);
            }
        }

        RoceNeighborWireBundle incoming[S16_DEFAULT_WORLD_SIZE]{};
        if (!bootstrap_mesh_.exchange_neighbor_qp_bundles(outgoing, incoming, out_err)) {
            shutdown();
            return false;
        }

        /* 5. Transition all active neighbor QPs RESET->INIT->RTR->RTS */
        const ibv_mtu mtu_enum = to_ibv_mtu_enum(active_mtu);
        for (uint32_t peer = 0u; peer < 16u; ++peer) {
            if (!bootstrap_mesh_.is_connected_neighbor(peer)) continue;
            const bool same_island = (topo_.entry(peer).island_group == my_grp);
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t rl = same_island ? sub : (2u + sub);
                const uint32_t slot_idx = qp_posts_[rl][peer].slot;
                ibv_qp* qp = hcas_[rl].qp_slot(slot_idx).qp;
                if (!transition_rc_qp_to_rts(
                        qp,
                        my_entry.hcas[rl].ib_port_num,
                        local_psn_[peer][rl],
                        incoming[peer].rail_qp[sub],
                        mtu_enum,
                        topo_.gid_index,
                        topo_.hop_limit,
                        topo_.traffic_class,
                        topo_.qp_timeout,
                        topo_.retry_cnt,
                        topo_.rnr_retry,
                        out_err)) {
                    shutdown();
                    return false;
                }
            }
        }

        if (!bootstrap_mesh_.barrier_2hop(out_err)) {
            shutdown();
            return false;
        }

        if (const char* caller_cpu = std::getenv("S16_RDMA_CALLER_CPU");
            caller_cpu && caller_cpu[0] != '\0') {
            const int32_t parsed_cpu = parse_proxy_cpu_spec(caller_cpu);
            if (parsed_cpu >= 0) {
                (void)pin_current_thread_to_cpu(parsed_cpu);
            }
        }

        start_proxy_thread();
        return true;
    }

    void shutdown() noexcept override {
        /* 1. Stop pinned proxy thread first before touching QPs/CQs/MRs */
        stop_proxy_thread();
        bootstrap_mesh_.close_all();

        /* 2. Strict reverse-order mlx5 teardown across all active HCAs:
         *    qp -> mr -> cq -> parent_pd -> td -> base_pd -> ctx */
        for (size_t i = kMaxHcaRails; i > 0u; --i) {
            std::lock_guard<std::mutex> lk(rail_mu_[i - 1u]);
            hcas_[i - 1u].teardown_reverse_order();
            hca_active_[i - 1u] = false;
            qp_posts_[i - 1u].fill(QpPostState{});
        }
        active_direct_mask_   = 0xFFu;
        my_direct_bypassed_   = false;
        my_relay_sib_rank_    = 0u;
        serving_bypassed_sib_ = false;
        bypassed_sib_rank_    = 0u;
        relay_ctrl_           = nullptr;
        hop1_next_tx_seq_     = 0ULL;
        hop2_next_tx_seq_     = 0ULL;
        hop3_next_tx_seq_     = 0ULL;
        next_sw_rx_seq_.store(1ULL, std::memory_order_relaxed);
        next_dr_rx_seq_.store(1ULL, std::memory_order_relaxed);
        hop3_slot_inflight_.fill(false);
        hop3_slot_rail_.fill(0u);
        base_ready_.store(false, std::memory_order_release);
    }

    bool exchange_startup_agreements(
        const StartupAgreement& local_agree,
        StartupAgreement out_all_peers[S16_DEFAULT_WORLD_SIZE],
        std::string* out_err) override
    {
        return bootstrap_mesh_.allgather_startup_agreements_2hop(local_agree, out_all_peers, out_err);
    }

protected:
    bool post_raw_qp_write(
        uint32_t dst_rank,
        uint32_t rl,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_seq_val,
        bool force_signal,
        std::string* out_err,
        size_t pair_offset = 0u) noexcept
    {
        const auto rail = static_cast<S16HcaRole>(rl);
        if (dst_rank >= 16u || rl >= kMaxHcaRails || !hca_active_[rl]) {
            if (out_err) *out_err = "IbverbsK2K8Fabric: inactive HCA rail";
            return false;
        }
        auto& post = qp_posts_[rl][dst_rank];
        if (post.slot == kInvalidQpSlot) {
            if (out_err) *out_err = "IbverbsK2K8Fabric: no active QP for target peer/rail";
            return false;
        }

        RoceChainedWriteFlagReq req{};
        req.local_data_addr  = reinterpret_cast<uint64_t>(slab_base_ + local_data_off);
        if (pair_offset) req.local_pair_addr = reinterpret_cast<uint64_t>(slab_base_ + pair_offset);
        req.local_data_lkey  = post.lkey;
        req.remote_data_addr = post.remote_base + remote_data_off;
        req.data_bytes       = data_bytes;
        req.remote_flag_addr = post.remote_base + remote_flag_off;
        req.flag_seq_val     = flag_seq_val;
        req.flag_source      = post.flag_source;
        req.remote_rkey      = post.rkey;
        req.wr_id            = (static_cast<uint64_t>(dst_rank) << 56u) | flag_seq_val;

        RoceWcError wc{};
        bool ok = false;
        {
            // The caller, proxy and relay share this thread domain and CQ.
            // The provider omits its own locking on TD QPs.
            std::lock_guard<std::mutex> lk(rail_mu_[rl]);
            const uint32_t cnt = ++post.count;
            req.signal_flag = req.flag_source || force_signal || ((cnt & (kSignalInterval - 1u)) == 0u);
            if (hcas_[rl].pending_signaled_sends() >= kPollThreshold) {
                if (hcas_[rl].poll_send_cq(kPollBatch, &wc) < 0) {
                    latch_fault(RingFaultStatus::kIbvWcError, dst_rank, rail, flag_seq_val, wc);
                    return false;
                }
            }
            ok = hcas_[rl].post_chained_write_with_flag(post.slot, req, &shutdown_flag_, &wc);
        }
        if (!ok) {
            latch_fault(RingFaultStatus::kIbvWcError, dst_rank, rail, flag_seq_val, wc);
            if (out_err) *out_err = "IbverbsK2K8Fabric: post_chained_write_with_flag failed";
            return false;
        }
        return true;
    }

    bool drain_rail_send_cq(uint32_t rl) noexcept {
        if (rl >= kMaxHcaRails || !hca_active_[rl] || !hcas_[rl].pending_signaled_sends()) return true;
        uint64_t timeout_ns = __atomic_load_n(&ring_ctrl_->fault.timeout_ns, __ATOMIC_RELAXED);
        if (timeout_ns == 0ULL) timeout_ns = kDefaultRingTimeoutNs;
        uint64_t start_ns = 0u;
        uint32_t spins = 0u;
        while (true) {
            RoceWcError wc{};
            uint32_t pending = 0u;
            int n = 0;
            {
                std::lock_guard<std::mutex> lk(rail_mu_[rl]);
                pending = hcas_[rl].pending_signaled_sends();
                if (pending == 0u) return true;
                n = hcas_[rl].poll_send_cq(kPollBatch, &wc);
                pending = hcas_[rl].pending_signaled_sends();
            }
            if (n < 0) {
                latch_fault(RingFaultStatus::kIbvWcError, my_rank_, static_cast<S16HcaRole>(rl), 0ULL, wc);
                return false;
            }
            if (pending == 0u) return true;
            if (shutdown_flag_.load(std::memory_order_acquire) || check_fault_latched()) return false;
            // Ready on the first poll is common for a reused relay slot.
            if (spins == 0u) start_ns = s16_steady_now_ns();
            if ((++spins & 63u) == 0u && s16_steady_now_ns() - start_ns >= timeout_ns) {
                latch_fault(RingFaultStatus::kTimeout, my_rank_, static_cast<S16HcaRole>(rl), 0ULL);
                return false;
            }
            if (!n) s16_cpu_spin_pause();
        }
    }

    bool transport_finish_tracked_writes() noexcept override {
        // Every tracked payload has a signaled flag on its own RC QP. A
        // completion on another QP sharing the same rail is insufficient.
        for (uint32_t rl = 0u; rl < kMaxHcaRails; ++rl) {
            if (!drain_rail_send_cq(rl)) return false;
        }
        return true;
    }

    bool transport_post_write_with_flag(
        uint32_t dst_rank,
        S16HcaRole rail,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_seq_val,
        bool count_payload_traffic,
        std::string* out_err,
        RoceWriteOptions options) override
    {
        const uint32_t rl = static_cast<uint32_t>(rail);
        if (dst_rank >= 16u || rl >= kMaxHcaRails) return false;
        if (options.pair_offset && rl >= 2u) return false;

        if (rl >= 2u && my_direct_bypassed_) {
            if (sizeof(DirectRelayHeader) + data_bytes > layout_.relay_slot_stride) {
                if (out_err) *out_err = "IbverbsK2K8Fabric: relay payload exceeds relay_slot_stride";
                return false;
            }
            std::lock_guard<std::mutex> rlk(relay_tx_mu_);
            const uint64_t h1_seq = ++hop1_next_tx_seq_;
            const uint32_t slot   = static_cast<uint32_t>((h1_seq - 1ULL) % DirectRelayConfig::kRingSlots);

            uint64_t timeout_ns = __atomic_load_n(&ring_ctrl_->fault.timeout_ns, __ATOMIC_RELAXED);
            if (timeout_ns == 0ULL) timeout_ns = kDefaultRingTimeoutNs;
            const uint64_t start_ns = s16_steady_now_ns();
            uint32_t spins = 0u;
            while ((h1_seq - __atomic_load_n(&relay_ctrl_->sw_hop1_acked_seq.seq, __ATOMIC_ACQUIRE)) >
                   DirectRelayConfig::kRingSlots) {
                if (shutdown_flag_.load(std::memory_order_acquire) || check_fault_latched()) return false;
                if ((++spins & 1023u) == 0u) {
                    uint32_t reaped = 0u;
                    if (!transport_poll_completions(reaped, out_err)) return false;
                    if (s16_steady_now_ns() - start_ns >= timeout_ns) {
                        latch_fault(RingFaultStatus::kTimeout, my_relay_sib_rank_, rail, h1_seq);
                        return false;
                    }
                }
                s16_cpu_spin_pause();
            }

            const size_t local_b0_off  = layout_.relay_bank_slot_offset(0u, slot);
            const size_t remote_b1_off = layout_.relay_bank_slot_offset(1u, slot);
            const size_t remote_f_off  = static_cast<size_t>(
                reinterpret_cast<const uint8_t*>(&relay_ctrl_->rx_from_sw_ready[slot].seq) - slab_base_);

            DirectRelayHeader hdr{};
            hdr.remote_data_off = remote_data_off;
            hdr.data_bytes      = data_bytes;
            hdr.remote_flag_off = remote_flag_off;
            hdr.flag_seq_val    = flag_seq_val;
            hdr.dst_final_rank  = dst_rank;
            hdr.rail_sub        = rl - 2u;
            hdr.relay_seq       = h1_seq;

            std::memcpy(slab_base_ + local_b0_off, &hdr, sizeof(hdr));
            if (data_bytes > 0u) {
                std::memcpy(slab_base_ + local_b0_off + sizeof(hdr), slab_base_ + local_data_off, data_bytes);
            }
            s16_host_osh_barrier();

            if (!post_raw_qp_write(
                    my_relay_sib_rank_,
                    rl - 2u,
                    local_b0_off,
                    remote_b1_off,
                    sizeof(hdr) + data_bytes,
                    remote_f_off,
                    h1_seq,
                    true,
                    out_err)) {
                return false;
            }
            if (count_payload_traffic && data_bytes > 0u) {
                note_tx_accounting(rail, data_bytes);
            }
            return true;
        }

        if (!post_raw_qp_write(
                dst_rank,
                rl,
                local_data_off,
                remote_data_off,
                data_bytes,
                remote_flag_off,
                flag_seq_val,
                options.track_completion,
                out_err,
                options.pair_offset)) {
            return false;
        }
        if (count_payload_traffic && data_bytes > 0u) {
            note_tx_accounting(rail, data_bytes, !options.pair_offset);
        }
        return true;
    }

    bool transport_pump_relay() noexcept override {
        if (!serving_bypassed_sib_ || !relay_ctrl_ || check_fault_latched()) {
            return false;
        }
        const uint64_t peek_sw = next_sw_rx_seq_.load(std::memory_order_acquire);
        const uint32_t peek_sw_slot =
            static_cast<uint32_t>((peek_sw - 1ULL) % DirectRelayConfig::kRingSlots);
        const uint64_t peek_dr = next_dr_rx_seq_.load(std::memory_order_acquire);
        const uint32_t peek_dr_slot =
            static_cast<uint32_t>((peek_dr - 1ULL) % DirectRelayConfig::kRingSlots);

        if (__atomic_load_n(&relay_ctrl_->rx_from_sw_ready[peek_sw_slot].seq, __ATOMIC_ACQUIRE) != peek_sw &&
            __atomic_load_n(&relay_ctrl_->rx_from_dr_ready[peek_dr_slot].seq, __ATOMIC_ACQUIRE) != peek_dr) {
            return false;
        }

        std::unique_lock<std::mutex> lk(relay_pump_mu_, std::try_to_lock);
        if (!lk.owns_lock()) return false;

        bool did_work = false;
        const uint32_t dp = topo_.entry(my_rank_).direct_peer_rank;

        /* Hop 2: Switch RX (Bank 1) -> Direct TX (Bank 2) -> Direct Partner Bank 3 */
        uint64_t latest_sw_ack = 0ULL;
        while (true) {
            const uint64_t sw_seq = next_sw_rx_seq_.load(std::memory_order_relaxed);
            const uint32_t sslot  = static_cast<uint32_t>((sw_seq - 1ULL) % DirectRelayConfig::kRingSlots);
            if (__atomic_load_n(&relay_ctrl_->rx_from_sw_ready[sslot].seq, __ATOMIC_ACQUIRE) != sw_seq) {
                break;
            }
            const uint64_t next_h2 = hop2_next_tx_seq_ + 1ULL;
            if ((next_h2 - __atomic_load_n(&relay_ctrl_->dr_hop2_acked_seq.seq, __ATOMIC_ACQUIRE)) >
                DirectRelayConfig::kRingSlots) {
                break;
            }
            s16_host_osh_barrier();

            const size_t src_b1_off = layout_.relay_bank_slot_offset(1u, sslot);
            DirectRelayHeader hdr{};
            std::memcpy(&hdr, slab_base_ + src_b1_off, sizeof(hdr));
            const size_t frame_bytes = sizeof(DirectRelayHeader) + static_cast<size_t>(hdr.data_bytes);
            if (hdr.rail_sub >= 2u || frame_bytes > layout_.relay_slot_stride) {
                latch_fault(RingFaultStatus::kIbvWcError, bypassed_sib_rank_, S16HcaRole::kSwitchRail0, sw_seq);
                return did_work;
            }

            const uint64_t h2_seq      = ++hop2_next_tx_seq_;
            const uint32_t dslot       = static_cast<uint32_t>((h2_seq - 1ULL) % DirectRelayConfig::kRingSlots);
            const size_t dst_b2_off    = layout_.relay_bank_slot_offset(2u, dslot);
            const size_t remote_b3_off = layout_.relay_bank_slot_offset(3u, dslot);
            const size_t remote_f_off  = static_cast<size_t>(
                reinterpret_cast<const uint8_t*>(&relay_ctrl_->rx_from_dr_ready[dslot].seq) - slab_base_);

            std::memcpy(slab_base_ + dst_b2_off, slab_base_ + src_b1_off, frame_bytes);
            __atomic_store_n(&relay_ctrl_->rx_from_sw_ready[sslot].seq, 0ULL, __ATOMIC_RELEASE);
            next_sw_rx_seq_.store(sw_seq + 1ULL, std::memory_order_release);
            latest_sw_ack = sw_seq;
            s16_host_osh_barrier();

            if (!post_raw_qp_write(
                    dp,
                    2u + hdr.rail_sub,
                    dst_b2_off,
                    remote_b3_off,
                    frame_bytes,
                    remote_f_off,
                    h2_seq,
                    true,
                    nullptr)) {
                return did_work;
            }
            did_work = true;
        }
        if (latest_sw_ack > 0ULL) {
            const size_t ack_off = static_cast<size_t>(
                reinterpret_cast<const uint8_t*>(&relay_ctrl_->sw_hop1_acked_seq.seq) - slab_base_);
            (void)post_raw_qp_write(
                bypassed_sib_rank_, 0u, layout_.control_offset, ack_off, 0u, ack_off, latest_sw_ack, true, nullptr);
        }

        /* Hop 3: Direct RX (Bank 3) -> Switch TX (Bank 4) -> Final Destination */
        uint64_t latest_dr_ack = 0ULL;
        while (true) {
            const uint64_t dr_seq = next_dr_rx_seq_.load(std::memory_order_relaxed);
            const uint32_t dslot  = static_cast<uint32_t>((dr_seq - 1ULL) % DirectRelayConfig::kRingSlots);
            if (__atomic_load_n(&relay_ctrl_->rx_from_dr_ready[dslot].seq, __ATOMIC_ACQUIRE) != dr_seq) {
                break;
            }
            s16_host_osh_barrier();

            const size_t src_b3_off = layout_.relay_bank_slot_offset(3u, dslot);
            DirectRelayHeader hdr{};
            std::memcpy(&hdr, slab_base_ + src_b3_off, sizeof(hdr));
            const size_t payload_bytes = static_cast<size_t>(hdr.data_bytes);
            if (hdr.rail_sub >= 2u || hdr.dst_final_rank >= 16u ||
                sizeof(DirectRelayHeader) + payload_bytes > layout_.relay_slot_stride) {
                latch_fault(RingFaultStatus::kIbvWcError, dp, S16HcaRole::kDirectRail0, dr_seq);
                return did_work;
            }

            const uint64_t h3_seq = ++hop3_next_tx_seq_;
            const uint32_t hslot  = static_cast<uint32_t>((h3_seq - 1ULL) % DirectRelayConfig::kRingSlots);
            if (hop3_slot_inflight_[hslot]) {
                if (!drain_rail_send_cq(hop3_slot_rail_[hslot])) {
                    return did_work;
                }
                hop3_slot_inflight_[hslot] = false;
            }

            const size_t dst_b4_off = layout_.relay_bank_slot_offset(4u, hslot);
            if (payload_bytes > 0u) {
                std::memcpy(
                    slab_base_ + dst_b4_off,
                    slab_base_ + src_b3_off + sizeof(DirectRelayHeader),
                    payload_bytes);
            }
            __atomic_store_n(&relay_ctrl_->rx_from_dr_ready[dslot].seq, 0ULL, __ATOMIC_RELEASE);
            next_dr_rx_seq_.store(dr_seq + 1ULL, std::memory_order_release);
            latest_dr_ack = dr_seq;
            s16_host_osh_barrier();

            if (!post_raw_qp_write(
                    hdr.dst_final_rank,
                    hdr.rail_sub,
                    (payload_bytes > 0u) ? dst_b4_off : layout_.control_offset,
                    static_cast<size_t>(hdr.remote_data_off),
                    payload_bytes,
                    static_cast<size_t>(hdr.remote_flag_off),
                    hdr.flag_seq_val,
                    true,
                    nullptr)) {
                return did_work;
            }
            if (payload_bytes > min_inline_bytes_) {
                hop3_slot_inflight_[hslot] = true;
                hop3_slot_rail_[hslot]     = hdr.rail_sub;
            }
            did_work = true;
        }
        if (latest_dr_ack > 0ULL) {
            const size_t ack_off = static_cast<size_t>(
                reinterpret_cast<const uint8_t*>(&relay_ctrl_->dr_hop2_acked_seq.seq) - slab_base_);
            (void)post_raw_qp_write(
                dp, 2u, layout_.control_offset, ack_off, 0u, ack_off, latest_dr_ack, true, nullptr);
        }

        return did_work;
    }

    bool transport_poll_completions(uint32_t& out_reaped, std::string* out_err) override {
        out_reaped = 0u;
        for (uint32_t rl = 0u; rl < kMaxHcaRails; ++rl) {
            if (!hca_active_[rl]) continue;
            RoceWcError wc{};
            int n = 0;
            {
                std::lock_guard<std::mutex> lk(rail_mu_[rl]);
                // Unsignaled writes can still report errors on this CQ.
                n = hcas_[rl].poll_send_cq(kPollBatch, &wc);
            }
            if (n < 0) {
                latch_fault(
                    RingFaultStatus::kIbvWcError,
                    my_rank_,
                    static_cast<S16HcaRole>(rl),
                    0ULL,
                    wc);
                if (out_err) *out_err = "IbverbsK2K8Fabric: ibv_poll_cq completion error";
                return false;
            }
            out_reaped += static_cast<uint32_t>(n);
        }
        return true;
    }

    uint32_t transport_max_inline_bytes() const noexcept override {
        return min_inline_bytes_;
    }

    bool transport_is_hardware_rdma() const noexcept override {
        return true;
    }

private:
    static constexpr uint32_t kInvalidQpSlot = 0xFFFFFFFFu;
    static constexpr uint32_t kSignalInterval = 16u;
    static constexpr uint32_t kPollThreshold = 16u;
    static constexpr uint32_t kPollBatch = 32u;

    struct QpPostState {
        uint64_t remote_base = 0u;
        uint64_t* flag_source = nullptr;
        uint32_t rkey = 0u;
        uint32_t lkey = 0u;
        uint32_t slot = kInvalidQpSlot;
        uint32_t count = 0u;
    };

    std::array<RoceHcaDomainT<LibibverbsOps>, kMaxHcaRails>         hcas_{};
    std::array<bool, kMaxHcaRails>                                  hca_active_{};
    std::array<std::mutex, kMaxHcaRails>                            rail_mu_{};
    std::array<ibv_gid, kMaxHcaRails>                               local_gids_{};
    std::array<uint16_t, kMaxHcaRails>                              local_lids_{};
    std::array<std::array<QpPostState, kMaxFabricPeers>, kMaxHcaRails> qp_posts_{};
    std::array<std::array<uint32_t, kMaxHcaRails>, kMaxFabricPeers> local_psn_{};
    K2K8WiredBootstrapMesh                                          bootstrap_mesh_{};
    uint32_t                                                        min_inline_bytes_     = 0u;
    uint8_t                                                         active_direct_mask_   = 0xFFu;
    bool                                                            my_direct_bypassed_   = false;
    uint32_t                                                        my_relay_sib_rank_    = 0u;
    bool                                                            serving_bypassed_sib_ = false;
    uint32_t                                                        bypassed_sib_rank_    = 0u;
    DirectRelayControl*                                             relay_ctrl_           = nullptr;
    std::mutex                                                      relay_tx_mu_{};
    std::mutex                                                      relay_pump_mu_{};
    uint64_t                                                        hop1_next_tx_seq_     = 0ULL;
    uint64_t                                                        hop2_next_tx_seq_     = 0ULL;
    uint64_t                                                        hop3_next_tx_seq_     = 0ULL;
    std::atomic<uint64_t>                                           next_sw_rx_seq_{1ULL};
    std::atomic<uint64_t>                                           next_dr_rx_seq_{1ULL};
    std::array<bool, DirectRelayConfig::kRingSlots>                 hop3_slot_inflight_{};
    std::array<uint32_t, DirectRelayConfig::kRingSlots>             hop3_slot_rail_{};
};

#else /* !S16_HAS_IBVERBS (macOS / host without libibverbs headers) */

class IbverbsK2K8Fabric final : public K2K8BaseFabric {
public:
    IbverbsK2K8Fabric() = default;
    ~IbverbsK2K8Fabric() override { shutdown(); }

    bool init(
        const S16ClusterTopology& topo,
        uint32_t my_rank,
        void* coherent_slab_base,
        const DirectSlabLayout& layout,
        const AdaptiveProxyNapConfig& nap_cfg,
        std::string* out_err) override
    {
        (void)topo;
        (void)my_rank;
        (void)coherent_slab_base;
        (void)layout;
        (void)nap_cfg;
        if (out_err) {
            *out_err =
                "IbverbsK2K8Fabric: host compiled without libibverbs (S16_HAS_IBVERBS not defined); "
                "use SimulatedK2K8Fabric on non-RoCEv2 hosts";
        }
        return false;
    }

    void shutdown() noexcept override {
        stop_proxy_thread();
        base_ready_.store(false, std::memory_order_release);
    }

    bool exchange_startup_agreements(
        const StartupAgreement& local_agree,
        StartupAgreement out_all_peers[S16_DEFAULT_WORLD_SIZE],
        std::string* out_err) override
    {
        (void)local_agree;
        (void)out_all_peers;
        if (out_err) {
            *out_err = "IbverbsK2K8Fabric: libibverbs unavailable on this host";
        }
        return false;
    }

protected:
    bool transport_finish_tracked_writes() noexcept override { return false; }

    bool transport_post_write_with_flag(
        uint32_t dst_rank,
        S16HcaRole rail,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_seq_val,
        bool count_payload_traffic,
        std::string* out_err,
        RoceWriteOptions) override
    {
        (void)dst_rank;
        (void)rail;
        (void)local_data_off;
        (void)remote_data_off;
        (void)data_bytes;
        (void)remote_flag_off;
        (void)flag_seq_val;
        (void)count_payload_traffic;
        if (out_err) *out_err = "IbverbsK2K8Fabric: libibverbs unavailable on this host";
        return false;
    }
};

#endif /* S16_HAS_IBVERBS */

std::unique_ptr<S16Fabric> create_ibverbs_k2k8_fabric() {
    return std::make_unique<IbverbsK2K8Fabric>();
}

} // namespace s16
