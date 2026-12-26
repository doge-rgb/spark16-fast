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
 *     `{288, 256, 128, 64}`, and strict reverse-order teardown:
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
    close_all();
#if !defined(__linux__) && !defined(__APPLE__)
    (void)topo; (void)my_rank; (void)timeout_ms; (void)use_loopback; (void)loopback_port_base;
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

    /* Enumerate wired neighbors:
     *   - For K2xK8 (world_size == 16): 7 intra-switch peers + 1 direct DAC partner = 8 neighbors.
     *   - For smaller world_size (< 16): all world_size - 1 peers. */
    std::array<bool, 16> is_expected_neighbor{};
    if (topo.world_size == 16u) {
        const uint8_t my_grp = topo.entry(my_rank).island_group;
        for (uint32_t p = 0u; p < 16u; ++p) {
            if (p == my_rank) continue;
            if (topo.entry(p).island_group == my_grp ||
                p == topo.entry(my_rank).direct_peer_rank) {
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
        initialized_ = true;
        return true;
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

    /* Bind listener socket(s) strictly to wired ConnectX-7 IPs (or 127.0.0.1 in loopback tests) */
    std::vector<int> listen_fds;
    auto close_listeners = [&]() {
        for (int lfd : listen_fds) {
            if (lfd >= 0) ::close(lfd);
        }
        listen_fds.clear();
    };

    const uint16_t my_port = port_for_rank(my_rank);
    if (use_loopback) {
        const int fd = create_bound_listener("127.0.0.1", my_port, out_err);
        if (fd < 0) return false;
        listen_fds.push_back(fd);
    } else {
        const std::string sw_ip =
            strip_ipv4_cidr_prefix(topo.entry(my_rank).hca(S16HcaRole::kSwitchRail0).ipv4_cidr);
        const std::string dr_ip =
            strip_ipv4_cidr_prefix(topo.entry(my_rank).hca(S16HcaRole::kDirectRail0).ipv4_cidr);
        const int fd_sw = create_bound_listener(sw_ip, my_port, out_err);
        if (fd_sw < 0) return false;
        listen_fds.push_back(fd_sw);
        if (dr_ip != sw_ip) {
            const int fd_dr = create_bound_listener(dr_ip, my_port, out_err);
            if (fd_dr < 0) {
                close_listeners();
                return false;
            }
            listen_fds.push_back(fd_dr);
        }
    }

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    size_t connected_count = 0u;

    while (connected_count < neighbors_.size()) {
        /* 1. Accept any pending incoming connections from higher/lower peers (we enforce r < peer dials) */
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

        /* 2. Dial all higher-ranked neighbors (my_rank < peer) not yet connected */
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
                *out_err = "K2K8WiredBootstrapMesh: timed out connecting 8-neighbor wired TCP mesh on rank " +
                           std::to_string(my_rank);
            }
            return false;
        }
        AdaptiveIdleNapController::sleep_us(5000u); /* 5 ms skew retry interval */
    }

    close_listeners();
    initialized_ = true;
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
    /* Send to all 8 neighbors first (112B fits inside kernel socket send buffer -> 0 deadlock) */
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
#if !defined(__linux__) && !defined(__APPLE__)
    (void)local_agree; (void)out_all_peers;
    if (out_err) *out_err = "K2K8WiredBootstrapMesh: POSIX sockets unavailable";
    return false;
#else
    if (!initialized_) {
        if (out_err) *out_err = "K2K8WiredBootstrapMesh: mesh not connected";
        return false;
    }
    for (uint32_t r = 0u; r < S16_DEFAULT_WORLD_SIZE; ++r) {
        out_all_peers[r] = StartupAgreement{};
    }
    out_all_peers[my_rank_] = local_agree;

    if (topo_.world_size == 16u) {
        /* Hop 1: Exchange with 1:1 cross-island direct partner */
        const uint32_t dp = topo_.entry(my_rank_).direct_peer_rank;
        if (!send_exact_fd(peer_fds_[dp], &local_agree, sizeof(StartupAgreement), 15000u) ||
            !recv_exact_fd(peer_fds_[dp], &out_all_peers[dp], sizeof(StartupAgreement), 15000u)) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: Hop-1 direct StartupAgreement exchange failed";
            return false;
        }

        /* Hop 2: Exchange 2-rank bundle across all 7 intra-switch peers */
        const TwoEntryAgreementPacket pkt{my_rank_, dp, local_agree, out_all_peers[dp]};
        const uint8_t my_grp = topo_.entry(my_rank_).island_group;
        for (uint8_t pos = 0u; pos < 8u; ++pos) {
            const uint32_t peer = topo_.rank_at(my_grp, pos);
            if (peer == my_rank_) continue;
            if (!send_exact_fd(peer_fds_[peer], &pkt, sizeof(pkt), 15000u)) {
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: Hop-2 switch StartupAgreement send failed";
                return false;
            }
        }
        for (uint8_t pos = 0u; pos < 8u; ++pos) {
            const uint32_t peer = topo_.rank_at(my_grp, pos);
            if (peer == my_rank_) continue;
            TwoEntryAgreementPacket rx_pkt{};
            if (!recv_exact_fd(peer_fds_[peer], &rx_pkt, sizeof(rx_pkt), 15000u) ||
                rx_pkt.rank_a >= 16u || rx_pkt.rank_b >= 16u) {
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: Hop-2 switch StartupAgreement recv failed";
                return false;
            }
            out_all_peers[rx_pkt.rank_a] = rx_pkt.agree_a;
            out_all_peers[rx_pkt.rank_b] = rx_pkt.agree_b;
        }
    } else {
        for (uint32_t peer : neighbors_) {
            if (!send_exact_fd(peer_fds_[peer], &local_agree, sizeof(StartupAgreement), 15000u)) {
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: StartupAgreement send failed";
                return false;
            }
        }
        for (uint32_t peer : neighbors_) {
            if (!recv_exact_fd(peer_fds_[peer], &out_all_peers[peer], sizeof(StartupAgreement), 15000u)) {
                if (out_err) *out_err = "K2K8WiredBootstrapMesh: StartupAgreement recv failed";
                return false;
            }
        }
    }

    for (uint32_t r = 1u; r < topo_.world_size; ++r) {
        if (!verify_startup_agreement(out_all_peers[0], out_all_peers[r], r, out_err)) {
            return false;
        }
    }
    return true;
#endif
}

bool K2K8WiredBootstrapMesh::barrier_2hop(std::string* out_err) {
#if !defined(__linux__) && !defined(__APPLE__)
    if (out_err) *out_err = "K2K8WiredBootstrapMesh: POSIX sockets unavailable";
    return false;
#else
    if (!initialized_) {
        if (out_err) *out_err = "K2K8WiredBootstrapMesh: mesh not connected";
        return false;
    }
    const uint32_t token = kBootstrapWireMagic ^ my_rank_;
    for (uint32_t peer : neighbors_) {
        if (!send_exact_fd(peer_fds_[peer], &token, sizeof(token), 15000u)) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: barrier send failed";
            return false;
        }
    }
    for (uint32_t peer : neighbors_) {
        uint32_t rx_tok = 0u;
        if (!recv_exact_fd(peer_fds_[peer], &rx_tok, sizeof(rx_tok), 15000u) ||
            rx_tok != (kBootstrapWireMagic ^ peer)) {
            if (out_err) *out_err = "K2K8WiredBootstrapMesh: barrier recv failed";
            return false;
        }
    }
    return true;
#endif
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

} // namespace

class IbverbsK2K8Fabric final : public K2K8BaseFabric {
public:
    IbverbsK2K8Fabric() {
        for (auto& row : peer_qp_slot_) {
            row.fill(kInvalidQpSlot);
        }
        for (auto& row : qp_post_cnt_) {
            row.fill(0u);
        }
    }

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

        /* 1. Open all 4 role-indexed ConnectX-7 HCAs (sw_r0, sw_r1, dr_r0, dr_r1),
         *    verify IBV_PORT_ACTIVE & RoCEv2 GID 3, and register Direct-MR slab. */
        for (uint32_t rl = 0u; rl < kMaxHcaRails; ++rl) {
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

            ibv_port_attr port_attr{};
            if (ibv_query_port(hcas_[rl].ctx(), ep.ib_port_num, &port_attr) != 0 ||
                port_attr.state != IBV_PORT_ACTIVE) {
                if (out_err) {
                    *out_err = std::string("IbverbsK2K8Fabric: HCA ") + ep.hca_name +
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

        local_mr_info_.rkey_sw[0] = hcas_[0].rkey();
        local_mr_info_.rkey_sw[1] = hcas_[1].rkey();
        local_mr_info_.rkey_dr[0] = hcas_[2].rkey();
        local_mr_info_.rkey_dr[1] = hcas_[3].rkey();

        /* 2. Create 16 RC Extended QPs (7 switch peers x 2 rails + 1 direct partner x 2 rails) */
        RoceQpInitConfig qp_cfg{};
        qp_cfg.preferred_inline = 288u;
        qp_cfg.min_inline       = 64u;
        qp_cfg.sq_sig_all       = false;

        RoceNeighborWireBundle outgoing[S16_DEFAULT_WORLD_SIZE]{};
        for (uint32_t peer = 0u; peer < 16u; ++peer) {
            if (peer == my_rank_) continue;
            const bool same_island = (topo_.entry(peer).island_group == my_entry.island_group);
            const bool is_direct   = (peer == my_entry.direct_peer_rank);
            if (!same_island && !is_direct) continue;

            outgoing[peer].magic      = kBootstrapWireMagic;
            outgoing[peer].src_rank   = my_rank_;
            outgoing[peer].dst_rank   = peer;
            outgoing[peer].world_size = topo_.world_size;
            outgoing[peer].mr_info    = local_mr_info_;

            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t rl = same_island ? sub : (2u + sub);
                uint32_t slot_idx = 0u;
                if (!hcas_[rl].create_peer_qp(peer, qp_cfg, slot_idx, out_err)) {
                    shutdown();
                    return false;
                }
                peer_qp_slot_[peer][rl] = slot_idx;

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

        min_inline_bytes_ = 288u;
        for (uint32_t rl = 0u; rl < kMaxHcaRails; ++rl) {
            if (hcas_[rl].stats().probed_inline_bytes > 0u) {
                min_inline_bytes_ = std::min(min_inline_bytes_, hcas_[rl].stats().probed_inline_bytes);
            }
        }

        /* 3. Connect skew-tolerant (180s) 8-neighbor wired TCP bootstrap mesh */
        if (!bootstrap_mesh_.connect_8neighbor_mesh(
                topo_,
                my_rank_,
                kBootstrapSkewTimeoutSecs * 1000u,
                false,
                0u,
                out_err)) {
            shutdown();
            return false;
        }

        RoceNeighborWireBundle incoming[S16_DEFAULT_WORLD_SIZE]{};
        if (!bootstrap_mesh_.exchange_neighbor_qp_bundles(outgoing, incoming, out_err)) {
            shutdown();
            return false;
        }

        /* 4. Verify peer Direct-MR layout checksums & transition all 16 QPs RESET->INIT->RTR->RTS */
        const ibv_mtu mtu_enum = to_ibv_mtu_enum(active_mtu);
        for (uint32_t peer = 0u; peer < 16u; ++peer) {
            if (!bootstrap_mesh_.is_connected_neighbor(peer)) continue;
            const DirectSlabMrInfo& pmr = incoming[peer].mr_info;
            if (pmr.layout_checksum != local_mr_info_.layout_checksum ||
                pmr.slab_bytes != local_mr_info_.slab_bytes) {
                if (out_err) {
                    *out_err = "IbverbsK2K8Fabric: DirectSlabMrInfo layout mismatch with peer " +
                               std::to_string(peer);
                }
                shutdown();
                return false;
            }
            peer_mrs_[peer] = pmr;

            const bool same_island = (topo_.entry(peer).island_group == my_entry.island_group);
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t rl = same_island ? sub : (2u + sub);
                const uint32_t slot_idx = peer_qp_slot_[peer][rl];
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

        /* 2. Strict reverse-order mlx5 teardown across all 4 HCAs:
         *    qp -> mr -> cq -> parent_pd -> td -> base_pd -> ctx */
        for (size_t i = kMaxHcaRails; i > 0u; --i) {
            std::lock_guard<std::mutex> lk(rail_mu_[i - 1u]);
            hcas_[i - 1u].teardown_reverse_order();
        }
        for (auto& row : peer_qp_slot_) {
            row.fill(kInvalidQpSlot);
        }
        for (auto& row : qp_post_cnt_) {
            row.fill(0u);
        }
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
    bool transport_post_write_with_flag(
        uint32_t dst_rank,
        S16HcaRole rail,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_seq_val,
        bool count_payload_traffic,
        std::string* out_err) override
    {
        const uint32_t rl = static_cast<uint32_t>(rail);
        if (dst_rank >= 16u || rl >= kMaxHcaRails) return false;
        const uint32_t qp_idx = peer_qp_slot_[dst_rank][rl];
        if (qp_idx == kInvalidQpSlot) {
            if (out_err) *out_err = "IbverbsK2K8Fabric: no active QP for target peer/rail";
            return false;
        }

        const DirectSlabMrInfo& pmr = peer_mrs_[dst_rank];
        const uint32_t remote_rkey =
            (rl < 2u) ? pmr.rkey_sw[rl] : pmr.rkey_dr[rl - 2u];

        RoceChainedWriteFlagReq req{};
        req.local_data_addr  = reinterpret_cast<uint64_t>(slab_base_ + local_data_off);
        req.local_data_lkey  = hcas_[rl].lkey();
        req.remote_data_addr = pmr.vaddr + remote_data_off;
        req.data_bytes       = data_bytes;
        req.remote_flag_addr = pmr.vaddr + remote_flag_off;
        req.flag_seq_val     = flag_seq_val;
        req.remote_rkey      = remote_rkey;
        req.wr_id            = (static_cast<uint64_t>(dst_rank) << 56u) | flag_seq_val;

        uint32_t vendor_err = 0u;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(rail_mu_[rl]);
            /* Signal every 8th post per QP (<= 16 SQ WQEs per signal vs 128-entry SQ depth),
             * cutting ConnectX-7 CQE PCIe DMA & CQ polling overhead by 8x. */
            req.signal_flag = ((++qp_post_cnt_[dst_rank][rl] & 7u) == 0u);
            if (hcas_[rl].pending_signaled_sends() >= 4u) {
                if (hcas_[rl].poll_send_cq(16u, &vendor_err) < 0) {
                    latch_fault(RingFaultStatus::kIbvWcError, dst_rank, rail, flag_seq_val, vendor_err);
                    return false;
                }
            }
            ok = hcas_[rl].post_chained_write_with_flag(qp_idx, req, &shutdown_flag_, &vendor_err);
        }
        if (!ok) {
            latch_fault(RingFaultStatus::kIbvWcError, dst_rank, rail, flag_seq_val, vendor_err);
            if (out_err) *out_err = "IbverbsK2K8Fabric: post_chained_write_with_flag failed";
            return false;
        }
        if (count_payload_traffic && data_bytes > 0u) {
            note_tx_accounting(rail, data_bytes);
        }
        return true;
    }

    bool transport_poll_completions(uint32_t& out_reaped, std::string* out_err) override {
        out_reaped = 0u;
        for (uint32_t rl = 0u; rl < kMaxHcaRails; ++rl) {
            uint32_t vendor_err = 0u;
            int n = 0;
            {
                std::lock_guard<std::mutex> lk(rail_mu_[rl]);
                n = hcas_[rl].poll_send_cq(16u, &vendor_err);
            }
            if (n < 0) {
                latch_fault(
                    RingFaultStatus::kIbvWcError,
                    my_rank_,
                    static_cast<S16HcaRole>(rl),
                    0ULL,
                    vendor_err);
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

    std::array<RoceHcaDomainT<LibibverbsOps>, kMaxHcaRails>         hcas_{};
    std::array<std::mutex, kMaxHcaRails>                            rail_mu_{};
    std::array<ibv_gid, kMaxHcaRails>                               local_gids_{};
    std::array<uint16_t, kMaxHcaRails>                              local_lids_{};
    std::array<std::array<uint32_t, kMaxHcaRails>, kMaxFabricPeers> peer_qp_slot_{};
    std::array<std::array<uint32_t, kMaxHcaRails>, kMaxFabricPeers> qp_post_cnt_{};
    std::array<std::array<uint32_t, kMaxHcaRails>, kMaxFabricPeers> local_psn_{};
    std::array<DirectSlabMrInfo, kMaxFabricPeers>                   peer_mrs_{};
    K2K8WiredBootstrapMesh                                          bootstrap_mesh_{};
    uint32_t                                                        min_inline_bytes_ = 256u;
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
    bool transport_post_write_with_flag(
        uint32_t dst_rank,
        S16HcaRole rail,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_seq_val,
        bool count_payload_traffic,
        std::string* out_err) override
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
