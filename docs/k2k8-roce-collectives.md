# $K_2 \square K_8$ ConnectX-7 4-HCA RoCEv2 Fabric & Collective Specification

This document specifies the physical wiring, dual-PCIe Gen5 x4 HCA striping, lockless Thread-Domain `libibverbs` transport, and hierarchical collective algorithms implemented in [`../include/s16_topo.hpp`](../include/s16_topo.hpp), [`../include/s16_rdma.hpp`](../include/s16_rdma.hpp), `src/rdma/`, and [`../sim/s16sim/collectives.py`](../sim/s16sim/collectives.py). All addresses use canonical logical hostnames (`spark-00 .. spark-15`) and RFC 2544 `198.18.<subnet>.0/24` logical subnets.

---

## 1. Physical $K_2 \square K_8$ Topology & Dual-PCIe Gen5 x4 ConnectX-7 Architecture

### 1.1 Why Each GB10 Exposes 4 RoCEv2 HCAs (`2 × PCIe Gen5 x4` Root Complexes)
Each Spark integrates one dual-port 200GbE QSFP56 ConnectX-7 ASIC (`FW 28.50.1002`) wired across **two independent PCIe Gen5 x4 root complexes** (`0000:01:00.{0,1}` and `0002:01:00.{0,1}`):
- **Physical Port `P0`:** `rocep1s0f0` (`enp1s0f0np0`, domain `0000`) + `roceP2p1s0f0` (`enP2p1s0f0np0`, domain `0002`).
- **Physical Port `P1`:** `rocep1s0f1` (`enp1s0f1np1`, domain `0000`) + `roceP2p1s0f1` (`enP2p1s0f1np1`, domain `0002`).

Driving a single HCA hits the PCIe Gen5 x4 ceiling at **`108.7–109.1 Gb/s` (`13.6 GB/s`)**. Driving **both rails** (`r0 + r1`) saturates the 200GbE QSFP56 link at **`184.7–196.0 Gb/s` (`23.5 GB/s` unidirectional, `~44.5 GB/s` full-duplex)** with **`1.43 µs`** 16-byte RDMA write latency.

### 1.2 Dual Uplink-Free 8×200GbE Switch Islands + 8 Symmetric Cross-Island DAC Bridges

```mermaid
flowchart LR
    subgraph IslandA["Island A: Switch CRS804-A (group=0, 8x200GbE, Zero Inter-Switch Uplink)"]
        A0["pos 0: spark-00 (Rank 15, P0=SW)"]
        A1["pos 1: spark-01 (Rank 14, P0=SW)"]
        A23["pos 2..3: spark-02..03 (Ranks 13..12, P0=SW)"]
        A45["pos 4..5: spark-04..05 (Ranks 10..11, P0=SW)"]
        A6["pos 6: spark-06 (Rank 1, P1=SW Swapped!)"]
        A7["pos 7: spark-07 (Rank 0 Head, P0=SW)"]
    end

    subgraph IslandB["Island B: Switch CRS804-B (group=1, 8x200GbE, Zero Inter-Switch Uplink)"]
        B0["pos 0: spark-15 (Rank 4, P0=SW)"]
        B1["pos 1: spark-14 (Rank 5, P0=SW)"]
        B23["pos 2..3: spark-13..12 (Ranks 6..7, P0=SW)"]
        B45["pos 4..5: spark-08..10 (Ranks 9..8, P1=SW Swapped!)"]
        B6["pos 6: spark-09 (Rank 2, P1=SW Swapped!)"]
        B7["pos 7: spark-11 (Rank 3 Relay, P0=SW)"]
    end

    A0 <-->|"200G DAC"| B0
    A1 <-->|"200G DAC"| B1
    A23 <-->|"2x 200G DAC"| B23
    A45 <-->|"2x 200G DAC"| B45
    A6 <-->|"200G DAC"| B6
    A7 <-->|"200G DAC"| B7
```

- **Bisection Bandwidth:** `8 × 200 Gb/s = 1.6 Tb/s` unidirectional (`3.2 Tb/s` full-duplex).
- **Fail-Closed 8-Lane Rule:** Dropping even 1 cross-island DAC link (`7` lanes) creates a `9.38×` bridge hotspot and degrades bulk `AR16` by `27.8%`. [`../scripts/fleet_preflight.py`](../scripts/fleet_preflight.py) fails closed unless all `64/64` HCAs link at `200000Mb/s Full`.

---

## 2. Canonical 16-Rank Assignment & Non-Uniform Port Cabling Table

> [!WARNING]
> **Non-Uniform Physical Cabling on Four Nodes:** Ranks `1` (`spark-06`), `2` (`spark-09`), `8` (`spark-10`), and `9` (`spark-08`) wire **`P1 = Switch` and `P0 = Direct`**, whereas the other 12 nodes wire `P0 = Switch` and `P1 = Direct`. Always index HCAs via `S16HcaRole` (`sw_r0, sw_r1, dr_r0, dr_r1`) from `S16ClusterTopology` (`topo_digest = 0x2921d416edba08a4`).

| Rank | Logical Node | Island (`group`) | Slot (`pos`) | Intra-Switch Sibling (`rank^1`) | Cross-Island Partner | Switch Port (`sw_r0, sw_r1`) | Direct Port (`dr_r0, dr_r1`) | Switch Subnets (`r0 / r1`) | Direct Subnets (`r0 / r1`) |
| ---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`0`** | `spark-07` | `0` (A) | `7` | `1` (`spark-06`) | `3` (`spark-11`) | `P0` | `P1` | `198.18.11.18/24`, `198.18.12.18/24` | `198.18.45.8/24`, `198.18.46.8/24` |
| **`1`** | **`spark-06`** | `0` (A) | `6` | `0` (`spark-07`) | `2` (`spark-09`) | **`P1`** | **`P0`** | `198.18.11.17/24`, `198.18.12.17/24` | `198.18.43.7/24`, `198.18.44.7/24` |
| **`2`** | **`spark-09`** | `1` (B) | `6` | `3` (`spark-11`) | `1` (`spark-06`) | **`P1`** | **`P0`** | `198.18.21.20/24`, `198.18.22.20/24` | `198.18.43.10/24`, `198.18.44.10/24` |
| **`3`** | `spark-11` | `1` (B) | `7` | `2` (`spark-09`) | `0` (`spark-07`) | `P0` | `P1` | `198.18.21.22/24`, `198.18.22.22/24` | `198.18.45.12/24`, `198.18.46.12/24` |
| **`4`** | `spark-15` | `1` (B) | `0` | `5` (`spark-14`) | `15` (`spark-00`) | `P0` | `P1` | `198.18.21.26/24`, `198.18.22.26/24` | `198.18.31.16/24`, `198.18.32.16/24` |
| **`5`** | `spark-14` | `1` (B) | `1` | `4` (`spark-15`) | `14` (`spark-01`) | `P0` | `P1` | `198.18.21.25/24`, `198.18.22.25/24` | `198.18.33.15/24`, `198.18.34.15/24` |
| **`6`** | `spark-13` | `1` (B) | `2` | `7` (`spark-12`) | `13` (`spark-02`) | `P0` | `P1` | `198.18.21.24/24`, `198.18.22.24/24` | `198.18.35.14/24`, `198.18.36.14/24` |
| **`7`** | `spark-12` | `1` (B) | `3` | `6` (`spark-13`) | `12` (`spark-03`) | `P0` | `P1` | `198.18.21.23/24`, `198.18.22.23/24` | `198.18.37.13/24`, `198.18.38.13/24` |
| **`8`** | **`spark-10`** | `1` (B) | `5` | `9` (`spark-08`) | `11` (`spark-05`) | **`P1`** | **`P0`** | `198.18.21.21/24`, `198.18.22.21/24` | `198.18.41.11/24`, `198.18.42.11/24` |
| **`9`** | **`spark-08`** | `1` (B) | `4` | `8` (`spark-10`) | `10` (`spark-04`) | **`P1`** | **`P0`** | `198.18.21.19/24`, `198.18.22.19/24` | `198.18.39.9/24`, `198.18.40.9/24` |
| **`10`** | `spark-04` | `0` (A) | `4` | `11` (`spark-05`) | `9` (`spark-08`) | `P0` | `P1` | `198.18.11.15/24`, `198.18.12.15/24` | `198.18.39.5/24`, `198.18.40.5/24` |
| **`11`** | `spark-05` | `0` (A) | `5` | `10` (`spark-04`) | `8` (`spark-10`) | `P0` | `P1` | `198.18.11.16/24`, `198.18.12.16/24` | `198.18.41.6/24`, `198.18.42.6/24` |
| **`12`** | `spark-03` | `0` (A) | `3` | `13` (`spark-02`) | `7` (`spark-12`) | `P0` | `P1` | `198.18.11.14/24`, `198.18.12.14/24` | `198.18.37.4/24`, `198.18.38.4/24` |
| **`13`** | `spark-02` | `0` (A) | `2` | `12` (`spark-03`) | `6` (`spark-13`) | `P0` | `P1` | `198.18.11.13/24`, `198.18.12.13/24` | `198.18.35.3/24`, `198.18.36.3/24` |
| **`14`** | `spark-01` | `0` (A) | `1` | `15` (`spark-00`) | `5` (`spark-14`) | `P0` | `P1` | `198.18.11.12/24`, `198.18.12.12/24` | `198.18.33.2/24`, `198.18.34.2/24` |
| **`15`** | `spark-00` | `0` (A) | `0` | `14` (`spark-01`) | `4` (`spark-15`) | `P0` | `P1` | `198.18.11.11/24`, `198.18.12.11/24` | `198.18.31.1/24`, `198.18.32.1/24` |

---

## 3. Lockless Thread-Domain Extended Verbs & Striping Rules

1. **RoCEv2 Production Parameters:** Ethernet MTU `1500` $\implies$ `path_mtu = IBV_MTU_1024` (hardcoding `IBV_MTU_4096` drops packets `> 1500 B` on CRS804 bridges!), `gid_index = 3` (`RoCE v2` IPv4-mapped), `hop_limit = 1`, `traffic_class = 0` (non-PFC), `timeout = 10` (`4.19 ms`), `retry_cnt = 7`, `rnr_retry = 7`.
2. **Lockless `ibv_td` + Single-Doorbell Chained `RDMA_WRITE`:**
   - Allocates `ibv_alloc_td` + `ibv_alloc_parent_domain` + `ibv_create_qp_ex` (`sq_sig_all = 0`) so `mlx5` elides internal `pthread_spin_lock` contention.
   - Posts the payload and an 8-byte sequence number in one `ibv_wr_complete()` doorbell. QP creation probes inline sizes of 512, 256, 64 and 0 bytes in order. Single-source writes use the smaller of the QP grant and 512 bytes. On ConnectX-7, `RDMA_WRITE` needs an extra 16-byte remote address and key segment. Using a reported 956-byte SEND grant for a 948–956 byte control frame can trigger vendor error `0x68`.
   - With a 512-byte grant, 448-byte latent shards and 455-byte direct writes fit inline. The 910-byte switch writes use registered memory. If even the sequence number cannot go inline, the sender uses a registered cell per rail and waits for send completion before reusing it.
   - **Strict Reverse-Order Teardown:** `ibv_destroy_qp -> ibv_dereg_mr -> ibv_destroy_cq -> ibv_dealloc_pd(parent) -> ibv_dealloc_td -> ibv_dealloc_pd(base) -> ibv_close_device` prevents `mlx5` `EBUSY` errors.
3. **Dual-Rail Striping & 7-Phase $K_8$ XOR Schedule:**
   - **1-to-1 QPs (`Direct` & `PAIR_LOCAL`):** `<= 16 KiB` posts on Rail 0 (`r0`) only; `> 16 KiB` splits 50/50 on a 64-byte cacheline boundary across `r0 + r1` (`23.5 GB/s`).
   - In bulk RS16 and both AR16 switch hops, phases 1 through 6 send even XOR partners on rail 0 and odd partners on rail 1. Phase 7 uses both rails for large transfers. Pair gather retains dual-rail striping.
   - On each of the first six bulk RS16 phases, a two-SGE write gathers the BF16 slices for islands A and B into contiguous peer memory and publishes one flag. Phase 7 sends one slice per rail. This takes eight payload posts per rank per bulk tile. On a single-SGE provider, the first six phases use two ordered writes per peer, with only the second flag satisfying the receive wait. The fallback takes fourteen posts and sends the same bytes. Registered inputs go directly from the GPU transmit plane to the NIC. Other inputs use the staging pool. Peers acknowledge the final tile before the source plane can be reused.
   - **Bulk switch transfers** use seven XOR phases. In phase `k` from 1 through 7, position `p` exchanges with `p ^ k`. The maximum peer payload determines the wave size on all ranks, including on the last tile. Up to 256 KiB per peer permits four phases per wave. Larger payloads use two. For a full 4 MiB reduction tile the peer payload is 512 KiB, so phases run in groups of 2, 2, 2 and 1.

---

## 4. $K_2 \square K_8$ Hierarchical Collective Suite & $\alpha$-$\beta$ Physics

For the reduction rows below, $S$ is the size of the full BF16 input on one rank. The figures count outgoing data, excluding flags and headers. For RS16 and three-hop AR16 the direct link carries one FP32 island sum per element of the reduced shard. Each 2-byte BF16 element therefore costs 4 bytes on the direct hop. AR16 uses two hops for inputs up to `S16_AR16_TWOHOP_MAX_BYTES` (7,168 bytes by default). This includes a single 3,584-element BF16 latent. A 7,168-element BF16 hidden vector uses three hops. Set the cutoff to zero to force three hops. For the registered-path medians see [Direct qualification](direct-qualification.md).

All 16 ranks agree on the effective two-hop limit at startup. The limit
cannot exceed 512 KiB or half the smaller of the TX slot and RX stripe.
For two hops, registered BF16 sends go directly from
the GPU TX plane to the DAC partner. For the switch hop, each write gathers
the local TX plane and partner RX stripe as two SGEs in rank-pair order.
The sender waits for local completions before reusing either source. A
provider limited to one send SGE stages the switch pair in a ring slot.

| Collective Primitive | Algorithm & Threshold | Switch Wire / Node | Direct Wire / Node | Measured / Calibrated Latency |
| :--- | :--- | ---: | ---: | :--- |
| **`PAIR_LOCAL` (`pos ^ 1`)** | 1-hop intra-switch sibling (`rank ^ 1`) | $S$ | $0$ | **`13.87 µs`** (`4 KiB`), `15.74 µs` (`24 KiB`), `25.43 µs` (`128 KiB`) |
| **`PAIR_AG16` ($S/16 \to S$)** | `DIRECT_AG2` $\to$ `SWITCH_AG8` | $\frac{7}{8}S$ | $\frac{1}{16}S$ | `~19 – 24 µs` small-msg (`80 B` DSpark top-k gather!) |
| **`alltoall_16` ($S \to S$)** | Direct exchange of eight slices followed by seven switch pairs | $\frac{7}{8}S$ | $\frac{1}{2}S$ | Unmeasured |
| **`RS16` ($S \to S/16$)** | `SWITCH_RS8` $\to$ `DIRECT_RS2` | $\frac{7}{8}S$ | $\frac{1}{8}S$ | Awaiting hardware measurement |
| **`AR16` up to 7 KiB** | `DIRECT_FULL_AR2` $\to$ `SWITCH_FULL_AR8` | $14S$ | $S$ | 30.32 µs at 14 KiB |
| **`AR16` above 7 KiB** | `SWITCH_RS8` $\to$ `DIRECT_AR2` $\to$ `SWITCH_AG8` | $\frac{7}{4}S$ | $\frac{1}{4}S$ | Awaiting hardware measurement |
| **`OWNER_GATHER` / `SCATTER`** | 1-hop intra-switch to `pos == mla_ord % 8` | $7(S_q + S_o)$ | **$0$ (zero DAC!)** | `~28 µs` roundtrip (`87.5%` less switch KV traffic) |
| **`EP=16` Dispatch + Combine** | 2-hop Direct DAC + Switch (`3,712 B` MXFP8 + `7,184 B` BF16) | $\le 0.94\text{ MB/tok}$ | $\le 0.47\text{ MB/tok}$ | **`61.5 GB` @ `65K` prefill vs SGLang `16.50 TB` (`268×` less!)** |

### Control commands and slot admission

A control command can span 16 frames of 327,560 payload bytes each.
Rank 0 checks the full 5,240,960-byte limit before committing any pending
tree truncations. A vision command includes the truncations, slot number,
image count, one 64-byte record per image and the prepared pixels.

Each rank contributes a 32-bit status through PAIR_AG16 after vision
encoding. A negative vote triggers a slot reset before admission can
resume. GPU ranks also vote on the reset launch. A broadcast failure
after a local commit or a failed distributed reset stops the engine.

### Pipelined reduction

RS16 keeps two tiles in flight across three ring slots. After posting a
tile's DAC exchange, the sender starts the next switch wave. Local
subtrees are computed during the first wave and the DAC result is
combined during the last wave. Independent RX stripes protect readers
when slots wrap. The final tile retains explicit peer credits and the
registered TX completion fence. The pipeline preserves the canonical
island tree and rounds to BF16 once at the end. The RS16 tile fits
16 BF16 shards in a TX slot and one FP32 shard in an RX stripe, up to
8 MiB of BF16 input. With the K3.1 vocabulary of 163,840 the ring
provides 5 MiB per TX slot and RX stripe, allowing 320 KiB per BF16 shard.

The pinned reduction pool starts at 4,096 elements for all three stages.
During K8 waits, the CPU checks arriving peers and prefetches the first
KiB of each ready input before reducing in canonical rank order. For
gather shards up to 512 bytes a single read feeds the local destination
and the switch transmission buffer.
`S16_REDUCE_POOL_MIN_ELEMS` sets a common threshold in elements.
`S16_REDUCE_SUBTREE8_MIN_ELEMS` and `S16_REDUCE_FINAL2_MIN_ELEMS` take
precedence for their respective stages.
`S16_REDUCE_POOL_THREADS` sets the number of helpers in addition to
the calling thread. Values from 0 to 8 are valid. Zero runs on the caller
alone. A 20-core GB10 defaults to seven Cortex-X925 helpers on CPUs
19, 18, 17, 16, 15, 7 and 6. The optional eighth helper uses CPU 5.
CPU 9 and CPU 8 remain available for the engine and proxy.
Dispatches below 32,768 elements wake at most three helpers. This keeps
the extra workers out of the decode completion barrier.

### Destination-specific SP16 prefill

Both `pair_ag16` and `alltoall_16` pipeline two tiles on the three-slot
ring. The first switch wave of a tile overlaps the next DAC send. The
last wave overlaps its receive and staging for the next switch exchange.
Each tile uses one slot because its switch peers and direct partner have
disjoint RX stripes and credits. The reduction pool stages slices of
32 KiB or more. Hardware limits each slice to 512 KiB, subject to the
slot capacity. A 5 MiB TX slot holds eight destination pairs of 320 KiB
slices or a single shared pair of 512 KiB slices.

For `alltoall_16`, each rank supplies $S = 16b$ bytes, where $b$ is the
common slice size. Rank $d$ receives source $s$'s slice $d$ at byte offset
$s b$. Each source orders its eight opposite-island slices by switch
position and exchanges them over the DAC. It then sends each XOR partner
two slices, one from its local input and one from its direct mate. This
costs $8b + 14b = 22b$ bytes per rank. All offsets visible to the caller
use canonical ranks, including on the non-contiguous island maps.

With $R = \lceil M/16 \rceil$ local rows, latent normalization packs
$b = 232R$ bytes for each routed-up projection. Each row contains 224
MXFP8 values, seven UE8M0 scales and one `0x7f` padding byte. At 4,800
rows each rank sends 1,531,200 bytes per MoE layer, down from
$15 \times 3696R$ or 16,632,000 bytes for a full gather. The five DSpark
taps share a single exchange. Each FC shard consumes 2,240 contiguous
BF16 columns of the concatenated taps per row. At the same row count
this takes 29,568,000 bytes per rank, down from 322,560,000 bytes for
five full tap gathers. These figures count payload bytes only.

Use disjoint caller buffers outside the registered fabric slab or reuse
the exact input base in place. Partial overlaps are invalid. All ranks
may instead receive directly at `sp_gather_offset() + offset` after RS16 if
`can_gather_sp(b, offset)` holds. The offset in bytes must agree across
all ranks. Microbatches can keep disjoint windows live simultaneously.
Finish consuming each window before contributing to the RS16 that
synchronizes all switch peers before reuse of that window.
The DSpark tap exchange uses ordinary staged buffers.

### Island broadcast for prefill

Each owner sends a packet around its island in increasing position order.
A packet carrying `M` query rows and `U` distinct physical KV slots occupies
`16 + 4096 M + 656 U` bytes, excluding transport flags. Each of seven
links carries that packet once. The last receiver sends no data back to
the owner. The first four bytes communicate the exact packet length.
The remaining bytes include the reserved header space, 2,048 unsigned
16-bit indices per row (`0xffff` masks a key) and unchanged FP8 KV entries.

The broadcast pipelines up to 256 KiB per tile through three registered
slots. Each relay stages its own TX copy before releasing the upstream
credit. Both islands reserve the same range of sequence numbers from
the common capacity, even if their actual payload lengths differ.
Long-context DSA still gathers selected indices to the owner before this
exchange. The broadcast replaces the attention query and output exchanges.

### 0-ULP Canonical Balanced Binary FP32 Reduction (`canonical_tree_sum_f32_16`)
Both all-reduce schedules, reduce-scatter and the CPU oracle use the
same balanced FP32 tree. Each island computes
`((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7))` in ascending switch position.
The root adds island A to island B and rounds once for BF16 outputs.
The previous global-rank tree can produce different floating-point
results on the same inputs. Startup protocol revision 10 checks both expert shuffle stages, target head
precision and the effective UMA floor before accepting work. Deploy the same
build on every rank. Eligible EP8/TP2 shards default to EP2/TP8. The second
shuffle to EP1/TP16 is experimental. The target head defaults to BF16 and
all ranks must agree on Q-A sharding.

`ep16_combine_latent_f32` still accumulates the top-16 routed expert
contributions in ascending `src_expert_id` order before `routed_expert_norm`.
