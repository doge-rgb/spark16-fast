# Proven Operational & Kernel Lessons Ledger (`spark16-fast`)

This ledger distills every empirically verified win, failure mode, and hardware guardrail established across the 16-node GB10 Spark Kimi K3.1 Pro bringup and the 4-node GB10 `sm_121a` C++/CUDA/RoCEv2 engine lineage. Every protocol struct and kernel interface in `include/s16_*.{h,hpp}` encodes these invariants directly so historical traps cannot recur.

---

## 1. Proven Wins (Mandatory Architectural Foundations)

### 1.1 8-Lane $K_2 \square K_8$ Canonical Rank Order (`0..15` <-> `spark-07..spark-00`)
- **Physical Graph:** Two uplink-free 8×200GbE switch islands (`CRS804-A`: `spark-00..07`; `CRS804-B`: `spark-08..15`) bridged by **8 dedicated 1:1 200GbE QSFP56 cross-island DAC links** (`1.6 Tb/s` unidirectional / `3.2 Tb/s` full-duplex bisection).
- **Canonical Rank Assignment (`0..15`):**
  `[spark-07, spark-06, spark-09, spark-11, spark-15, spark-14, spark-13, spark-12, spark-10, spark-08, spark-04, spark-05, spark-03, spark-02, spark-01, spark-00]`.
- **Why It Wins:**
  1. Every `{2g, 2g+1}` `EP=8, MoE-TP=2` sibling pair (`rank ^ 1`) sits on the **same physical switch** at sibling slots `pos ^ 1` (`13.87 µs` 1-hop `PAIR_LOCAL`).
  2. Every slot `pos in 0..7` on Island A (`group=0`) connects via a dedicated 200GbE DAC cable directly to slot `pos` on Island B (`group=1`).
  3. Compress 16-rank bulk `AR16` cross-island traffic by **`15×`** (`3-hop RS8 -> DIRECT_AR2 -> AG8`, `44.34 µs` at `10 KiB` vs `~320 µs` 16-hop NCCL ring; `4.964 ms` at `40 MiB`), and collapse small decode `AR16` (`<= 7 KiB` by default) to **2 hops** (`DIRECT_FULL_AR2 -> SWITCH_FULL_AR8`, `~23–30 µs`).

### 1.2 Role-Bound 4-HCA Dual-Rail Striping (`2 × PCIe Gen5 x4` per 200GbE Port)
- Each GB10 ConnectX-7 ASIC attaches via **two independent PCIe Gen5 x4 root ports** (`0000:01:00.{0,1}` -> `rocep1s0f{0,1}`, and `0002:01:00.{0,1}` -> `roceP2p1s0f{0,1}`). A single HCA caps at `108.7–109.1 Gb/s` (`13.6 GB/s`); driving both rails reaches **`184.7–196.0 Gb/s` (`23.5 GB/s`)** at `1.43 µs` write latency.
- **Non-Uniform Physical Cabling Resolved in `s16_topo.hpp`:** While 12 nodes cable `P0 = Switch, P1 = Direct`, **four nodes (`spark-06`, `spark-08`, `spark-09`, `spark-10`) cable `P1 = Switch, P0 = Direct`**. Always bind `ports[0..1] = (sw_r0, sw_r1)` and `ports[2..3] = (dr_r0, dr_r1)` from per-rank topology metadata.
- **Striping Rules:**
  - On 1-to-1 links (`Direct` & `PAIR_LOCAL`), transfers up to 16 KiB use Rail 0 only. Single-source writes use `IBV_SEND_INLINE` up to the smaller of 512 bytes and the QP grant. Larger transfers above 16 KiB split 50/50 on a 64-byte boundary across Rail 0 and Rail 1.
  - Multi-peer switch ops (`<= 512 KiB/peer`): shard peers across the two switch HCAs by `(peer_pos + my_pos) & 1` (1 WQE/peer, saturating both PCIe x4 domains without dual-CQ latency tax).
  - Bulk switch ops (`> 512 KiB/peer`): execute the **7-Phase $K_8$ XOR Conflict-Free 1-Factorization Schedule** (`peer_pos = my_pos ^ phase`, `phase = 1..7`) so every switch port has at most 1 sender and 1 receiver at any instant (`0` drops without PFC).

### 1.3 `cudaMalloc` / Device VMM for Weights & KV + Coherent `HOST_NUMA` Direct-MR for RDMA
- **Weights & KV Pools:** Allocate 100% of resident weights and paged KV slabs via `cudaMalloc` / `cuMemCreate(CU_MEM_LOCATION_TYPE_DEVICE)` and stream `.s16p` weight packs via double-buffered `64 MiB` `O_DIRECT` windows with parallel ARM64 SHA-256 verification. Delivers full **`1,524.4 GB/s`** L2-hot and **`240–248 GB/s`** sustained DRAM bandwidth without polluting the Linux Page Cache.
- **RDMA Ring Slab:** Allocate a 3-slot coherent `cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA)` Direct-MR slab (`host_ptr == dev_ptr`) registered across all 4 `ibv_pd` domains (`LOCAL_WRITE | REMOTE_WRITE`). GPU kernels signal a pinned ARM64 CPU proxy (`Cortex-X925` core `8` by default) via `__threadfence_system()` + `st.release.sys.global.u64`; the CPU proxy posts lockless Thread-Domain (`ibv_alloc_td` + `ibv_create_qp_ex`) chained `[RDMA_WRITE(payload), RDMA_WRITE(INLINE 8B seq_flag)]` in one doorbell; GPU consumers poll `ld.acquire.sys.global.u64` (with bounded timeout latch) and read payload via L1-bypassing `__ldcv`.

### 1.4 Intra-Switch 8-Way `OwnerCache` + Replicated `index_k` (`5,200 B / tok / GPU`)
- Stores Sparse-MLA `fp8_ds_mla` (`656 B/tok/layer`: `512 B` FP8 E4M3 `c_kv` + `16 B` `4×FP32` scales + `128 B` BF16 `k_pe`) **only** on island slot `pos == mla_ordinal % 8` (`24 / 8 = 3` owned MLA layers/GPU = `1,968 B/tok/GPU`), while replicating DSA `index_k` (`132 B/tok/layer`: `128 B` FP8 E4M3 + `4 B` FP32 scale $\times 24 = 3,168\text{ B/tok/GPU}$) + `64 B` page alignment = **`5,200 B / tok / GPU`**.
- Fits **`1,049,600` tokens in `5.083 GiB / GPU`** (saving **`13.40 GiB / GPU`** vs unsharded `18,912 B/tok`) and executes `OWNER_GATHER` / `OWNER_SCATTER` in 1 intra-switch hop with **zero cross-island traffic**.

### 1.5 Exact Kimi K3.1 Pro (`DERISKED-v2`) & `DSpark` Numerical Invariants
- **Latent `3584`-D Reduction BEFORE `routed_expert_norm`:** Routed MXFP4 experts operate in `3584`-D latent space (`7168 -> 3584 -> top-16 of 896 experts -> RMSNorm(3584) -> 7168`). Because `RMSNorm` is non-linear, all cross-GPU partial sums of $z_{\text{routed}} \in \mathbb{R}^{M \times 3584}$ **must complete in FP32 before `routed_expert_norm`** and `routed_expert_up_proj`.
- **`num_experts_per_token = 16` + Unbiased `noaux_tc` Renormalization:** Router evaluates `p = sigmoid(h W_gate^T)` in FP32, selects `TopK = 16` on `p + e_score_correction_bias`, then gathers **unbiased** `p_e` and renormalizes $\tilde{w}_e = p_e / (\sum_{j \in \mathcal{E}} p_j + 10^{-20})$.
- **Strict NoPE in MLA & DSA (`mla_use_nope = true`, `index_rope_dim = 0`):** Zero RoPE and zero YaRN scaling in all 93 text layers (`s_mla = 1 / sqrt(192)`). Note that 0-indexed MLA layers are `[3, 7, ..., 87, 91, 92]` — **`L91` and `L92` are back-to-back Sparse-MLA + DSA layers**. DSA `indexer.k_norm` is FP32 **LayerNorm** (mean + variance, weight + bias, $\varepsilon = 10^{-5}$), and Top-2048 ReLU MQA scoring is skipped when causal context length $\le 2,048$.
- **`AttnResidual` snapshots** initialize `B[:, 0] = x_embed`, `p = 0`, `nvb = 1` at layer zero. At layers `12, 24, 36, 48, 60, 72, 84`, compute the pre-attention mixture over `[B[:, 0..nvb-1], p]` before writing the running prefix to `B[:, nvb]`. Increment `nvb` and clear `p` so that the next FFN counts each block exactly once.
- **`SiTU(4.0, 25.0)` Activation:** `[4 * tanh(g/4) * sigmoid(g)] * [25 * tanh(u/25)]`, strictly bounded in `(-100, +100) < 448.0` (`FP8_E4M3_MAX`), preventing MXFP8 activation overflow into `w2` (`down_proj`).
- **KDA Safe Sigmoid Decay (`69` Layers):** Uses bounded per-head, per-key-channel log decay $g_{t,h,d} = -5.0 \cdot \sigma(\exp(A_{\log, h}) \cdot (a_{\text{raw}, t, h, d} + \text{dt\_bias}_{h, d})) \in (-5, 0)$, FP32 `conv1d` (`W = 4`, no bias) + SiLU, L2 head norm ($\varepsilon = 10^{-6}$), FP32 state `S [local_heads, 128, 128]`, and `o_norm * sigmoid(g_proj)`.
- **BF16 `DSpark` Markov + `confidence_head` Tree Speculation:** Taps `AttnResidual` block prefixes at 0-indexed `[75, 79, 83, 87, 91]` -> 16-way sharded `fc [7168, 35840]` -> 5 Qwen3-SWA-2048 GQA layers (`block_size = 7`, `[anchor, 6 × MASK(163839)]`) -> **BF16** `lm_head` + `VanillaMarkov(512)` + `[1, 7680]` `confidence_head` tree expansion (`W <= 32`) with `80 B` inline BlueFlame top-$k$ gather.
- **Lossless BF16 Dense Default (`DERISKED-v2` Preserves 100% MXFP4, Alters 1,048 BF16 Matrices):** Because `DERISKED-v2` modified exclusively BF16 attention/shared/router/dense matrices (`120` clean DWM + `928` orthogonalized BF16 SFT), lossless `BF16` Dense + `MXFP4` Routed is the mandatory default; `--dense-mxfp8` is strictly opt-in and gated on full `DERISKED-v2` quality verification.
- **KDA tree memory** depends on configured slot count and maximum tree width. Each slot requires `26.785 MiB` of committed recurrent and convolution state. The replay log stores FP32 keys, values, log decay and beta plus BF16 raw convolution inputs, totaling `955,512 B` per tree node per rank. With 64 slots and 16 nodes per slot the full-width planning estimate for the recurrent, convolution and replay buffers is `2.585 GiB` per rank. These sizes exclude allocator alignment and workspace.
- **Keep the GPU snapshot cap at 64.** The live budget includes `1.674 GiB` of lossless FP32 recurrent and BF16 convolution state plus about `0.162 GiB` for the DSpark snapshot rings. With 1,049,600 KV tokens mapped, rank 0 had `10.34 GiB` available. Doubling the pool would leave about `8.50 GiB`, causing MLA or DSA VMM growth to fail with `S16_ERR_OOM_UMA_FLOOR`. Dyadic thinning preserves the exact turn tip and coarsens the grid from 8K at 512K to 16K at 1M.

---

## 2. Proven Failures (Anti-Patterns Never to Repeat)

1. **`mmap()` / `cudaHostRegister` for Model Weights or KV Pools:** Triggers a **`3.5× – 5.2×` Tegra SMMU/HMM uncached L2 penalty** (`295–438.6 GB/s` vs `1,524.4 GB/s` on `cudaMalloc`), and buffered file `read()`/`mmap()` fills Linux Page Cache, directly cannibalizing GB10 UMA `MemAvailable` into OOM.
2. **GPU-Initiated NIC MMIO Doorbells Inside Captured CUDA Graphs:** Direct GPU UAR writes to ConnectX-7 inside replayed graphs trigger PCIe/SMMU credit deadlocks and hard GB10 node resets. Always route doorbells through the lockless `HOST_NUMA` + pinned ARM64 CPU proxy.
3. **Hardcoding `IBV_MTU_4096` or Assuming Uniform `rocep1s0f0 == Switch`:** Live `CRS804-4DDQ` bridges and all 64 ConnectX-7 netdevs run **Ethernet MTU `1500`** (`IBV_MTU_1024`), `gid_index = 3`, `traffic_class = 0`. Hardcoding `IBV_MTU_4096` drops every packet `> 1500 B`, and hardcoding `f0 == Switch` misroutes `spark-06, 08, 09, 10`.
4. **Management-LAN / Wi-Fi Control Traffic:** `wlP9s9` management interfaces suffer `~143 ms/hop` latency and `~1.3 s` retransmit stalls. 100% of rank-0 control broadcasts, token syncs, and thermal telemetry must traverse the wired 200GbE ConnectX-7 fabric (2-hop inline RDMA control ring).
5. **7-Lane Asymmetric Bridge Fallback:** Dropping even 1 of the 8 cross-island DAC links creates a `9.38×` bridge hotspot, inflates switch RDMA by `+44%..+113%`, and degrades bulk `AR16` by `27.8%`. Fail closed at startup unless all 32 physical ports / 64 HCAs link at `200000Mb/s Full`.
6. **FP8 Quantization of `DSpark` `lm_head` / `markov_w1/w2`:** Step-1 FP8 argmax perturbations cascade down the 7-step autoregressive Markov recurrence, collapsing mean accepted length from **`3.514` down to `1.9`**. Keep `DSpark` heads in native **BF16**.
7. **Datacenter Blackwell (`sm_100a`) `tcgen05` / TMEM / `> 99 KiB` SMEM Kernels:** `sm_121a` has **no `tcgen05`**, **no TMEM**, and a hard **`101,376 B` (`99.0 KiB`)** opt-in shared-memory ceiling per SM (`< 128 KiB`). Kernels exceeding `101,376 B` fail immediately with `cudaErrorInvalidValue` / `OutOfResources`.
8. **Orphan MLA Prefix Reuse Without KDA Recurrent State or Stripped Turn-2+ `<think>`:** Resuming cached MLA KV pages without restoring the exact matching 69-layer FP32 `ssm_state` + BF16 `conv_state` corrupts hybrid attention outputs; similarly, echoing Turn-2+ XTML history with empty `<|open|>think<|sep|><|close|>think<|sep|>` causes `rt == 0` reasoning collapse and invalidates Radix prefix hashes (mitigated via an in-RAM frontend `<think>` LRU).

---

## 3. Hard Runtime & Operational Guardrails

| Guardrail | Enforced Threshold / Mechanism | Header / Subsystem Anchor |
| :--- | :--- | :--- |
| **UMA Free Memory Floor** | Preserve **`> 10 GiB` `MemAvailable`** on every node (`agree_on_smallest` startup vote; never size scratch from `cudaMemGetInfo() * frac`; `vm.watermark_boost_factor = 0`) | `StartupAgreement::min_avail_ram_bytes`, `s16_init_cfg_t::uma_free_floor_bytes` |
| **GPC Clock Cap & VRM Thermal Pacing** | Lock **`2,200 MHz`** GPC clock (`nvidia-smi -lgc 2200,2200`); closed-loop `acpitz` pacing starts at **`78.0 °C`** and holds prefill chunks at **`>= 81.5 °C`** (`4.0 °C` below `85.5 °C` hardware trip) | `S16_GB10_GPC_CLOCK_CAP_MHZ`, `ThermalPaceState` (`include/s16_ctrl_wire.hpp`) |
| **`spark-00` `24.4 GiB` Root Disk Margin** | `spark-00` has `~24.4 GiB` free on `/` (with `191.07 GiB` pre-staged shard already on `/srv/models`); packer/loader must never stage duplicate temporary copies onto `/` (`< 16 GiB` transient ceiling; support in-place / streaming / peer-hydrated pack loading) | `S16_SPARK00_FREE_ROOT_GUARD_BYTES` (`include/s16_config.h`) |
| **GB10 `io_uring` NVMe Discipline** | `O_DIRECT` (`4 KiB`/`64 KiB` aligned), `IORING_REGISTER_BUFFERS` `<= 1,008 MiB` per `iovec`, `<= 96 MiB` (`768 × 128 KiB` MDTS) in-flight cap, mod-8 SQE batching, `7 ms` APST keepalive (`< 25 ms`) | `S16_PACK_DATA_ALIGN` (`include/s16_pack.h`) |
| **64-Bit Sequence Ring & Fault Latch** | 3-slot `HOST_NUMA` ring with **64-bit** monotonic `seq` counters, bounded `5.0 s` GPU timeout latch (`RingFaultStatus`), and reverse-order `ibv_td` teardown (`qp -> mr -> cq -> parent_pd -> td -> base_pd -> ctx`) | `GpuDirectRingControl` (`include/s16_rdma.hpp`) |
| **0-ULP Canonical Reduction Order** | `AR16` and `RS16` use balanced FP32 trees in switch position order, then add the two island sums. `PAIR_LOCAL` adds sibling ranks. MoE experts accumulate in expert-ID order. | `canonical_tree_sum_f32_16` (`include/s16_rdma.hpp`), `include/s16_cpu_ref.hpp` |
| **Authenticated LAN access** | `cluster_start.sh` binds rank 0 to `0.0.0.0:8199` with `--allow-remote-bind` and `--api-key-env S16_KEY`; workers (`ranks 1..15`) open **zero** HTTP ports | `front/` (`s16-serve`) & `include/s16_fast.h` |
