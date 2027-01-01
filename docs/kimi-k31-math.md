# Kimi K3.1 Pro (`DERISKED-v2`) Mathematical & Bit-Level Specification

This document records the exact mathematical equations, tensor shapes, quantization bit layouts, and wire grammars implemented in [`../include/s16_config.h`](../include/s16_config.h), [`../include/s16_types.hpp`](../include/s16_types.hpp), [`../include/s16_cpu_ref.hpp`](../include/s16_cpu_ref.hpp), `kernels/*.cu`, and `front/` for **`Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2`** (`85018f0b8b8724ae033e283a58e4562b7b6e2584`).

---

## 1. Structural Accounting & Why Lossless BF16 Dense Is Mandatory

- **Total Parameters:** `2,780,095,495,552` (`2.780 T`) across `96` SafeTensors shards (`1,561,217,377,280 B` = `1,454.068 GiB`, `497,340` tensors).
- **Active GEMM Parameters / Token:** `104,352,612,352` (`104.35 B` = `55.732 B` BF16 dense/shared/head + `48.621 B` MXFP4 top-16 routed = `208.71 GFLOPs/tok`).
- **`DERISKED-v2` Precision Boundary:** `Blackfrost-Research` applied clean DWM (`120` BF16 matrices across `L24..L83`) and orthogonalized BF16 SFT (`928` BF16 matrices) — modifying **`1,048` BF16 tensors** while altering **`0` MXFP4 packed weight or UE8M0 scale bytes**. Consequently, **Lossless `BF16` Dense + `MXFP4` Routed** is the strict default in `spark16-fast`; `--dense-mxfp8` is an explicit opt-in lossy mode requiring full 4/4 quality-gate verification.

### 1.1 Exact 93-Layer Hybrid Schedule (`0`-Indexed `L = 0 .. 92`)

```mermaid
flowchart LR
    Embed["embed_tokens [163840, 7168] BF16"]
    L0["L0: KDA (#1/69) + Dense SiTU MLP (I=33792) [Writes B[:,0]]"]
    Blocks["L1..L90: 22x [3x KDA + 1x Sparse-MLA/DSA] + Latent MoE (896 top-16 + 2 shared) [Snapshots @ L12,24,36,48,60,72,84]"]
    L91["L91: Sparse-MLA + NoPE DSA (#23/24) + Latent MoE"]
    L92["L92: Sparse-MLA + NoPE DSA (#24/24, Back-to-Back!) + Latent MoE"]
    Head["output_attn_res (R=9) -> model.norm -> lm_head [163840, 7168]"]

    Embed --> L0 --> Blocks --> L91 --> L92 --> Head
```

- **24 Sparse-MLA + Strict-NoPE DSA Layers:** `L in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92}` (`(L % 4 == 3) || (L == 92)` — note **`L91` and `L92` are consecutive Sparse-MLA layers**).
- **69 KDA (Kimi Delta Attention) Layers:** `{0 .. 90} \ {3, 7, ..., 87}`.
- **FFN Schedule:** `L0` uses a Dense SiTU MLP (`I = 33,792`); `L1..L92` (`92` layers) use Latent MXFP4 MoE (`896` routed experts in `3584`-D latent space, `top_k = 16`, `I_moe = 3,072`, plus `2` shared BF16 experts in `7168`-D space, `I_sh = 6,144`).

---

## 2. Attention Residual Stream (`AttnResidual`, `block = 12`, `NB = 8`, `187` Sites)

Let $H = 7168$, $\varepsilon = 10^{-5}$, and $N_B = \lceil 93 / 12 \rceil = 8$. Across $T$ tokens, the residual stream maintains running prefix $p \in \mathbb{R}^{T \times H}$, frozen snapshot bank $B \in \mathbb{R}^{T \times 8 \times H}$, and valid snapshot count $\text{nvb} \in \{1, \dots, 8\}$:

1. **`L = 0` Pre-Attention Initialization:**
   $$B_{:, 0, :} \leftarrow x_0, \qquad p \leftarrow 0, \qquad \text{nvb} \leftarrow 1, \qquad h_{\text{in}}^{(0,\text{attn})} = \text{RMSNorm}(x_0;\; w_{\text{in\_ln}}^{(0)})$$
2. **General Aggregation at All Subsequent `186` Sites (`L >= 0` Pre-FFN, `L >= 1` Pre-Attn, and Final Output):**
   Fold previous sublayer output $y_{\text{prev}}$ into the running prefix: $p \leftarrow p + y_{\text{prev}}$. Form $R = \text{nvb} + 1$ candidate vectors $V_{t, 0..\text{nvb}-1} = B_{t, 0..\text{nvb}-1, :}$ and $V_{t, \text{nvb}} = p_t$. With precomputed FP32 scorer $c = \text{float}(w_{\text{res\_norm}}) \odot \text{float}(w_{\text{res\_proj}}) \in \mathbb{R}^H$:
   $$s_{t, r} = \frac{\langle \text{float}(V_{t, r}),\, c \rangle}{\sqrt{\frac{1}{H}\sum_{i=0}^{H-1}\text{float}(V_{t, r, i})^2 + 10^{-5}}}, \qquad \alpha_{t, r} = \frac{\exp(s_{t, r} - \max_k s_{t, k})}{\sum_{j=0}^{\text{nvb}}\exp(s_{t, j} - \max_k s_{t, k})}$$
   $$m_t = \text{bf16}\!\left(\sum_{r=0}^{\text{nvb}} \alpha_{t, r}\,\text{float}(V_{t, r})\right), \qquad h_{\text{in}, t} = \text{RMSNorm}(m_t;\; w_{\text{sublayer\_ln}})$$

> [!IMPORTANT]
> **Mix-Before-Snapshot Invariant:** At block boundaries `L in {12, 24, 36, 48, 60, 72, 84}` **pre-attention only**, compute $m_t$ using current `nvb` **first**, and **only afterwards** write the un-mixed running prefix into the bank ($B_{:, \text{nvb}, :} \leftarrow p$, $\text{nvb} \leftarrow \text{nvb} + 1$). Clear $p$ after every write, including at layer zero. The first FFN in each block mixes the bank with the attention output alone. Carrying the old prefix into the new block counts the snapshot twice. `DSpark` taps capture the un-mixed block prefix $p$ before any reset after layers `[75, 79, 83, 87, 91]`.

---

## 3. `SiTU(4.0, 25.0)` SoftCap-GLU Activation

Used across `L0` Dense MLP, all `92` `shared_experts`, and all `92 × 896` routed experts ($\beta = 4.0$, $\beta_{\text{lin}} = 25.0$):
$$\text{SiTU}(g, u) = \left[4.0 \cdot \tanh\!\left(\frac{g}{4.0}\right) \cdot \frac{1}{1 + e^{-g}}\right] \cdot \left[25.0 \cdot \tanh\!\left(\frac{u}{25.0}\right)\right] \in (-100.0, +100.0)$$
Because $|\text{SiTU}(g, u)| < 100.0 < 448.0$ (`fp8_e4m3_t::kMaxFinite`), dynamic block-32 MXFP8 quantization into `w2` (`down_proj`) never overflows or clips.

---

## 4. 69-Layer KDA (Kimi Delta Attention) & Delta-Log Tree Commit

Dimensions: $H = 7168$, $N_h = 96$ heads (`6` local heads/GPU at `TP = 16`), $D = 128$, $P = 12288$, causal short-conv kernel $W_{\text{conv}} = 4$.

1. **Bias-Free Projections & Rank-128 Forget Bottleneck:**
   $$q_{\text{raw}} = h_{\text{in}} W_q^\top,\; k_{\text{raw}} = h_{\text{in}} W_k^\top,\; v_{\text{raw}} = h_{\text{in}} W_v^\top,\; g_{\text{out}} = h_{\text{in}} W_g^\top \in \mathbb{R}^{T \times 12288}$$
   $$b_{\text{raw}} = h_{\text{in}} W_b^\top \in \mathbb{R}^{T \times 96}, \qquad a_{\text{raw}} = (h_{\text{in}} W_{f\_a}^\top) W_{f\_b}^\top \in \mathbb{R}^{T \times 12288} \quad (W_{f\_a} \in \mathbb{R}^{128 \times 7168})$$
2. **FP32 Causal Depthwise `conv1d(W = 4)` + SiLU & Per-Head $L_2$ Norm:**
   $$u_t^{(x)}[c] = \sum_{m=0}^{3} w_{\text{conv}}^{(x)}[c, 0, m]\, x_{\text{raw},\, t - 3 + m}[c], \qquad x_t[c] = u_t^{(x)}[c]\,\sigma(u_t^{(x)}[c]) \quad (x \in \{q, k, v\})$$
   $$\hat{q}_{t, h} = \frac{q_{t, h}}{\sqrt{\|q_{t, h}\|_2^2 + 10^{-6}}}, \qquad \hat{k}_{t, h} = \frac{k_{t, h}}{\sqrt{\|k_{t, h}\|_2^2 + 10^{-6}}}, \qquad s_{\text{kda}} = \frac{1}{\sqrt{128}}$$
3. **Bounded Sigmoid Log-Decay Gate (`kda_safe_gate`, $L_{\text{gate}} = -5.0$):**
   $$g_{t, h, d} = -5.0 \cdot \sigma\!\left(\exp(A_{\log, h}) \cdot (a_{\text{raw}, t, h, d} + \text{dt\_bias}_{h, d})\right) \in (-5.0, 0.0), \qquad \beta_{t, h} = \sigma(b_{\text{raw}, t, h}) \in (0, 1)$$
4. **FP32 Rank-1 Recurrent Step (`S in R^{128 x 128}`) & Tree Traversal:**
   For node $i$ with parent $p(i)$ ($S_{-1, h} = S_{\text{committed}, h}$):
   $$\tilde{S}_{i, h}[v, d] = S_{p(i), h}[v, d]\,\exp(g_{i, h, d}), \qquad \delta_{i, h} = \beta_{i, h}\left(v_{i, h} - \tilde{S}_{i, h}\hat{k}_{i, h}\right)$$
   $$S_{i, h} = \tilde{S}_{i, h} + \delta_{i, h}\hat{k}_{i, h}^\top, \qquad o_{i, h} = S_{i, h}(s_{\text{kda}}\hat{q}_{i, h})$$
   - **Tree verification and commit** use one warp per state row. The warp keeps the initial row in registers and replays the ancestor path on a fork. Each verification row records FP32 $(\hat{k}, v, g, \beta)$ and BF16 raw convolution inputs across all 69 layers and six local heads, totaling `955,512 B/row`. Commit applies the selected root-to-leaf path to the persistent recurrent and convolution states.
   - **Linear prefill** loads each state row once, applies the recurrence in registers across all prompt positions in the batch, and writes the final state once.
5. **Chunkwise Parallel WY Prefill Reference (`B_T = 64`, `B_C = 16`)**
   With base-2 log-decay prefix sum $\Gamma_{i, d} = \frac{1}{\ln 2}\sum_{\tau=0}^{i} g_{\tau, h, d} \in \mathbb{R}^{64 \times 128}$, strictly lower-triangular $A_{i, j} = \beta_{i, h}\sum_d \hat{k}_{i, d}\hat{k}_{j, d} 2^{\Gamma_{i, d} - \Gamma_{j, d}}$ ($i > j$), causal $(A_{qk})_{i, j} = s_{\text{kda}}\sum_d \hat{q}_{i, d}\hat{k}_{j, d} 2^{\Gamma_{i, d} - \Gamma_{j, d}}$ ($i \ge j$), and $4 \times (16 \times 16)$ block forward-substituted $T_{\text{wy}} = (I_{64} + A)^{-1}$:
   $$U = T_{\text{wy}}(\text{diag}(\beta) V), \quad W = T_{\text{wy}}(\text{diag}(\beta)(\hat{K} \odot 2^\Gamma)), \quad V_{\text{new}} = U - W(S^{(c)})^\top$$
   $$O^{(c)} = s_{\text{kda}}(\hat{Q} \odot 2^\Gamma)(S^{(c)})^\top + A_{qk} V_{\text{new}}, \qquad S^{(c+1)} = S^{(c)} \odot (\mathbf{1}_{128}(2^{\Gamma_{63,:}})^\top) + V_{\text{new}}^\top(\hat{K} \odot 2^{\mathbf{1}_{64}\Gamma_{63,:}^\top - \Gamma})$$
   Followed by gated head norm $\tilde{o}_{t, h} = \text{RMSNorm}_{128}(o_{t, h}; w_{\text{onorm}}) \odot \sigma(g_{\text{out}, t, h})$ and $y_{\text{attn}, t} = \tilde{o}_t W_o^\top$.

   The optimized single-slot kernel applies these equations four times per page with a local prefix sum for each 16-token block. It prepares the triangular solves in parallel and passes the updated state from one block to the next. The products use three TF32 Tensor Core operations per FP32 product tile. Each input splits into a rounded high part and a rounded residual. The products include high × high and both cross terms. The low × low term is omitted. State and accumulators stay in FP32. Compare readout and checkpoints with a tolerance against the register scan. Packed slots and unaligned checkpoints use the register scan directly.

---

## 5. 24-Layer Strict-NoPE Sparse-MLA + DSA Indexer

- **Strict NoPE (`mla_use_nope = 1`, `dsa_index_rope_dim = 0`):** **Zero RoPE and zero YaRN scaling** exist anywhere in the 93 text layers. The 64-D `q_pe`/`k_pe` slices are unrotated MQA channels, and $s_{\text{mla}} = 1 / \sqrt{192}$.
- **Latent Compression & Matrix Absorption:**
  $$c_q = \text{RMSNorm}_{1536}(h_{\text{in}} W_{q\_a}^\top), \quad [q_{\text{nope}} \mid q_{\text{pe}}] = \text{reshape}_{[T, 96, 128+64]}(c_q W_{q\_b}^\top)$$
  $$[c_{kv}^{\text{raw}} \mid k_{\text{pe}}] = h_{\text{in}} W_{kv\_a}^\top \in \mathbb{R}^{T \times (512+64)}, \quad c_{kv} = \text{RMSNorm}_{512}(c_{kv}^{\text{raw}})$$
  Stored in `OwnerCache` (`island_pos == mla_ordinal % 8`) as `656 B` `MlaFp8TokenEntry` (`512 B` FP8 E4M3 `c_kv` + `16 B` `4×FP32` scales + `128 B` BF16 `k_pe`). Absorbed query: $q_{\text{abs}, t, h} = [q_{\text{nope}, t, h} W_{kc, h} \mid q_{\text{pe}, t, h}] \in \mathbb{R}^{576}$.
- **Strict-NoPE DSA Indexer (`TopK = 2,048`):**
  - Queries: $q^{\text{idx}} = \text{reshape}_{[T, 32, 128]}(c_q W_{q\_b}^{\text{idx}\top})$ (quantized per-128 to FP8 E4M3).
  - Keys: $k^{\text{idx}}_t = \text{LayerNorm}_{128}^{\text{FP32}}(h_{\text{in}, t} W_k^{\text{idx}\top};\; \gamma, \beta, \varepsilon = 10^{-5})$ (**mean + variance, weight + bias**), stored replicated on all 16 GPUs as `132 B` `DsaIndexKTokenEntry` (`128 B` FP8 E4M3 + `4 B` FP32 scale).
  - The 32 head weights are $w^{\text{idx}}_t = (h_{\text{in}, t} W_{\text{weights}}^{\text{idx}\top}) / \sqrt{128 \cdot 32} \in \mathbb{R}^{32}$.
  - Four radix passes select the cutoff using all 32 score bits. Earlier token positions win exact ties.
  - If causal length $L_t \le 2048$, scan is bypassed ($\mathcal{I}_t = \{0, \dots, t\}$). Else:
    $$\mathcal{I}_t = \text{TopK}_{0 \le s \le t}\!\left(\sum_{m=0}^{31} w^{\text{idx}}_{t, m}\max\!\left(0,\, \langle \hat{q}^{\text{idx}}_{t, m}, \hat{k}^{\text{idx}}_s \rangle\right),\; K = 2048\right)$$
- **Readout & Sigmoid Output Gate:** Softmax attention over $s \in \mathcal{I}_t$, V up-projection $W_{vc, h}$, full-rank gate $\odot \sigma(h_{\text{in}, t} W_g^\top)$, and output projection $W_o^\top$ (`ar16_bf16`).

---

## 6. 92-Layer Latent MoE (`top_k = 16`) & OCP MXFP4 / `SfAtom32x4` Encoding

1. **Unbiased `noaux_tc` Top-16 Router (FP32):**
   $$p_{t, e} = \sigma\!\left(\langle \text{float}(h_{\text{in}, t}), \text{float}(W_{\text{gate}, e}) \rangle\right), \qquad \mathcal{E}_t = \text{TopK}_{e \in 0..895}(p_{t, e} + b_{\text{corr}, e},\; k = 16)$$
   $$\tilde{w}_{t, e} = \frac{p_{t, e}}{\sum_{j \in \mathcal{E}_t} p_{t, j} + 10^{-20}} \quad (\text{gather UNBIASED } p_{t, e} \text{ before renormalizing!})$$
2. **Latent `3584`-D Reduction BEFORE `routed_expert_norm`:**
   $$z_{\text{in}, t} = h_{\text{in}, t} W_{\text{down}}^\top \in \mathbb{R}^{3584}, \qquad z_{\text{routed}, t} = \sum_{e \in \mathcal{E}_t} \tilde{w}_{t, e}\left[\text{SiTU}(z_{\text{in}, t} W_{1, e}^\top,\; z_{\text{in}, t} W_{3, e}^\top) W_{2, e}^\top\right] \in \mathbb{R}^{3584}$$
   The GPU combines local contributions in ascending expert ID order. Ranks complete the [island-ordered FP32 reduction](k2k8-roce-collectives.md) before applying the nonlinear `RMSNorm(3584)`.
   $$y_{\text{ffn}, t} = \text{RMSNorm}_{3584}(z_{\text{routed}, t};\; w_{\text{routed\_norm}}) W_{\text{up}}^\top + \text{SiTU}(h_{\text{in}, t} W_{\text{sh\_gate}}^\top,\; h_{\text{in}, t} W_{\text{sh\_up}}^\top) W_{\text{sh\_down}}^\top$$
3. **OCP MXFP4 (`E2M1x2` + `UE8M0` Block-32) & `SfAtom32x4`:**
   - Low nibble `b & 0xF` = column `2j`, high nibble `b >> 4` = column `2j + 1`; 16-entry signed LUT `{±0.0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0}` multiplied by $2^{\text{int}(s) - 127}$ (`0xFF` = NaN).
   - Dynamic activations quantize per 32 elements via `ue8m0_t::ceil_pow2(amax / 448.0f)` (`cvt.rp.ue8m0x2.f32`) + saturating RNE `fp8_e4m3_t`.
   - Scales pre-swizzle into `512 B` `SfAtom32x4` tiles (`offset = (lane32 * 16) + (r_grp4 * 4) + k4`) and compress losslessly via `HybridScaleMode` (`1-bit` when exponent span $\le 1$, `2-bit` when span $\le 3$) and 32-bit `InlineW2ScaleDesc`.

---

### MoE tile selection on GB10

EP1/TP16 gives each rank all 896 experts with 192 channels each. W13
has six 32-channel tasks per expert. W2 stores six scales per row in
K order and uses 28 tasks of 128 columns with 16, 32 or 64 rows per CTA.
All six K32 blocks accumulate in FP32 in order before weighting and BF16
conversion. The combine visits all 16 router slots in ascending order.

At EP2/TP8 each rank handles 384 intermediate channels per expert. Each
W13 CTA computes a complete 32-channel SiTU quantization group, giving
12 tasks per active expert. The aligned W2 kernels accumulate all 12 K32
blocks in ascending order in FP32. They apply the routing weight once,
then round to BF16 at the original token and top-k slot.

The default policy chooses the W2 tile from the total batch size and
the local CSR count for each expert. Task counts assume 3,584 output
columns. A task processes successive row tiles of the same expert.

| Batch rows | Rows routed to expert | W2 rows × columns per CTA | Tasks per expert |
| --- | --- | --- | ---: |
| 1–16 | 1–16 | 16 × 128 | 28 |
| 17–63 | Any active expert | 32 × 64 | 56 |
| 64 or more | 1–32 | 32 × 64 | 56 |
| 64 or more | 33 or more | 64 × 128 | 28 |

Set `S16_MOE_TILE_POLICY=auto` (default), `narrow` or `wide` in each rank's
environment before startup to compare paths. The override applies only to
eligible shapes. Run `build/test_direct_gpu_parity --moe-only` or
`build/test_cuda_sm121_gpu_parity --moe-only` to check all four EP layouts.
Each K192 and K384 test compares every column with a CPU reference using two
large cancelling terms and a small final term to detect reassociation.
The EP8/TP2, split-range EP2/TP8 and EP1/TP16 sweeps report 24 timed calls per policy with identical CSR and
work queues. Each call covers counter reset, W13, W2 and combine. CUDA
events measure GPU time. Direct events time the interval between completed
submissions on the host.

## 7. XTML Wire Grammar (`tiktoken.model`, `163,840` Vocab) & `MoonViT3d`

- **Special Token IDs:** `[BOS] = 163584`, `<|end_of_msg|> = 163586` (primary EOS), `<|open|> = 163587`, `<|close|> = 163588`, `<|sep|> = 163589`, `<|media_begin|>..<|media_pad|> = 163602..163605`, `PAD/MASK = 163839`.
- **XTML Framing Rules (`front/src/s16_xtml.cpp`):**
  - Tag syntax: `<|open|>{tag}[ k="escaped_v"]<|sep|>{raw_body}<|close|>{tag}<|sep|>`. Attribute values escape only `& -> &amp;` and `" -> &quot;`.
  - Tool declarations sort JSONSchema keys deterministically; `thinking_effort` normalizes to `low | medium | high | max`; tool calls use 1-based `index="1..N"`; tool arguments serialize `type="string"` as **raw unquoted text** and all non-string types (`number`, `boolean`, `array`, `object`, `null`) as **JSON literals**.
  - Generation prompt stub (`3` tokens subtracted from reported `prompt_tokens`) and SHA-256 `<think>` LRU re-attachment on Turn 2+ preserve both reasoning quality and `HybridRadixPrefixCache` block hashes.
- **`MoonViT3d` + `PatchMergerMLPV2` (Shards `00095..00096`):** Bias-free `Conv2d(3, 1024, k=14, s=14)` + bicubic `[64, 64, 1024]` 2D & `T<=4` temporal pos emb $\to$ 27-layer ViT with **expanded QKV width `1536`** (`12 × 128 != 1024`: `wqkv [4608, 1024]`, `wo [1024, 1536]`, 2D axial RoPE $\theta = 10000$) $\to$ $2 \times 2$ spatial merge (`4096 -> 4096 -> GELU -> 7168 -> RMSNorm(7168)`), scattered into `<|media_pad|>` (`163605`) spans.
