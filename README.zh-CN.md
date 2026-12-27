# spark16-fast

原生 C++20 / CUDA `sm_121a` / `libibverbs` RoCEv2 16 机 NVIDIA DGX Spark（`GB10`）推理引擎，直接加载 **Kimi K3.1 Pro（2.78T，1M 上下文）** 与 **DSpark** 原始权重——零 Python 运行时、零 PyTorch、零 SGLang 容器依赖。

[English](README.md) · **中文说明** · [Roofline 与架构推导](docs/roofline-and-targets.md)

---

### 1. 16 机 DGX Spark 实测多维对比（`Kimi-K3.1-Pro-DERISKED-v2` + `DSpark`）

在同一套 16 台 `GB10`（`sm_121a`，`2,200 MHz` 锁频，双口 200GbE ConnectX-7 $K_2 \square K_8$ RoCEv2，CUDA `13.0.88`，驱动 `580.196.07` / `620.73.04`）与同一份目标权重（`85018f0b8b8724ae033e283a58e4562b7b6e2584`）及 `DSpark` 草稿权重（`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`，`EP=8, MoE-TP=2`，`1,049,600` token `OwnerCache` KV 池；`--dense-mxfp8` 结合无损 `--bf16-dense` A/B 对照）下的 HTTP 流式实测对比（[详细推导](docs/roofline-and-targets.md)）：

| 对比维度 / 负载 | `spark16-fast` | SGLang (`R6v5` / `R6v4` / `R6v2` / `R3`) | `spark16-fast` 相对表现 |
| :--- | ---: | ---: | ---: |
| 16 机全量冷启动就绪耗时（`1.45 TiB` 权重）, s | **31.0 – 31.6** | 210 – 300 | **快 6.6× – 9.7×** |
| 运行时体积与宿主依赖 | **15.3 MiB（零 Python）** | ~18 GiB 容器镜像 | **轻量 >1,100×** |
| 1M KV 池常驻后最低节点剩余 UMA 内存, GiB | **8.87 – 10.18** | 5.10 | **+3.77 – 5.08 GiB (2.0×)** |
| 单集群最大并发槽位数（`128 GiB` UMA） | **64** | 8 *(>8 触发 KDA 状态 OOM)* | **8.0× 并发容量** |
| 16 机 `AR16` 全归约延迟（`14 KiB` BF16）, µs | **20.52** *(p99 26.26)* | 44.34 *(NCCL ~320)* | **快 2.16×** *(较 NCCL 快 15.6×)* |
| 交换机内 1 跳 `PAIR_AG16` / `OwnerCache`, µs | **8.36 / 13.46** | 13.87 / ~28.0 | **快 1.66× / 2.08×** |
| 窄 `M` 稠密 GEMM / 分组 `MXFP8 × MXFP4` MoE, GB/s | **196–257 / 236–242** | 140–184 / 215–240 | **1.25–1.40× / 1.05×** |
| 持续满载 VRM `acpitz` 峰值温度, °C | **74.8 – 78.4** *(零过热中断)* | 85.5 *(112K 触发过热保护)* | **低 7.1 – 10.7 °C** |
| `C=1` 无投机单步解码（`W=1`）, tok/s | **19.01** *(BF16: **16.20**)* | 12.50 | **快 1.52×** *(BF16: **1.30×**)* |
| `C=1` 代码 / 数学单流投机解码（`W=8`）, tok/s | **43.74 – 47.84** *(可见段 **51.09**；BF16: **32.25**)* | 33.00 – 37.60 *(R6v4 均值 28.15)* | **快 1.16× – 1.70×** |
| `C=1` 四项质量用例（数学 / 代码 / 工具 / 中文）, tok/s | **37.63 / 43.74 / 30.31 / 20.23** | 33.00 / 37.60 / 26.59 / 16.16 | **1.14× / 1.16× / 1.14× / 1.25×** |
| `C=1` `1,024`-tok 贪婪 / 随机采样（`T=1.0, p=0.95`）, tok/s | **29.09 (峰值 39.15) / 28.96 (峰值 37.78)** | 28.15 / — *(仅支持贪婪)* | **1.03–1.39× + 随机投机无损** |
| `C=4` / `C=8` 同并发聚合解码吞吐, tok/s | **49.26 – 51.13 / 60.07 – 70.50** | 45.95 / 49.89 | **快 1.07–1.11× / 1.20–1.41×** |
| `C=16` / `C=32` 高并发聚合解码吞吐, tok/s | **87.36 – 105.34 / 117.95 – 132.14** | — *(上限 C=8: 49.89)* | **较 SGLang 峰值高 2.11× – 2.65×** |
| `8K` 换问前缀缓存复用首字延迟 TTFT, ms | **372.5** | 537.0 | **快 1.44×** |
| `8K` / `32K` 冷启动预填充速度（`EP=8, MoE-TP=2`）, tok/s | 404.8 / 401.1 | **604.3 / 648.2** | 0.67× / 0.62× |
| 投机解码输出一致性（`T=0` 贪婪 & `T=1.0` 随机） | **SHA-256 逐位一致 (`W=1 == W=8`)** | 仅支持贪婪 `DSpark8` | **随机采样严格无损** |
| 原生 HTTP/SSE 协议（`Chat` / `Messages` / `Responses`） | **3 套原生 C++20 接口** | 1 套 (`/v1/chat/completions`) | **原生直连 Claude / Codex** |

### 2. 核心特性

- **纯原生 C++20 + `sm_121a` PTX 引擎：** `O_RDONLY` 只读直载 `part16` SafeTensors 或 `.s16p` 权重包（零磁盘改动），支持 `--bf16-dense` 无损稠密与 `--dense-mxfp8` 原生 `214 TFLOPS` 块级 `E4M3+UE8M0` 稠密原地量化一键切换，`OwnerCache` 分片 MLA+DSA KV（每节点仅 `5.20 KB/tok`），69 层 FP32 KDA Delta-Log 树状态提交，以及支持 `cache_salt` 租户隔离的 KV+KDA 联合基数树前缀缓存。
- **数学严格无损的 `Tree-DSpark` + `SAM` + `PLD` 投机树：** 16 路分片 5 层 Qwen3-SWA 草稿模型 + 4 路 `VanillaMarkov(512)` 与边际存活率自适应分桶（`WholePassGraph` `{1, 4, 6, 8, 10, 12}` 全预热图），在贪婪与随机采样下均与 `W=1` 逐位一致。
- **原生三协议 Agent 工具调用服务（`s16-serve`）：** 内置 `/v1/chat/completions`、`/v1/messages`（含 `count_tokens`）与 `/v1/responses`，支持 45+ 复杂工具、单轮并行多工具流式增量输出、对话中段 `role: "system"` 与 `tool_reference` 回放，以及 `</think>` 后延迟激活的 `163,584` 全词表 JSON Schema 状态机强约束。

### 3. 快速开始

```bash
# 本机单测与硅上标定模拟器（macOS / Linux ARM64，无需 GPU）
make test-all
python3 -m sim.s16sim.cli hindcast

# 在 GB10 节点编译 sm_121a 内核与推理服务（CUDA 13.0+）
./scripts/bringup_sm121_kernels.sh && make build/s16-serve

# 启动 16 机集群 —— 一键切换无损 BF16 (--bf16-dense) 或块级 MXFP8 稠密加速 (--dense-mxfp8)
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8

# 优雅停止集群
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

### 4. 文档索引

[Roofline 与性能目标分解](docs/roofline-and-targets.md) · [系统与内核架构](docs/architecture.md) · [Kimi K3.1 数学规范](docs/kimi-k31-math.md) · [$K_2 \square K_8$ RoCEv2 集合通信](docs/k2k8-roce-collectives.md) · [`Tree-DSpark` 无损投机解码](docs/speculative-tree-dspark.md) · [集群运维手册](docs/running-spark16.md) · [对齐与实机验收指南](docs/parity-and-qualification.md) · [实证经验台账](docs/proven-ops-lessons.md)
