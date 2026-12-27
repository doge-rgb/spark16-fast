# spark16-fast

[English](README.md) | **简体中文**

在 **16 台 NVIDIA DGX Spark** 上原生运行 **Kimi K3.1 Pro（2.78T 参数，1M 上下文）** + **DSpark**——不依赖 Python、PyTorch、NCCL 或 SGLang。

`spark16-fast` 是一套纯 C++20 与 CUDA（`sm_121a`）编写的裸金属推理引擎，自带 200GbE ConnectX-7 RoCEv2 通信层与原生 HTTP/SSE 服务端（整套产物仅 `15.3 MiB`）。引擎只读加载原始权重，将 1M 上下文 KV 缓存分片到 16 台机器上（单机 `128 GiB` 统一内存最高支持 **64 路并发**），并提供启动开关一键切换满血无损 `BF16` 稠密层（`--bf16-dense`）与 Blackwell Tensor Core 原生 `MXFP8` 块级稠密加速（`--dense-mxfp8`）。

---

## 16 台 DGX Spark 实测对比 SGLang

在同一套 16 台 NVIDIA DGX Spark（`GB10`）集群、双口 200GbE ConnectX-7 RoCEv2 网络与相同的 `2,200 MHz` 锁频策略下，加载同一份 `Kimi-K3.1-Pro-DERISKED-v2`（`85018f0b8b8724ae033e283a58e4562b7b6e2584`）主权重与 `Kimi-K3.1-Pro-DSpark`（`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`）草稿权重（`1,049,600` token 物理 KV 池，CUDA `13.0.88`，驱动 `580.196.07` / `620.73.04`，流式 HTTP 实测）：

- **单流（`C=1`）出字速度**：代码与数学任务在 `--dense-mxfp8` 下纯 Decode 达 **`43.74–47.84 tok/s`**（正文可见输出 **`51.09 tok/s`**），对比 SGLang 同题 `33.00–37.60 tok/s` 及长文均值 `28.15 tok/s` **快 `1.16×–1.70×`**；关闭投机解码的纯单步基线（`W=1`）达 **`19.01 tok/s`**（无损 `--bf16-dense` 为 **`16.20 tok/s`**），对比 SGLang `12.50 tok/s` **快 `1.52× / 1.30×`**。
- **多流并发（`C=4..32`）总吞吐**：4 路与 8 路并发整批吞吐达 **`49.26–51.13 tok/s`** 与 **`60.07–70.50 tok/s`**（SGLang 为 `45.95` 与 `49.89 tok/s`，**快 `1.11×` 与 `1.41×`**）；继续扩展至 **16 路 `105.34 tok/s`**、**32 路 `132.14 tok/s`**（达 SGLang 8 路并发上限的 **`2.65×`**，SGLang 超过 8 路即触发内存溢出）。
- **长文前缀复用、冷启动与内存余量**：`8K` 文档命中缓存换问首字 TTFT 仅 **`372.5 ms`**（SGLang `537.0 ms`，**快 `1.44×`**）；16 机全量冷启动至 `/health` 就绪仅 **`31.0 s`**（SGLang `210–300 s`，**快 `6.8×–9.7×`**），且每台节点保留 **`8.87–10.18 GiB`** 可用内存（SGLang 仅剩 `5.10 GiB`）。当前唯一落后项为首次无缓存长文冷读 Prefill（`8K / 32K` 为 `404.8 / 401.1 tok/s`，SGLang 为 `604.3 / 648.2 tok/s`）。

### 1. 单流（`C=1`）Decode 出字速度

| 单流场景 | 指标 | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang | 加速倍数 (MXFP8 / BF16) |
| --- | --- | ---: | ---: | ---: | ---: |
| 关闭投机单步基线（`W=1`，每步 1 tok） | 纯 Decode, tok/s | **19.01** | 16.20 | 12.50 | **1.52× / 1.30×** |
| Python 代码生成（`512` tok，`W=8`） | 纯 Decode, tok/s | **47.84** | 32.25 | 28.15 | **1.70× / 1.15×** |
| 数学归纳推导（`512` tok，`W=8`） | 纯 Decode, tok/s | **47.83** | — | 28.15 | **1.70×** / — |
| Python 标准库模块与单测（`3,226` tok） | Decode（可见段）, tok/s | **43.74** (**51.09**) | — | 37.60 (46.78) | **1.16×** / — |
| 组合数学推理（`3,873` tok） | Decode（可见段）, tok/s | **37.63** (**46.73**) | — | 33.00 (43.30) | **1.14×** / — |
| 多轮工具调用（2 轮读取与校验） | 纯 Decode, tok/s | **30.31** | — | 26.59 | **1.14×** / — |
| 中文架构问答（`8,192` tok） | Decode（可见段）, tok/s | **20.23** (**23.05**) | — | 16.16 (18.54) | **1.25×** / — |
| 长思考三题均值（3×`1,024` tok，`T=0`） | 均值（单题峰值）, tok/s | **29.09** (**39.15**) | — | 28.15 | **1.03×（峰值 1.39×）** |
| 随机采样三题均值（3×`1,024` tok，`T=1.0, top_p=0.95`） | 均值（单题峰值）, tok/s | **28.96** (**37.78**) | — | — *(仅支持贪婪)* | **与 `W=1` 逐位一致** |

### 2. 多流并发（`C=4 / 8 / 16 / 32`）整批吞吐

| 并发场景 | 指标 | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang | 加速倍数 |
| --- | --- | ---: | ---: | ---: | ---: |
| `C=4`（4 路并发） | 整批 E2E, tok/s | **49.26 – 51.13** | — | 45.95 | **1.07× – 1.11×** |
| `C=8`（8 路并发） | 整批 E2E, tok/s | **60.07 – 70.50** | — | 49.89 | **1.20× – 1.41×** |
| `C=16`（16 路并发） | 整批 E2E, tok/s | **87.36 – 105.34** | 103.20 | — *(>8 内存溢出)* | **2.11×** *(对比 SGLang C=8)* |
| `C=32`（32 路并发） | 整批 E2E, tok/s | **117.95 – 132.14** | — | — *(>8 内存溢出)* | **2.65×** *(对比 SGLang C=8)* |

### 3. 长上下文 TTFT、冷启动与系统占用

| 长上下文 / 系统指标 | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang | 对比结果 |
| --- | ---: | ---: | ---: | ---: |
| `8K` 同文档换问 TTFT（前缀缓存命中）, ms | **372.5** | — | 537.0 | **快 1.44×** |
| `8K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | 20,235 (404.8) | — | **13,554** (**604.3**) | 0.67× |
| `32K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | 81,692 (401.1) | — | **50,552** (**648.2**) | 0.62× |
| 16 机服务冷启动至 `/health` 就绪, s | **31.0** | 31.6 | 210 – 300 | **快 6.8× – 9.7×** |
| 1M KV 池常驻后单节点最低可用内存, GiB | **8.87 – 10.18** | 8.84 | 5.10 | **多留 3.8 – 5.1 GiB** |
| 单集群最大并发请求数（`128 GiB` 统一内存） | **64** | **64** | 8 | **8.0× 并发容量** |
| 持续满载主板供电最高温度, °C | **74.8 – 78.4** | 76.7 | 85.5 *(112K 过热中断)* | **低 7 – 11 °C** |
| 16 机 AllReduce 全归约延迟（`14 KiB` BF16）, µs | **20.52** | **20.52** | 44.34 *(NCCL ~320)* | **快 2.16×** *(较 NCCL 快 15.6×)* |
| 运行时体积与外部依赖 | **15.3 MiB（零 Python）** | **15.3 MiB** | ~18 GiB 容器 | **轻量 >1,100×** |

> **口径说明**：**TTFT** 为客户端发出 HTTP 请求至收到首个非空流式 token 的端到端耗时；**Decode** 为首末 token 之间的纯解码速率 `(completion_tokens - 1) / (t_last - t_first)`，**可见段**为 `</think>` 之后的正文出字速度；**整批 E2E** 为所有并发流总生成 token 数 ÷ 整批墙钟总耗时。

---

## 核心优化与架构设计

1. **64 口 200GbE ConnectX-7 原生 RoCEv2 集合通信（16 机全归约仅 `20.52 µs`）**
   直接通过 `libibverbs` 驱动每台机器的 4 个 200GbE 网口（8 机交换机岛内双口 + 跨岛直连 DAC 双口），用 2 跳与 3 跳拓扑感知归约替代 16 跳 NCCL 环网（`~320 µs`），实测全程零丢包、零重传。
2. **启动脚本一键切换稠密精度（`--bf16-dense` vs. `--dense-mxfp8`）**
   默认支持原样运行满血无损 `BF16` 稠密层 + `MXFP4` 路由专家；开启 `--dense-mxfp8` 后在启动期原地完成 32 元素块级 `MXFP8`（`E4M3 + UE8M0`）稠密层与草稿层量化，不增加常驻显存占用，直接跑满 `sm_121a` `214 TFLOPS` FP8 Tensor Core（4/4 质量门禁全部通过）。
3. **贪婪与随机采样双模式逐位无损投机解码（`W=1 == W=8` SHA-256 一致）**
   将 16 路分片的 5 层 `DSpark` 草稿模型与上下文词组/后缀自动机匹配融合进预热整图（CUDA Graph），无论在 `temperature=0` 还是固定种子的 `temperature=1.0, top_p=0.95` 随机采样下，生成结果均与逐步单 token 解码逐位完全一致。
4. **1M 分片 KV 池、前缀缓存与三套原生 Agent 接口**
   在每个 8 机交换机岛内分片存储 MLA KV 页（每节点仅 `5.20 KB/tok`），配合 KDA 增量日志回放与支持 `cache_salt` 租户隔离的基数树前缀快照；内置服务端原生提供 OpenAI Chat、OpenAI Responses 与 Anthropic Messages 三套接口，支持并行流式工具调用与 JSON Schema 结构化输出。

---

## 快速开始

```bash
# 1. 运行本机单测与模拟器（macOS 或 Linux ARM64 均可，无需 GPU）
make test-all
python3 -m sim.s16sim.cli hindcast

# 2. 在 GB10 节点编译 sm_121a 内核与服务端（需 CUDA 13.0+）
./scripts/bringup_sm121_kernels.sh && make build/s16-serve

# 3. 启动 16 机集群（Rank 0 监听 127.0.0.1:8199；Rank 1..15 不开放任何 HTTP 端口）
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8   # MXFP8 高吞吐模式
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense    # 满血无损 BF16 模式（默认）

# 4. 优雅停止集群
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

也可通过环境变量 `S16_DENSE_PRECISION=mxfp8` 或 `S16_DENSE_PRECISION=bf16` 切换稠密层精度。

| 客户端 | 接口地址 | 协议 |
| --- | --- | --- |
| Claude Code | `http://127.0.0.1:8199` | Anthropic `/v1/messages`、`/v1/messages/count_tokens` |
| OpenCode / OpenAI SDK | `http://127.0.0.1:8199/v1` | OpenAI `/v1/chat/completions`、`/v1/models` |
| Codex | `http://127.0.0.1:8199/v1` | OpenAI `/v1/responses`（`wire_api = "responses"`） |

---

## 文档导航

[Roofline 与实测分解](docs/roofline-and-targets.md) · [系统架构](docs/architecture.md) · [Kimi K3.1 数学规范](docs/kimi-k31-math.md) · [RoCEv2 集合通信](docs/k2k8-roce-collectives.md) · [无损投机解码](docs/speculative-tree-dspark.md) · [集群运维手册](docs/running-spark16.md) · [验收指南](docs/parity-and-qualification.md) · [实证经验总结](docs/proven-ops-lessons.md)
