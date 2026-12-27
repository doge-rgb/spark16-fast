# spark16-fast

[English](README.md) | **简体中文**

在 **16 台 NVIDIA DGX Spark** 上原生运行 **Kimi K3.1 Pro（2.78T MoE，1M 上下文）** + **DSpark**——不依赖 Python、PyTorch、NCCL 或 SGLang。

`spark16-fast` 是一套纯 C++20 与 CUDA（`sm_121a`）编写的裸金属推理引擎，自带 64 口 200GbE ConnectX-7 RoCEv2 通信层与原生 HTTP/SSE 服务端（整套二进制仅 `15.3 MiB`）。引擎只读打开原始 safetensors 权重，将 1M 上下文 KV 缓存分片到 16 台机器上（单机 `128 GiB` 统一内存最高支持 **64 路并发**），并原生提供三套 Agent 接口（`/v1/chat/completions`、`/v1/messages`、`/v1/responses`）。

---

## 16 台 DGX Spark 端到端（E2E）实测对比 SGLang

在同一套 16 台 NVIDIA DGX Spark（`GB10`）集群、双口 200GbE ConnectX-7 RoCEv2 网络与相同的 `2,200 MHz` 锁频策略下，只读加载同一份 `Kimi-K3.1-Pro-DERISKED-v2`（`85018f0b8b8724ae033e283a58e4562b7b6e2584`）主权重与 `Kimi-K3.1-Pro-DSpark`（`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`）草稿权重（`1,049,600` token 物理 KV 池，CUDA `13.0.88`，驱动 `580.196.07` / `620.73.04`，客户端流式 HTTP 实测）：

- **单流（`C=1`）E2E 出字速度与首字 TTFT**：单流 E2E **未达到** SGLang 的 `2×` 目标——在全部官方单流测试中整体处于 **`0.89× – 1.25×`** 区间。其中 `chinese_qa`（**`20.20` vs `16.14 tok/s`，`1.25×`**）、`deep_math_proof`（**`38.20` vs `32.60 tok/s`，`1.17×`**）、`python_codegen`（**`43.09` vs `37.31 tok/s`，`1.15×`**）、`math_reasoning`（**`37.34` vs `32.76 tok/s`，`1.14×`**）领先；长思考三题 E2E 均值基本持平（**`28.53` vs `28.05 tok/s`，`1.02×`**）；而 `long_code_1k`（`22.56` vs **`25.48 tok/s`**，`0.89×`）、`structured_json_spec`（`24.82` vs **`26.06 tok/s`**，`0.95×`）、`multi_turn_tools` 末轮（`21.51` vs **`23.78 tok/s`**，`0.90×`）以及无缓存短输入首字 TTFT（`637–1,039 ms` vs **`408–826 ms`**）慢于 SGLang。关闭投机解码的单步基线（`W=1`）下，`MXFP8` 为 **`18.80 tok/s` E2E（`19.01` Decode）**、无损 `BF16` 为 **`16.20 tok/s` Decode**，对比 SGLang `12.50 tok/s` 为 **`1.52× / 1.30×`**。
- **多流并发（`C=4..32`）整批 E2E 吞吐**：`C=4` 整批 E2E 为 **`49.26 tok/s`**（对比 `45.95`，**`1.07×`**），`C=8` 为 **`60.07 tok/s`**（对比 `49.89`，**`1.20×`**，但中位 TTFT `2,772.8 ms` 慢于 SGLang 的 **`1,543.2 ms`**）；继续扩展至 **`C=16` 达 `87.36 tok/s`（无损 `BF16` 短批实测 `103.20 tok/s`）**、**`C=32` 达 `117.95 tok/s`**（为 SGLang 8 路并发上限的 **`2.36×`**，SGLang 超过 8 路即内存溢出）。
- **长文 TTFT、冷启动与系统余量**：16 机全量冷启动至 `/health` 就绪仅 **`31.0 s`**（SGLang `210–300 s`，**快 `6.8×–9.7×`**），单节点保留 **`8.87–10.18 GiB`** 可用统一内存（SGLang 仅剩 `5.10 GiB`），满载供电温度低 `7–11 °C`。`8K` 同文档换问前缀命中 TTFT 降至 **`372.5 ms`**（SGLang `537.0 ms`，**快 `1.44×`**）；但首次无缓存长文冷读 Prefill（`8K / 32K` 为 `404.8 / 401.1 tok/s`，慢于 SGLang 的 **`604.3 / 648.2 tok/s`**）以及 `32K` 换问 TTFT（仅命中 `24K` 快照边界需重算尾部 `8K`，耗时 `20,766.7 ms`，慢于 SGLang 的 **`547.0 ms`**）仍有明显差距。

### 1. 单流（`C=1`）首字 TTFT 与 E2E / Decode 速度

| 单流测试任务 | 指标 | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang (BF16) | 对比倍率 (MXFP8 / SGLang) |
| --- | --- | ---: | ---: | ---: | ---: |
| `python_codegen`（`3,226` / `4,384` tok） | 首字 TTFT, ms | 1,039.1 | 未测 | **825.7** | 0.79× |
| `python_codegen`（`3,226` / `4,384` tok） | E2E (Decode), tok/s | **43.09** (**43.74**) | 未测 | 37.31 (37.60) | **1.15×** |
| `math_reasoning`（`3,873` / `3,851` tok） | 首字 TTFT, ms | 729.5 | 未测 | **719.7** | 0.99× |
| `math_reasoning`（`3,873` / `3,851` tok） | E2E (Decode), tok/s | **37.34** (**37.63**) | 未测 | 32.76 (33.00) | **1.14×** |
| `chinese_qa`（`8,192` / `7,307` tok） | 首字 TTFT, ms | 760.6 | 未测 | **586.0** | 0.77× |
| `chinese_qa`（`8,192` / `7,307` tok） | E2E (Decode), tok/s | **20.20** (**20.23**) | 未测 | 16.14 (16.16) | **1.25×** |
| `multi_turn_tools` 第 1 轮（`214` / `210` tok） | 首字 TTFT, ms | **1,068.1** | 未测 | 1,104.6 | **1.03×** |
| `multi_turn_tools` 第 1 轮（`214` / `210` tok） | E2E (Decode), tok/s | **25.65** (**29.71**) | 未测 | 23.42 (26.59) | **1.10×** |
| `multi_turn_tools` 末轮汇总（`117` / `182` tok） | 首字 TTFT, ms | 1,515.8 | 未测 | **492.7** | 0.33× |
| `multi_turn_tools` 末轮汇总（`117` / `182` tok） | E2E (Decode), tok/s | 21.51 (30.31) | 未测 | **23.78** (26.13) | 0.90× |
| 关闭投机单步基线（`W=1, T=0`，每步 1 tok） | E2E (Decode), tok/s | **18.80** (**19.01**) | 未测 (16.20) | 未测 (12.50) | **1.52×** *(BF16 为 1.30×)* |
| `long_code_1k`（`1,024` / `3,072` tok，`W=8, T=0`） | 首字 TTFT, ms | 636.9 | 未测 | **418.8** | 0.66× |
| `long_code_1k`（`1,024` / `3,072` tok，`W=8, T=0`） | E2E (Decode), tok/s | 22.56 (22.86) | 未测 | **25.48** (**25.56**) | 0.89× |
| `deep_math_proof`（`1,024` / `3,072` tok，`W=8, T=0`） | 首字 TTFT, ms | 677.0 | 未测 | **499.5** | 0.74× |
| `deep_math_proof`（`1,024` / `3,072` tok，`W=8, T=0`） | E2E (Decode), tok/s | **38.20** (**39.15**) | 未测 | 32.60 (32.76) | **1.17×** |
| `structured_json_spec`（`1,024` / `3,072` tok，`W=8, T=0`） | 首字 TTFT, ms | 746.0 | 未测 | **407.8** | 0.55× |
| `structured_json_spec`（`1,024` / `3,072` tok，`W=8, T=0`） | E2E (Decode), tok/s | 24.82 (25.25) | 未测 | **26.06** (**26.14**) | 0.95× |
| **长思考三题均值**（`W=8, T=0`） | 平均 TTFT, ms | 686.6 | 未测 | **442.0** | 0.64× |
| **长思考三题均值**（`W=8, T=0`） | 平均 E2E (Decode), tok/s | **28.53** (**29.09**) | 未测 | 28.05 (28.15) | **1.02×** |
| **随机采样三题均值**（`W=8, T=1.0, top_p=0.95`） | 平均 E2E (Decode), tok/s | **28.43** (**28.96**) | 未测 | 不支持 *(仅支持贪婪)* | **与 `W=1` 逐位一致** |

**关于权重的两部分精度**：Kimi K3.1 Pro（`2.78T` MoE）原始权重分两部分存储——384 个路由专家（约 `2.67T`）原生是 4-bit `MXFP4`，而注意力、共享专家及 `DSpark` 草稿模型等公共层（约 `111B`）原生是 16-bit `BF16`（KV 缓存统一为 `FP8`）。`SGLang (BF16)` 与 `spark16-fast (BF16)` 均原样无损运行这套原始权重；`spark16-fast (MXFP8)` 则在启动加载时把这 `111B` 的 `BF16` 公共层与草稿层在显存中原地转为 8-bit 块级 `MXFP8`（有损在线量化，磁盘原始权重不变）。

### 2. 多流并发（`C=1 / 4 / 8 / 16 / 32`）中位 TTFT 与整批 E2E 吞吐

| 并发场景（每路生成 `512` tok） | 指标 | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang (BF16) | 对比倍率 (MXFP8 / SGLang) |
| --- | --- | ---: | ---: | ---: | ---: |
| `C=1`（单路） | 整批 E2E, tok/s | **30.20** | 未测 | 23.38 *(短输出)* / 28.05 *(长输出)* | **1.08× – 1.29×** |
| `C=1`（单路） | 中位 TTFT, ms | 641.7 | 未测 | **416.4** | 0.65× |
| `C=4`（4 路并发） | 整批 E2E, tok/s | **49.26** | 未测 | 45.95 | **1.07×** |
| `C=4`（4 路并发） | 中位 TTFT, ms | 1,556.8 | 未测 | **1,498.4** | 0.96× |
| `C=8`（8 路并发） | 整批 E2E, tok/s | **60.07** | 未测 | 49.89 | **1.20×** |
| `C=8`（8 路并发） | 中位 TTFT, ms | 2,772.8 | 未测 | **1,543.2** | 0.56× |
| `C=16`（16 路并发） | 整批 E2E, tok/s | 87.36 | **103.20** *(短批实测)* | 未测 *(>8 内存溢出)* | **1.75× – 2.07×** *(对比 SGLang C=8)* |
| `C=16`（16 路并发） | 中位 TTFT, ms | **5,202.9** | 未测 | 未测 *(>8 内存溢出)* | — |
| `C=32`（32 路并发） | 整批 E2E, tok/s | **117.95** | 未测 | 未测 *(>8 内存溢出)* | **2.36×** *(对比 SGLang C=8)* |
| `C=32`（32 路并发） | 中位 TTFT, ms | **10,100.2** | 未测 | 未测 *(>8 内存溢出)* | — |

### 3. 长上下文 TTFT、冷启动与系统占用

| 长上下文 / 系统指标 | spark16-fast (MXFP8) | spark16-fast (BF16) | SGLang (BF16) | 对比结果 |
| --- | ---: | ---: | ---: | ---: |
| `8K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | 20,235.4 (404.8) | 未测 | **13,554.0** (**604.3**) | 0.67× |
| `8K` 同文档换问 TTFT（命中 `8,128/8,196` tok）, ms | **372.5** | 未测 | 537.0 | **快 1.44×** |
| `32K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | 81,691.5 (401.1) | 未测 | **50,552.0** (**648.2**) | 0.62× |
| `32K` 同文档换问 TTFT（命中 `24,576/32,768` tok）, ms | 20,766.7 | 未测 | **547.0** | 0.03× *(尾部 `8K` 重算)* |
| 16 机服务冷启动至 `/health` 就绪, s | **31.0** | 31.6 | 210 – 300 | **快 6.6× – 9.7×** |
| 1M KV 池常驻单节点最低可用内存, GiB | **8.87 – 10.18** | 8.84 | 5.10 | **多留 3.8 – 5.1 GiB** |
| 单集群最大并发请求槽数（`128 GiB` 统一内存） | **64** | **64** | 8 | **8.0× 并发容量** |
| 持续满载主板供电最高温度, °C | **74.8 – 78.4** | 76.7 | 85.5 *(112K 过热中断)* | **低 7 – 11 °C** |
| 16 机 AllReduce 全归约延迟（`14 KiB` BF16）, µs | **20.52** | **20.52** | 44.34 *(NCCL ~320)* | **快 2.16×** *(较 NCCL 快 15.6×)* |
| 运行时体积与原生协议栈 | **15.3 MiB（零 Python，3 接口）** | **15.3 MiB** | ~18 GiB 容器（1 接口） | **轻量 >1,100×** |

> **口径说明**：**TTFT** 为客户端发出 HTTP 请求至收到首个非空流式 token 的端到端耗时；**E2E** 为 `completion_tokens ÷ 请求总墙钟耗时`（含首字等待），括号内 **Decode** 为首字之后的纯解码速率 `(completion_tokens - 1) / (t_last - t_first)`；**整批 E2E** 为所有并发流总输出 token 数 ÷ 整批墙钟总耗时。

---

## 核心架构与工程设计

1. **64 口 200GbE ConnectX-7 原生 RoCEv2 集合通信（16 机全归约仅 `20.52 µs`）**
   直接通过 `libibverbs` 驱动每台机器的 4 个 200GbE 网口（8 机交换机岛内双口 + 跨岛直连 DAC 双口），以 2 跳与 3 跳拓扑归约替代 16 跳 NCCL 环网（`~320 µs`），实测全程零丢包、零重传。
2. **启动脚本一键切换公共层精度（无损 `BF16` vs. 在线 `MXFP8`）**
   默认支持原样运行原始 `BF16` 公共层 + `MXFP4` 路由专家；开启 `MXFP8` 后在启动期将 `BF16` 公共层与草稿层原地量化为 32 元素块级 `MXFP8`（`E4M3 + UE8M0`，保留路由门控与目标 `lm_head` 为 `BF16`，不增加常驻内存，`4/4` 质量门禁全部通过），直接调用 `sm_121a` FP8 Tensor Core。
3. **贪婪与随机采样双模式逐位无损投机解码（`W=1 == W=8` SHA-256 一致）**
   将 16 路分片的 5 层 `DSpark` 草稿模型与上下文词组/后缀自动机匹配融合进预热整图（CUDA Graph），无论在 `temperature=0` 还是固定种子的 `temperature=1.0, top_p=0.95` 随机采样下，生成结果均与逐步单 token 解码逐位完全一致。
4. **1M 分片 KV 池、前缀缓存与三套原生 Agent 接口**
   在每个 8 机交换机岛内分片存储 MLA KV 页（每节点仅 `5.20 KB/tok`），配合 KDA 增量日志回放与支持 `cache_salt` 租户隔离的基数树前缀快照；内置服务端原生提供 OpenAI Chat、OpenAI Responses 与 Anthropic Messages 三套接口，支持并行流式工具调用与 JSON Schema 结构化输出。

---

## 集群部署架构

![16 台 DGX Spark 双岛 200GbE 物理拓扑与多模型推理部署架构](docs/deployment-architecture.zh-CN.svg)

- **双岛交换机 + 8 条跨岛 200GbE 直连（共 `2 TiB` 统一内存、`32` 个物理口 / `64` 个双轨 RoCEv2 HCA）**：A 岛 8 台 DGX Spark（`spark-00 .. spark-07`，每台 `128 GiB` `GB10`）通过 `P0` 口接 Switch A（`CRS804-4DDQ`），B 岛 8 台（`spark-08 .. spark-15`）通过 `P0` 口接 Switch B。**两台交换机之间不拉上联线**，而是把全部 16 台机器的第二个 200GbE 口（`P1`）用 8 根 QSFP56 铜缆一一跨岛直连（双向跨岛带宽 `1.6 Tb/s`），彻底避开交换机级联瓶颈。
- **单头节点回环接入（`Rank 0` + 15 台无端口 Worker）**：全集群仅 **Rank 0（`spark-07`）** 在本机回环监听推理端口（裸金属 `s16-serve` 为 `127.0.0.1:8199`，容器引擎为 `:8000`）；其余 15 台 Worker 不开放任何 HTTP 端口，由 Rank 0 通过 2 跳有线 RDMA 控制环（`spark-07 → A 岛 + 直连对端 spark-11 → B 岛`）锁步驱动。控制机（`macOS` / `Linux`，本机零权重占用）经 SSH 回环隧道（`:18199` / `:18016`）与本地 `127.0.0.1:18017` 统一网关（内置联网检索 MCP）统一对接 `Claude Code`、`Orca`、`Codex` 与 `OpenCode`。
- **本地 NVMe 多模型只读共存与无损热切换**：多套 1M 上下文权重同时只读保存在各节点本地 NVMe 上，通过 `fleet.lock` 空闲检查安全互斥切换、不删改任何磁盘权重——既运行占满 16 台 `TP=16` 全群的模型（`spark16-fast` 原生 **Kimi K3.1 Pro**，以及 SGLang 版 **Kimi K3.1 Pro**、**GLM-5.4**、**DeepSeek V4.1 Flash**），也按算子头数约束在图中高亮的 8 台跨岛 200GbE 闭环上运行 `TP=8` 模型（Mistral 5 修改版 vLLM **NemoChonk-Flash-422B** + `MTP-3`，`7.60M` token `fp8_ds_mla` KV 池）。

---

## 快速开始

```bash
# 1. 运行本机单测与模拟器（macOS 或 Linux ARM64 均可，无需 GPU）
make test-all
python3 -m sim.s16sim.cli hindcast

# 2. 在 GB10 节点编译 sm_121a 内核与服务端（需 CUDA 13.0+）
./scripts/bringup_sm121_kernels.sh && make build/s16-serve

# 3. 启动 16 机集群（Rank 0 监听 127.0.0.1:8199；Rank 1..15 不开放任何 HTTP 端口）
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8   # 启动期在线转 MXFP8 公共层
./scripts/cluster_start.sh --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense    # 原样无损 BF16 模式（默认）

# 4. 优雅停止集群
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

也可通过环境变量 `S16_DENSE_PRECISION=mxfp8` 或 `S16_DENSE_PRECISION=bf16` 选择启动精度。

| 客户端 | 接口地址 | 协议 |
| --- | --- | --- |
| Claude Code | `http://127.0.0.1:8199` | Anthropic `/v1/messages`、`/v1/messages/count_tokens` |
| OpenCode / OpenAI SDK | `http://127.0.0.1:8199/v1` | OpenAI `/v1/chat/completions`、`/v1/models` |
| Codex | `http://127.0.0.1:8199/v1` | OpenAI `/v1/responses`（`wire_api = "responses"`） |

---

## 文档导航

[Roofline 与实测分解](docs/roofline-and-targets.md) · [系统架构](docs/architecture.md) · [Kimi K3.1 数学规范](docs/kimi-k31-math.md) · [RoCEv2 集合通信](docs/k2k8-roce-collectives.md) · [无损投机解码](docs/speculative-tree-dspark.md) · [集群运维手册](docs/running-spark16.md) · [验收指南](docs/parity-and-qualification.md) · [实证经验总结](docs/proven-ops-lessons.md)
