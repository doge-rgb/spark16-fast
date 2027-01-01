# spark16-fast

[English](README.md) | **简体中文**

在 **16 台 NVIDIA DGX Spark** 上原生运行 **Kimi K3.1 Pro（2.78T-A104B MoE，1M 上下文）** + **DSpark**——不依赖 Python、PyTorch、NCCL、SGLang，运行时也不加载任何 CUDA 动态库。

`spark16-fast` 默认启用 **Zero-CUDA Direct-Blackwell**（`BACKEND=direct`），直接通过 OpenRM/UVM（`ioctl`）、用户态 `GPFIFO`、`QMD v5.0` 与 MMIO 门铃驱动 `sm_121a` 硬件——运行时零 `libcuda.so.1`、`libcudart`、`libcublas`、`libnvrtc` 依赖（`16/16` 在线进程经 `/proc/<pid>/maps` 实机核验，CUDA `13.0.88` 仅用于离线编译 cubin；同时保留 `BACKEND=cuda` 并行构建供对照）。配合 64 口 200GbE ConnectX-7 RoCEv2 集合通信（`EP=2 / MoE-TP=8` 岛内专家重排、分片 MLA `Q-A`）、条件置信度对齐的 `DSpark` 树投机验证（贪婪与随机采样均实现 `W=1 == W=24` 逐位一致）与内置 C++20 HTTP/SSE 服务端，引擎只读打开原始 safetensors 权重，在单机 `128 GiB` 统一内存中容纳 `1,049,600` token 分片 KV 池（全负载最低余量 `>= 10.52 GiB`），并原生提供三套 Agent 协议（`/v1/chat/completions`、`/v1/messages`、`/v1/responses`）。

---

## 16 台 DGX Spark Zero-CUDA Direct 端到端实测（2027-01-01）

在同一套 16 台 NVIDIA DGX Spark（`GB10`，`128 GiB` 统一内存）集群、双口 200GbE ConnectX-7 RoCEv2 网络与相同的 `2,200 MHz` 临时锁频策略下，只读加载同一份 `Kimi-K3.1-Pro-DERISKED-v2`（`85018f0b8b8724ae033e283a58e4562b7b6e2584`）主权重与 `Kimi-K3.1-Pro-DSpark`（`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`）草稿权重（`1,049,600` token 物理 KV 池，启动期在线 `EP=2 / MoE-TP=8` 岛内重排、分片 MLA `Q-A`、无损 `BF16` LM-Head，客户端流式 HTTP/SSE 实测）。完整验收收据与哈希记录见：[16 机实测验收日志](docs/direct-qualification.md) · [Direct 硬件直驱架构](docs/direct-blackwell.md)。

### 1. 单流（`C=1`）首字 TTFT 与 E2E / Decode 速度

| 单流测试任务 | 指标 | Zero-CUDA Direct（`2027-01-01`，MXFP8） | Zero-CUDA Direct（`2026-12-30`，Phase 3c） | SGLang（`BF16`） | `2027-01-01` 对比 Phase 3c / SGLang |
| --- | --- | ---: | ---: | ---: | ---: |
| `python_codegen`（`high` 思考，`2,712` / `2,399` / `4,384` tok） | 首字 TTFT, ms | **524.1** | 772.7 | 825.7 | **1.47×** / **1.58×** |
| `python_codegen`（`high` 思考，`2,712` / `2,399` / `4,384` tok） | E2E (Decode), tok/s | **64.74** (**65.71**) | 48.02 (48.90) | 37.31 (37.60) | **1.35×** / **1.74×** |
| `python_codegen`（默认 `max`，`5,055` / `3,341` / `4,384` tok） | 首字 TTFT, ms | **525.1** | 588.2 | 825.7 | **1.12×** / **1.57×** |
| `python_codegen`（默认 `max`，`5,055` / `3,341` / `4,384` tok） | E2E (Decode), tok/s | **58.45** (**58.87**) | 39.34 (39.67) | 37.31 (37.60) | **1.49×** / **1.57×** |
| `math_reasoning`（默认 `max`，`2,956` / `2,417` / `3,851` tok） | 首字 TTFT, ms | 483.2 | **473.0** | 719.7 | 0.98× / **1.49×** |
| `math_reasoning`（默认 `max`，`2,956` / `2,417` / `3,851` tok） | E2E (Decode), tok/s | **52.89** (**53.41**) | 33.90 (34.18) | 32.76 (33.00) | **1.56×** / **1.61×** |
| `chinese_qa`（默认 `max`，`8,192` / `8,192` / `7,307` tok） | 首字 TTFT, ms | **379.0** | 428.8 | 586.0 | **1.13×** / **1.55×** |
| `chinese_qa`（默认 `max`，`8,192` / `8,192` / `7,307` tok） | E2E (Decode), tok/s | **29.45** (**29.48**) | 16.62 (16.63) | 16.14 (16.16) | **1.77×** / **1.82×** |
| `multi_turn_tools` 第 1 轮（`214` / `214` / `210` tok） | 首字 TTFT, ms | **659.4** | 688.9 | 1,104.6 | **1.04×** / **1.68×** |
| `multi_turn_tools` 第 1 轮（`214` / `214` / `210` tok） | E2E (Decode), tok/s | **44.75** (**52.91**) | 21.60 (24.08) | 23.42 (26.59) | **2.07×** / **1.91×** |
| `multi_turn_tools` 末轮汇总（`118` / `184` / `182` tok，命中缓存） | 首字 TTFT, ms | **264.8** | 335.6 | 492.7 | **1.27×** / **1.86×** |
| `multi_turn_tools` 末轮汇总（`118` / `184` / `182` tok，命中缓存） | E2E (Decode), tok/s | **41.80** (**45.73**) | 23.21 (24.57) | 23.78 (26.13) | **1.80×** / **1.76×** |
| 关闭投机单步基线（`W=1, T=0`，`1,024` tok） | E2E (Decode), tok/s | **22.07** (**22.27**) | 15.78 (15.88) | 未测 (12.50) | **1.40×** / **1.78×** *(Decode)* |
| `long_code_1k`（`1,024` / `1,024` / `3,072` tok，`T=0`） | 首字 TTFT, ms | 435.2 | 469.2 | **418.8** | **1.08×** / 0.96× |
| `long_code_1k`（`1,024` / `1,024` / `3,072` tok，`T=0`） | E2E (Decode), tok/s | **37.06** (**37.62**) | 26.63 (26.94) | 25.48 (25.56) | **1.39×** / **1.45×** |
| `deep_math_proof`（`1,024` / `1,024` / `3,072` tok，`T=0`） | 首字 TTFT, ms | **448.5** | 549.5 | 499.5 | **1.23×** / **1.11×** |
| `deep_math_proof`（`1,024` / `1,024` / `3,072` tok，`T=0`） | E2E (Decode), tok/s | **52.01** (**53.17**) | 35.04 (35.68) | 32.60 (32.76) | **1.48×** / **1.60×** |
| `structured_json_spec`（`1,024` / `1,024` / `3,072` tok，`T=0`） | 首字 TTFT, ms | 435.4 | 479.7 | **407.8** | **1.10×** / 0.94× |
| `structured_json_spec`（`1,024` / `1,024` / `3,072` tok，`T=0`） | E2E (Decode), tok/s | **37.78** (**38.36**) | 22.93 (23.15) | 26.06 (26.14) | **1.65×** / **1.45×** |
| **长思考三题均值**（`W=24, T=0`，`1,024` tok） | 平均 TTFT, ms | **439.7** | 499.5 | 442.0 | **1.14×** / **1.01×** |
| **长思考三题均值**（`W=24, T=0`，`1,024` tok） | 平均 E2E (Decode), tok/s | **42.28** (**43.05**) | 28.20 (28.59) | 28.05 (28.15) | **1.50×** / **1.51×** |
| **随机采样三题均值**（`W=24, T=1.0, top_p=0.95`） | 平均 E2E (Decode), tok/s | **37.76** (**38.39**) | 24.22 (24.51) | 不支持 *(仅支持贪婪)* | **1.56×** *(6/6 与 `W=1` 逐位一致)* |

**关于权重的两部分精度**：Kimi K3.1 Pro（`2.78T` MoE）原始权重分两部分存储——全部 `896` 个路由专家（每次激活 `16` 个，共约 `2.67T`）原生是 4-bit `MXFP4`，而注意力、共享专家、输出头及 5 层 `DSpark` 草稿模型等公共层（约 `111B`）原生是 16-bit `BF16`（KV 缓存统一为 `FP8`）。`SGLang (BF16)` 与 `--bf16-dense` 原样保留公共层 `BF16`；`--dense-mxfp8`（16 机运维启动脚本默认开启）则在启动加载时把除输出头外的公共投影在显存中原地转为 8-bit 块级 `MXFP8`，同时保留主模型输出头（LM-Head）为无损 `BF16`，磁盘原始权重文件保持只读不变。

### 2. 多流并发（`C=1 / 4 / 8 / 16 / 32`）中位 TTFT 与整批 E2E 吞吐

| 并发场景（每路生成 `512` tok） | 指标 | Zero-CUDA Direct（`2027-01-01`，MXFP8） | Zero-CUDA Direct（`2026-12-30`，Phase 3c） | SGLang（`BF16`） | `2027-01-01` 对比 Phase 3c / SGLang |
| --- | --- | ---: | ---: | ---: | ---: |
| `C=1`（单路） | 整批 E2E, tok/s | **35.40** | 27.61 | 23.38 *(短输出)* / 28.05 *(长输出)* | **1.28×** / **1.26× – 1.51×** |
| `C=1`（单路） | 中位 TTFT, ms | 439.1 | 544.0 | **416.4** | **1.24×** / 0.95× |
| `C=4`（4 路并发） | 整批 E2E, tok/s | **65.86** | 50.85 | 45.95 | **1.30×** / **1.43×** |
| `C=4`（4 路并发） | 中位 TTFT, ms | **801.4** | 897.1 | 1,498.4 | **1.12×** / **1.87×** |
| `C=8`（8 路并发） | 整批 E2E, tok/s | **84.30** | 65.65 | 49.89 | **1.28×** / **1.69×** |
| `C=8`（8 路并发） | 中位 TTFT, ms | **1,299.8** | 1,627.2 | 1,543.2 | **1.25×** / **1.19×** |
| `C=16`（16 路并发） | 整批 E2E, tok/s | **119.41** | 95.80 | 未测 *(>8 内存溢出)* | **1.25×** / **2.39×** *(对比 SGLang C=8)* |
| `C=16`（16 路并发） | 中位 TTFT, ms | **2,468.8** | 2,950.2 | 未测 *(>8 内存溢出)* | **1.20×** / — |
| `C=32`（32 路并发） | 整批 E2E, tok/s | **153.60** | 130.85 | 未测 *(>8 内存溢出)* | **1.17×** / **3.08×** *(对比 SGLang C=8)* |
| `C=32`（32 路并发） | 中位 TTFT, ms | **4,362.9** | 5,428.8 | 未测 *(>8 内存溢出)* | **1.24×** / — |

### 3. 长上下文 TTFT、冷启动与系统占用

| 长上下文 / 系统指标 | Zero-CUDA Direct（`2027-01-01`，MXFP8） | Zero-CUDA Direct（`2026-12-30`，Phase 3c） | SGLang（`BF16`） | `2027-01-01` 对比 Phase 3c / SGLang |
| --- | ---: | ---: | ---: | ---: |
| `8K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | **10,442.0** (**784.5**) | 12,249.8 (668.7) | 13,554.0 (604.3) | **1.17×** / **1.30×** |
| `8K` 同文档换问 TTFT（命中 `8,112 / 8,192` tok）, ms | **389.7** *(热出字 56.61 E2E / 59.63 Dec)* | 422.7 | 537.0 | **1.08×** / **1.38×** |
| `32K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | **38,466.5** (**851.9**) | 49,618.7 (660.4) | 50,552.0 (648.2) | **1.29×** / **1.31×** |
| `32K` 同文档换问 TTFT（命中 `32,688 / 32,768` tok）, ms | **373.7** *(热出字 51.66 E2E / 54.21 Dec)* | 404.0 | 547.0 | **1.08×** / **1.46×** |
| 16 机服务冷启动至 `/health` 就绪, s | 44.6 *(含 EP2/TP8 岛内重排)* | **34.2** | 210 – 300 | 0.77× / **快 4.7× – 6.7×** |
| 1M KV 池常驻单节点最低可用内存, GiB | **10.52 – 10.57** | 9.42 – 10.55 | 5.10 | **多留 1.10 GiB** / **多留 5.42 GiB** |
| 单集群最大并发请求槽数（`128 GiB` 统一内存） | **64** | **64** | 8 | 1.00× / **8.0× 并发容量** |
| 持续满载主板供电最高温度, °C | 76.2 – 80.2 | **73.8 – 77.7** | 85.5 *(112K 过热中断)* | — / **低 5.3 – 9.3 °C** |
| 16 机 AllReduce 全归约延迟（`14 KiB` BF16）, µs | **20.52** | **20.52** | 44.34 *(NCCL ~320)* | 1.00× / **快 2.16×** *(较 NCCL 快 15.6×)* |
| 运行时引擎库体积（零 CUDA / Python 库） | `6.02 MiB`（`327` 个 `sm_121a` 内核） | **5.49 MiB**（`284` 个内核） | ~18 GiB 容器 | — / **轻量 >3,000×** |
| 质量门禁（`max`/`high`）、投机一致与三针检索 | **4/4 · 6/6 SHA-256 · 4/4 三针** | 3/4 `max`（`4/4` `high`）· 6/6 · 4/4 | 仅支持贪婪 · 单接口 | **贪婪与随机采样严格逐位一致** |

> **口径说明**：**TTFT** 为客户端发出 HTTP 请求至收到首个非空流式 token（含思考流）的端到端耗时；**E2E** 为 `completion_tokens ÷ 请求总墙钟耗时`（含首字等待），括号内 **Decode** 为首字之后的纯解码速率 `(completion_tokens - 1) / (t_last - t_first)`；**整批 E2E** 为所有并发流总输出 token 数 ÷ 整批墙钟总耗时。`2027-01-01` 版本未单独复测 `--bf16-dense` 模式（`2026-12-30` BF16 对照数据保留于 [docs/direct-qualification.md](docs/direct-qualification.md)）。

---

## 核心架构与工程设计

1. **Zero-CUDA Direct-Blackwell 硬件直驱运行时（`OpenRM/UVM + GPFIFO + QMD v5.0 + MMIO 门铃`）**
   离线编译全部 `327` 个 `sm_121a` 内核入口（`nvcc --cudart none --cubin`，零栈帧、零寄存器溢出，逐核校验 `ACQBULK -> PREEXIT` 依赖启动头），打包为仅 `6.02 MiB` 的独立共享库，并在运行期自动适配 OpenRM `580.196.07`（`368 B` GPFIFO）与 `620.73.04`（`376 B` GPFIFO）两种驱动 ABI。整轮解码的 371 个集合通信分段预录进 GPFIFO，每段 RDMA 完成后由主机推进 `GPPut` 并敲击用户态 MMIO 门铃，GPU 侧零主机信号量空转。
2. **启动期在线 `EP=2 / MoE-TP=8` 岛内重排与高带宽 `sm_121a` 算子**
   启动阶段通过各 8 机交换机岛将 `EP=8 / MoE-TP=2` 原始分片原地重排为 `EP=2 / MoE-TP=8`（每岛 448 专家、`I_loc = 384`、零额外显存），消除岛内专家拖尾（单步 `W=1` 从 `15.88` 提至 `22.27 tok/s`），同时保留显式 `EP=1 / MoE-TP=16`（`S16_MOE_EP1_TP16=1`）实验模式。叠加单行（`m = 1`）MoE `W13`/`W2 (K=384)` 专核、紧凑小批量 CSR 压缩、128 字节合并+2 级预取 MXFP8 投影以及分片 MLA `Q-A`（`S16_MLA_QA_SHARD=1`，每卡省 `0.50 GiB`），并在 `>= 64` 行启用 `SP=16` 与双微批流水将 `32K` 冷读推至 `851.9 tok/s`。
3. **对齐真实隐藏层的 5 层 `DSpark`、条件置信度与精确更新率树 DP**
   将 `DSpark` 采集层严格对齐至 0 基 Sparse-MLA 输出层 `{75, 79, 83, 87, 91}`，修复条件置信度语义并以精确前缀闭合更新率树 DP 与 8-CTA 分块 Markov Top-2 取代启发式剪枝，结合词法后缀扩展至 `W=24`——将贪婪接受率从 `25%` 提至 `40%`（`3.55 – 3.68 tok/步`），并在贪婪（`T=0`）与 Gumbel 耦合随机采样（`T=1.0, top_p=0.95`）下全部保持 `6/6` SHA-256 逐位一致。
4. **64 口 200GbE 原生 RoCEv2、1M 分片 KV 池与三套原生 Agent 接口**
   通过 `libibverbs` 直驱每机 4 个 200GbE 网口（到达驱动 L1 预取 + ARMv8.2 NEON 逐位一致归约，`14 KiB` AllReduce 仅 `20.52 µs`）。在每座 8 机岛内分片管理 `1,049,600` token KV 池（含入队页预留保护与按 `cache_salt` 隔离的页内细粒度 Radix 快照，`32K` 换问首字仅 `373.7 ms`），内置 OpenAI Chat、OpenAI Responses 与 Anthropic Messages 三套原生协议服务端（`10/10` 引擎/网关/CLI 工具测试全绿）。

---

## Zero-CUDA Direct-Blackwell 硬件直驱架构

```mermaid
flowchart LR
  HTTP["s16-serve C++20 HTTP/SSE (Chat, Messages, Responses)"] --> RUN["libs16_fast.so 直驱引擎 (6.02 MiB, 零 CUDA 库)"]
  RUN --> CUBIN["327 个离线 sm_121a 内核 (ACQBULK -> PREEXIT, 零溢出)"]
  RUN --> RM["OpenRM / UVM ioctl (自适应 580.196.07 与 620.73.04)"]
  RM --> MEM["RM 0x3e 缓存权重/KV + RM 0x71 一致性 RDMA 通信区"]
  CUBIN --> FIFO["4,096 槽用户态 GPFIFO + QMD v5.0 指令图"]
  FIFO --> BELL["主机步进 GPPut + 用户态 MMIO 门铃"]
  BELL <-->|"单步解码 371 段分段推进, GPU 零空转"| RDMA["64 口 200GbE libibverbs RoCEv2 (20.52 us AR16)"]
  BELL --> GPU["GB10 sm_121a Tensor Core 与 273 GB/s 统一内存"]
```

| 执行栈层级 | Zero-CUDA Direct（`BACKEND=direct`，默认） | CUDA 对照后端（`BACKEND=cuda`） | SGLang 容器基线 |
| --- | --- | --- | --- |
| 运行时 GPU / 语言依赖 | **零 `libcuda` / `libcudart` / Python**（直调 `/dev/nvidiactl`、`/dev/nvidia0`、`/dev/nvidia-uvm` `ioctl`） | `libcuda.so.1` + 静态 `libcudart`（零 Python） | Python + PyTorch + FlashInfer + Triton + CUDA |
| 算子封装与硬件提交 | `327` 个离线 `sm_121a` cubin -> `QMD v5.0`（`ACQBULK -> PREEXIT`）+ `4,096` 槽用户态 `GPFIFO` | `.nv_fatbin` + `cudaGraphLaunch`（`WholePassGraph`） | Python 调度器 + 拆分 CUDA Graph + JIT 缓存 |
| MoE 与注意力切分 | 启动期在线 **`EP=2 / MoE-TP=8`**（每岛 448 专家，`I=384`）+ 分片 MLA `Q-A`（可选 `EP=1/TP=16`） | 同套引擎代码（`build/cuda-ref/`） | 静态 `EP=8 / MoE-TP=2` + 全卡复制 `Q-A` |
| GPU <-> RDMA 集合通信交接 | `QMD RELEASE0` 完成字 + **CPU 步进 `GPPut` 与用户态 MMIO 门铃**（GPU 零自旋等待） | `WholePassGraph` + GPU 门铃核 | Python / 自定义 Verbs / NCCL 流同步屏障 |
| `GB10` 统一内存映射 | `RM 0x3e` 缓存权重/KV + 一致性 `RM 0x71`（`gpuCachingType=0`）RDMA 通信区（最低余量 `>= 10.52 GiB`） | `cudaMalloc` + `cudaHostAlloc` 锁页通信区 | PyTorch 缓存分配器（最低余量仅 `5.10 GiB`） |

---

## 集群部署架构

![16 台 DGX Spark 双岛 200GbE 物理拓扑与多模型推理部署架构](docs/deployment-architecture.zh-CN.svg)

- **双岛交换机 + 8 条跨岛 200GbE 直连（共 `2 TiB` 统一内存、`32` 个物理口 / `64` 个双轨 RoCEv2 HCA）**：A 岛 8 台 DGX Spark（`spark-00 .. spark-07`，每台 `128 GiB` `GB10`）通过 `P0` 口接 Switch A（`CRS804-4DDQ`），B 岛 8 台（`spark-08 .. spark-15`）通过 `P0` 口接 Switch B。**两台交换机之间不拉上联线**，而是把全部 16 台机器的第二个 200GbE 口（`P1`）用 8 根 QSFP56 铜缆一一跨岛直连（双向跨岛带宽 `1.6 Tb/s`），彻底避开交换机级联瓶颈。
- **单头节点回环接入（`Rank 0` + 15 台无端口 Worker）**：全集群仅 **Rank 0（`spark-07`）** 在本机回环监听推理端口（裸金属 `s16-serve` 为 `127.0.0.1:8199`，容器引擎为 `:8000`）；其余 15 台 Worker 不开放任何 HTTP 端口，由 Rank 0 通过 2 跳有线 RDMA 控制环锁步驱动。控制机（本机零权重占用）经 SSH 回环隧道（`:18199` / `:18016`）与本地 `127.0.0.1:18017` 统一网关（内置联网检索 MCP）对接 `Claude Code`、`Orca`、`Codex` 与 `OpenCode`。
- **本地 NVMe 多模型只读共存与无损热切换**：多套 1M 上下文权重同时只读保存在各节点本地 NVMe 上，通过 `fleet.lock` 空闲检查安全互斥切换——覆盖 16 机全群模型（`spark16-fast` Zero-CUDA Direct **Kimi K3.1 Pro**、SGLang **Kimi K3.1 Pro** / **GLM-5.4** / **DeepSeek V4.1 Flash**、**MAGI-2 482B** 音视频生成）与 8 机 `TP=8` 闭环模型（**NemoChonk-Flash-422B**）。

---

## 快速开始

```bash
# 1. 运行本机单测与模拟器（macOS 或 Linux ARM64 均可，无需 GPU）
make test-all
python3 -m sim.s16sim.cli hindcast

# 2. 在 GB10 上构建并审计默认 Zero-CUDA Direct 后端（build/）与 CUDA 对照后端（build/cuda-ref/，需离线 CUDA 13.0+ 工具链）
make -j8 BACKEND=direct gpu audit && make BACKEND=direct check-direct
make -j8 BACKEND=cuda gpu

# 3. 启动 16 机集群（默认在线 EP=2/MoE-TP=8 重排、分片 MLA Q-A、无损 BF16 输出头）
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8   # 启动期在线转 MXFP8 公共投影
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense    # 原样无损 BF16 公共层

# 4. 优雅停止集群
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

也可通过环境变量 `S16_BACKEND=direct|cuda`、`S16_DENSE_PRECISION=mxfp8|bf16`、`S16_MOE_EP1_TP16=0|1`、`S16_MLA_QA_SHARD=1|0` 与 `S16_LMHEAD_BF16=1|0` 调整后端、精度与并行布局。

| 客户端 | 接口地址 | 协议 |
| --- | --- | --- |
| Claude Code | `http://127.0.0.1:8199` | Anthropic `/v1/messages`、`/v1/messages/count_tokens` |
| Orca / OpenCode / OpenAI SDK | `http://127.0.0.1:8199/v1` | OpenAI `/v1/chat/completions`、`/v1/models` |
| Codex | `http://127.0.0.1:8199/v1` | OpenAI `/v1/responses`（`wire_api = "responses"`） |

---

## 文档导航

[Direct 硬件直驱架构](docs/direct-blackwell.md) · [16 机实测验收日志](docs/direct-qualification.md) · [Roofline 与基线账本](docs/roofline-and-targets.md) · [系统架构](docs/architecture.md) · [Kimi K3.1 数学规范](docs/kimi-k31-math.md) · [RoCEv2 集合通信](docs/k2k8-roce-collectives.md) · [无损投机解码](docs/speculative-tree-dspark.md) · [集群运维手册](docs/running-spark16.md) · [验收指南](docs/parity-and-qualification.md) · [实证经验总结](docs/proven-ops-lessons.md)
