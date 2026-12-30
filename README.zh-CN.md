# spark16-fast

[English](README.md) | **简体中文**

在 **16 台 NVIDIA DGX Spark** 上原生运行 **Kimi K3.1 Pro（2.78T-A104B MoE，1M 上下文）** + **DSpark**——不依赖 Python、PyTorch、NCCL、SGLang，运行时也不加载任何 CUDA 动态库。

`spark16-fast` 默认启用 **Zero-CUDA Direct-Blackwell**（`BACKEND=direct`），直接通过 OpenRM/UVM（`ioctl`）、用户态 `GPFIFO`、`QMD v5.0` 与 MMIO 门铃驱动 `sm_121a` 硬件——运行时零 `libcuda.so.1`、`libcudart`、`libcublas`、`libnvrtc` 依赖（`16/16` 在线进程经 `/proc/<pid>/maps` 实机核验，CUDA `13.0.88` 工具链仅用于离线编译 cubin；同时保留 `BACKEND=cuda` 并行构建目录供对照）。配合自研 64 口 200GbE ConnectX-7 RoCEv2 通信层与 C++20 原生 HTTP/SSE 服务端，引擎只读打开原始 safetensors 权重，将 1M 上下文 KV 池分片到 16 台机器上（单机 `128 GiB` 统一内存最高支持 **64 路并发**），并原生提供三套 Agent 接口（`/v1/chat/completions`、`/v1/messages`、`/v1/responses`）。

---

## 16 台 DGX Spark Zero-CUDA Direct 端到端实测（2026-12-30）

在同一套 16 台 NVIDIA DGX Spark（`GB10`，`128 GiB` 统一内存）集群、双口 200GbE ConnectX-7 RoCEv2 网络与相同的 `2,200 MHz` 锁频策略下，只读加载同一份 `Kimi-K3.1-Pro-DERISKED-v2`（`85018f0b8b8724ae033e283a58e4562b7b6e2584`）主权重与 `Kimi-K3.1-Pro-DSpark`（`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`）草稿权重（`1,049,600` token 物理 KV 池，`EP=8 / MoE-TP=2`，离线编译器 CUDA `13.0.88`，OpenRM 驱动为 15 台 `580.196.07` + 1 台 `620.73.04`，客户端流式 HTTP 实测）。底层实现与完整验收收据见：[Direct 硬件直驱架构](docs/direct-blackwell.md) · [16 机实测验收日志](docs/direct-qualification.md)。

- **实现 `1.6× – 51.4×` 大幅加速的维度**：
  - **长上下文与多轮工具调用前缀复用首字（TTFT）**：页内细粒度基数树（Radix）快照在 `32K` 同文档换问时精确复用 `32,688 / 32,768` 个 token，将首字 TTFT 压至 **`404.0 ms`**——较 `2026-12-27` CUDA 版（`20,766.7 ms`）**提速 `51.4×`**，较 SGLang（`547.0 ms`）**提速 `1.35×`**。在多轮工具调用末轮汇总（`multi_turn_tools` 末轮，复用 `782 / 827` 个提示词 token）中，TTFT 降至 **`335.6 ms`**（`high` 思考档为 **`291.5 ms`**），较 CUDA 版（`1,515.8 ms`）**快 `4.52× – 5.20×`**，较 SGLang（`492.7 ms`）**快 `1.47× – 1.69×`**。
  - **`8K / 32K` 首次冷读 Prefill 与单流任务首字**：`4,800` 行 `SP=16` 序列并行预填充（`>= 96` 行自动启用）配合 `>= 256` 行岛内紧凑 MLA KV 广播，将 `8K / 32K` 首次冷读速率推至 **`668.7 / 660.4 tok/s`**——较 CUDA 版（`404.8 / 401.1 tok/s`）**提速 `1.65×`** 并反超 SGLang（`604.3 / 648.2 tok/s`）；同时将单流质量评测任务的首字 TTFT（`428.8 – 688.9 ms`）较 CUDA 版**提速 `1.54× – 1.77×`**、较 SGLang **提速 `1.37× – 1.60×`**。
  - **多流并发（`C=4..32`）整批吞吐与突发首字**：HTTP 滑动窗口微批合并将同时到达的多路请求打包进单次预填充，在 `C=4` 达到 **`51.32 tok/s`（`BF16`）/ `50.85 tok/s`（`MXFP8`）**（中位 TTFT **`897.1 ms`**，较 CUDA / SGLang **快 `1.74× / 1.67×`**），`C=8` 达 **`68.59 tok/s`（`BF16`，较 SGLang 快 `1.37×`）**，`C=16` 达 **`95.80 tok/s`**，`C=32` 扩展至 **`130.85 tok/s`**（达 SGLang `C=8` `49.89 tok/s` 内存溢出上限的 **`2.62×`**，`C=4..32` 中位 TTFT 较 CUDA 版全面**提速 `1.70× – 1.86×`**）。
- **为什么单流（`C=1`）端到端出字（`16.6 – 48.0 tok/s`）受物理带宽限制无法做到 `2×` SGLang**：
  - 不同于单机 `35B-A3B` 小激活模型（每步仅读约 `1.9 GB` 权重），Kimi K3.1 Pro 每个 token 激活约 **`104B` 参数**（`384` 选 `8` 路由专家 + `~111B` 公共层共 `93` 层，即使按 `EP=8 / MoE-TP=2` 切到 16 台机器，单机每步仍需从内存流式读取 **`3.4 – 4.2 GB`** 权重）。受限于 GB10 单机 **`273 GB/s` LPDDR5X** 物理内存带宽（实测持续带宽 `215 – 230 GB/s`），关闭投机的单步前向（`W=1`）物理下限就在 **`55 – 63 ms`**（Direct `MXFP8` 实测 `15.78 tok/s` E2E / `15.88` Decode，Direct `BF16` `13.71 tok/s`，较 SGLang `12.50 tok/s` 快 **`1.27× / 1.10×`**）；开启单块 `DSpark` 树验证（`W=24`，草稿耗时降至 `3.9 ms`）后，单流 E2E 处于 SGLang 的 **`0.88× – 1.29×`** 区间（长思考三题均值 `28.20` vs `28.05 tok/s`，`python_codegen` 在默认 `max` 思考下为 `39.34 tok/s`，在与 SGLang 对齐的 `high` 思考下达 **`48.02 tok/s`，快 `1.29×`**）。此外 GB10 集成显卡走一致性系统内存孔径（`gpuCachingType = 0`）做跨段门铃同步，在 `C=1` 纯解码步上比 `2026-12-27` CUDA Graph 版多约 `3–5 ms/步`，换来了零 CUDA 运行时（体积从 `15.3 MiB` 缩至 **`5.49 MiB`**）以及预填充、长文缓存与多并发的全面提速。

### 1. 单流（`C=1`）首字 TTFT 与 E2E / Decode 速度

| 单流测试任务 | 指标 | Zero-CUDA Direct (MXFP8) | Zero-CUDA Direct (BF16) | CUDA 对照版 (MXFP8, 2026-12-27) | SGLang (BF16) | Direct MXFP8 对比 CUDA / SGLang |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `python_codegen`（`3,341` / `3,226` / `4,384` tok） | 首字 TTFT, ms | **588.2** | 未测 | 1,039.1 | 825.7 | **1.77×** / **1.40×** |
| `python_codegen`（`3,341` / `3,226` / `4,384` tok） | E2E (Decode), tok/s | 39.34 (39.67) | 未测 | **43.09** (**43.74**) | 37.31 (37.60) | 0.91× / **1.05×** |
| `math_reasoning`（`2,417` / `3,873` / `3,851` tok） | 首字 TTFT, ms | **473.0** | 未测 | 729.5 | 719.7 | **1.54×** / **1.52×** |
| `math_reasoning`（`2,417` / `3,873` / `3,851` tok） | E2E (Decode), tok/s | 33.90 (34.18) | 未测 | **37.34** (**37.63**) | 32.76 (33.00) | 0.91× / **1.03×** |
| `chinese_qa`（`8,192` / `8,192` / `7,307` tok） | 首字 TTFT, ms | **428.8** | 未测 | 760.6 | 586.0 | **1.77×** / **1.37×** |
| `chinese_qa`（`8,192` / `8,192` / `7,307` tok） | E2E (Decode), tok/s | 16.62 (16.63) | 未测 | **20.20** (**20.23**) | 16.14 (16.16) | 0.82× / **1.03×** |
| `multi_turn_tools` 第 1 轮（`214` / `214` / `210` tok） | 首字 TTFT, ms | **688.9** | 未测 | 1,068.1 | 1,104.6 | **1.55×** / **1.60×** |
| `multi_turn_tools` 第 1 轮（`214` / `214` / `210` tok） | E2E (Decode), tok/s | 21.60 (24.08) | 未测 | **25.65** (**29.71**) | 23.42 (26.59) | 0.84× / 0.92× |
| `multi_turn_tools` 末轮汇总（`184` / `117` / `182` tok） | 首字 TTFT, ms | **335.6** | 未测 | 1,515.8 | 492.7 | **4.52×** / **1.47×** |
| `multi_turn_tools` 末轮汇总（`184` / `117` / `182` tok） | E2E (Decode), tok/s | 23.21 (24.57) | 未测 | 21.51 (**30.31**) | **23.78** (26.13) | **1.08×** / 0.98× |
| 关闭投机单步基线（`W=1, T=0`，每步 1 tok） | E2E (Decode), tok/s | 15.78 (15.88) | 13.71 (13.79) | **18.80** (**19.01**) | 未测 (12.50) | 0.84× / **1.27×** *(Decode)* |
| `long_code_1k`（`1,024` / `3,072` tok，`T=0`） | 首字 TTFT, ms | 469.2 | 500.4 | 636.9 | **418.8** | **1.36×** / 0.89× |
| `long_code_1k`（`1,024` / `3,072` tok，`T=0`） | E2E (Decode), tok/s | **26.63** (**26.94**) | 21.37 (21.57) | 22.56 (22.86) | 25.48 (25.56) | **1.18×** / **1.05×** |
| `deep_math_proof`（`1,024` / `3,072` tok，`T=0`） | 首字 TTFT, ms | 549.5 | 519.2 | 677.0 | **499.5** | **1.23×** / 0.91× |
| `deep_math_proof`（`1,024` / `3,072` tok，`T=0`） | E2E (Decode), tok/s | 35.04 (35.68) | 33.13 (33.67) | **38.20** (**39.15**) | 32.60 (32.76) | 0.92× / **1.07×** |
| `structured_json_spec`（`1,024` / `3,072` tok，`T=0`） | 首字 TTFT, ms | 479.7 | 494.6 | 746.0 | **407.8** | **1.56×** / 0.85× |
| `structured_json_spec`（`1,024` / `3,072` tok，`T=0`） | E2E (Decode), tok/s | 22.93 (23.15) | 22.50 (22.73) | 24.82 (25.25) | **26.06** (**26.14**) | 0.92× / 0.88× |
| **长思考三题均值**（`T=0`） | 平均 TTFT, ms | 499.5 | 504.8 | 686.6 | **442.0** | **1.37×** / 0.88× |
| **长思考三题均值**（`T=0`） | 平均 E2E (Decode), tok/s | 28.20 (28.59) | 25.67 (25.99) | **28.53** (**29.09**) | 28.05 (28.15) | 0.99× / **1.01×** |
| **随机采样三题均值**（`T=1.0, top_p=0.95`） | 平均 E2E (Decode), tok/s | 24.22 (24.51) | 24.45 (24.76) | **28.43** (**28.96**) | 不支持 *(仅支持贪婪)* | **与 `W=1` 逐位一致** |

**关于权重的两部分精度**：Kimi K3.1 Pro（`2.78T` MoE）原始权重分两部分存储——384 个路由专家（约 `2.67T`）原生是 4-bit `MXFP4`，而注意力、共享专家及 `DSpark` 草稿模型等公共层（约 `111B`）原生是 16-bit `BF16`（KV 缓存统一为 `FP8`）。`SGLang (BF16)` 与 `Zero-CUDA Direct (BF16)` 均原样无损运行主模型原始权重（仅对提议用的 `DSpark` 草稿层做 `MXFP8` 量化）；`MXFP8` 模式则在启动加载时把这 `111B` 的 `BF16` 公共层在显存中原地转为 8-bit 块级 `MXFP8`，磁盘原始权重文件保持不变。

**思考档位说明**：上表前 5 项质量评测默认不传任何覆盖参数（`max` 最高思考档、`8,192` token 上限），此时 `W=24` 通过 `3/4` 项（`chinese_qa` 在 `<think>` 内思考 `8,170` token 后触及 `8,192` 上限，而 `W=1` 在 `8,102` token 自然结束并通过 `4/4`）。在与 SGLang 评测及桌面网关默认配置对齐的 `reasoning_effort = "high"` 档位下，`Zero-CUDA Direct (MXFP8)` **`4/4` 全过**——其中 `python_codegen` 达 **`48.02 tok/s` E2E（`48.90` Decode，首字 `772.7 ms`，较 SGLang 快 `1.29×`）**，`chinese_qa` 达 **`16.76 tok/s`（首字 `453.2 ms`，`5,930` token 自然结束）**，`multi_turn_tools` 末轮首字降至 **`291.5 ms`（快 `5.20× / 1.69×`）**。

### 2. 多流并发（`C=1 / 4 / 8 / 16 / 32`）中位 TTFT 与整批 E2E 吞吐

| 并发场景（每路生成 `512` tok） | 指标 | Zero-CUDA Direct (MXFP8) | Zero-CUDA Direct (BF16) | CUDA 对照版 (MXFP8, 2026-12-27) | SGLang (BF16) | Direct MXFP8 对比 CUDA / SGLang |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `C=1`（单路） | 整批 E2E, tok/s | 27.61 | 25.14 | **30.20** | 23.38 *(短输出)* / 28.05 *(长输出)* | 0.91× / 0.98× – **1.18×** |
| `C=1`（单路） | 中位 TTFT, ms | 544.0 | 551.8 | 641.7 | **416.4** | **1.18×** / 0.77× |
| `C=4`（4 路并发） | 整批 E2E, tok/s | 50.85 | **51.32** | 49.26 | 45.95 | **1.03×** / **1.11×** *(BF16 **1.12×**)* |
| `C=4`（4 路并发） | 中位 TTFT, ms | **897.1** | 1,031.1 | 1,556.8 | 1,498.4 | **1.74×** / **1.67×** |
| `C=8`（8 路并发） | 整批 E2E, tok/s | 65.65 | **68.59** | 60.07 | 49.89 | **1.09×** / **1.32×** *(BF16 **1.37×**)* |
| `C=8`（8 路并发） | 中位 TTFT, ms | 1,627.2 | 1,757.0 | 2,772.8 | **1,543.2** | **1.70×** / 0.95× |
| `C=16`（16 路并发） | 整批 E2E, tok/s | **95.80** | 95.30 | 87.36 | 未测 *(>8 内存溢出)* | **1.10×** / **1.92×** *(对比 SGLang C=8)* |
| `C=16`（16 路并发） | 中位 TTFT, ms | **2,950.2** | 3,217.2 | 5,202.9 | 未测 *(>8 内存溢出)* | **1.76×** / — |
| `C=32`（32 路并发） | 整批 E2E, tok/s | **130.85** | 未测 | 117.95 | 未测 *(>8 内存溢出)* | **1.11×** / **2.62×** *(对比 SGLang C=8)* |
| `C=32`（32 路并发） | 中位 TTFT, ms | **5,428.8** | 未测 | 10,100.2 | 未测 *(>8 内存溢出)* | **1.86×** / — |

### 3. 长上下文 TTFT、冷启动与系统占用

| 长上下文 / 系统指标 | Zero-CUDA Direct (MXFP8) | Zero-CUDA Direct (BF16) | CUDA 对照版 (MXFP8, 2026-12-27) | SGLang (BF16) | Direct MXFP8 对比 CUDA / SGLang |
| --- | ---: | ---: | ---: | ---: | ---: |
| `8K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | **12,249.8** (**668.7**) | 未测 | 20,235.4 (404.8) | 13,554.0 (604.3) | **1.65×** / **1.11×** |
| `8K` 同文档换问 TTFT（命中 `8,112 / 8,192` tok）, ms | 422.7 | 未测 | **372.5** | 537.0 | 0.88× / **1.27×** |
| `32K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | **49,618.7** (**660.4**) | 未测 | 81,691.5 (401.1) | 50,552.0 (648.2) | **1.65×** / **1.02×** |
| `32K` 同文档换问 TTFT（命中 `32,688 / 32,768` tok）, ms | **404.0** | 未测 | 20,766.7 | 547.0 | **51.40×** / **1.35×** |
| 16 机服务冷启动至 `/health` 就绪, s | 34.2 | 34.2 | **31.0** | 210 – 300 | 0.91× / **快 6.1× – 8.8×** |
| 1M KV 池常驻单节点最低可用内存, GiB | 9.42 – 10.55 | **9.46 – 10.69** | 8.87 – 10.18 | 5.10 | **多留 0.55 GiB** / **多留 4.3 – 5.6 GiB** |
| 单集群最大并发请求槽数（`128 GiB` 统一内存） | **64** | **64** | **64** | 8 | 1.00× / **8.0× 并发容量** |
| 持续满载主板供电最高温度, °C | **73.8 – 77.7** | 73.6 – 78.1 | 74.8 – 78.4 | 85.5 *(112K 过热中断)* | **低 0.7 °C** / **低 8 – 12 °C** |
| 16 机 AllReduce 全归约延迟（`14 KiB` BF16）, µs | **20.52** | **20.52** | **20.52** | 44.34 *(NCCL ~320)* | 1.00× / **快 2.16×** *(较 NCCL 快 15.6×)* |
| 运行时体积与原生协议栈 | **5.49 MiB（零 CUDA 库，3 接口）** | **5.49 MiB** | 15.3 MiB（3 接口） | ~18 GiB 容器（1 接口） | **轻量 2.79×** / **轻量 >3,300×** |
| 投机输出一致性（`W=1 == W=24`）与工具调用 | **6/6 SHA-256 · 15/15 工具** | **6/6 SHA-256** | 6/6 (`W=8`) · 15/15 | 仅支持贪婪 · 单接口 | **贪婪与随机采样严格逐位一致** |

> **口径说明**：**TTFT** 为客户端发出 HTTP 请求至收到首个非空流式 token（含思考流）的端到端耗时；**E2E** 为 `completion_tokens ÷ 请求总墙钟耗时`（含首字等待），括号内 **Decode** 为首字之后的纯解码速率 `(completion_tokens - 1) / (t_last - t_first)`；**整批 E2E** 为所有并发流总输出 token 数 ÷ 整批墙钟总耗时。

---

## 核心架构与工程设计

1. **Zero-CUDA Direct-Blackwell 硬件直驱运行时（`OpenRM/UVM + GPFIFO + QMD v5.0 + MMIO 门铃`）**
   离线编译全部 `284` 个 `sm_121a` 内核（`nvcc --cudart none --cubin`，零栈帧、零寄存器溢出，逐核校验 `ACQBULK -> PREEXIT` 依赖启动头），打包为仅 `5.49 MiB` 的独立映像，并在运行期自动适配 OpenRM `580.196.07`（`368 B` GPFIFO）与 `620.73.04`（`376 B` GPFIFO）两种内核驱动 ABI。整轮前向的 419 个集合通信分段全部预录进 GPFIFO，每完成一段 RDMA 即由主机向前推进一步 `GPPut` 并敲击用户态 MMIO 门铃（整图重放开销仅 `2.38 µs`，GPU 侧零主机信号量轮询）。
2. **64 口 200GbE ConnectX-7 原生 RoCEv2 集合通信（16 机全归约仅 `20.52 µs`）**
   直接通过 `libibverbs` 驱动每台机器的 4 个 200GbE 网口（8 机交换机岛内双口 + 跨岛直连 DAC 双口），以 2 跳与 3 跳拓扑归约替代 16 跳 NCCL 环网（`~320 µs`），配合 `SP=16` 序列并行预填充（`>= 96` 行）与 `>= 256` 行岛内紧凑 MLA KV 广播，大幅压缩大块预填耗时。
3. **单块 `DSpark` + 词法树投机验证与双后端共存**
   由 16 路分片的五层 `DSpark`（草稿步仅 `3.9 ms`）、提示词匹配与参数化后缀自动机联合生成最多 `W=24` 节点的候选树（`C=4` 自动收紧为 `W=6`、`C >= 8` 为 `W=4`），在贪婪（`T=0`）与固定种子随机采样（`T=1.0, top_p=0.95`）下均与 `W=1` 逐位 SHA-256 对齐。同一份代码支持并行构建 `BACKEND=direct`（输出至 `build/`）与 `BACKEND=cuda`（输出至 `build/cuda-ref/`），启动期可通过 `--dense-mxfp8` 与 `--bf16-dense` 一键切换精度。
4. **1M 分片 KV 池、页内细粒度前缀快照与三套原生 Agent 接口**
   在每个 8 机交换机岛内分片存储 MLA KV 页（每节点仅 `5.20 KB/tok`），配合 KDA 增量日志回放、支持 `cache_salt` 租户隔离的页内细粒度基数树前缀快照与 HTTP 滑动窗口微批合并；内置服务端原生实现 OpenAI Chat、OpenAI Responses 与 Anthropic Messages 三套协议，完整覆盖流式并行工具调用、对话中途 `system` 消息与 JSON Schema 结构化语法约束（`15/15` 实机工具验收通过）。

---

## Zero-CUDA Direct-Blackwell 硬件直驱架构

```mermaid
flowchart LR
  HTTP["s16-serve C++20 HTTP/SSE (Chat, Messages, Responses)"] --> RUN["libs16_fast.so 直驱引擎 (5.49 MiB, 零 CUDA 库)"]
  RUN --> CUBIN["284 个离线 sm_121a 内核 (ACQBULK -> PREEXIT, 零溢出)"]
  RUN --> RM["OpenRM / UVM ioctl (自适应 580.196.07 与 620.73.04)"]
  RM --> MEM["RM 0x3e 缓存权重/KV + RM 0x71 一致性 RDMA 通信区"]
  CUBIN --> FIFO["4,096 槽用户态 GPFIFO + QMD v5.0 指令图"]
  FIFO --> BELL["主机步进 GPPut + 用户态 MMIO 门铃"]
  BELL <-->|"单步 419 段分段推进, GPU 零空转"| RDMA["64 口 200GbE libibverbs RoCEv2 (20.52 us AR16)"]
  BELL --> GPU["GB10 sm_121a Tensor Core 与 273 GB/s 统一内存"]
```

| 执行栈层级 | Zero-CUDA Direct（`BACKEND=direct`，默认） | CUDA 对照后端（`BACKEND=cuda`） | SGLang 容器基线 |
| --- | --- | --- | --- |
| 运行时 GPU / 语言依赖 | **零 `libcuda` / `libcudart` / Python**（直调 `/dev/nvidiactl`、`/dev/nvidia0`、`/dev/nvidia-uvm` `ioctl`） | `libcuda.so.1` + 静态 `libcudart`（零 Python） | Python + PyTorch + FlashInfer + Triton + CUDA |
| 算子封装与硬件提交 | `284` 个离线 `sm_121a` cubin -> `QMD v5.0`（`ACQBULK -> PREEXIT`）+ `4,096` 槽用户态 `GPFIFO` | `.nv_fatbin` + `cudaGraphLaunch`（`WholePassGraph`） | Python 调度器 + 拆分 CUDA Graph + JIT 缓存 |
| GPU <-> RDMA 集合通信交接 | `QMD RELEASE0` 完成字 + **CPU 步进 `GPPut` 与用户态 MMIO 门铃**（GPU 零自旋等待） | `WholePassGraph` + GPU 门铃核轮询主机 `cpu_done_seq` | Python / 自定义 Verbs / NCCL 流同步屏障 |
| `GB10` 统一内存映射 | `RM 0x3e` 设备可缓存权重/KV（`2 MiB` 弹性页块）+ 一致性 `RM 0x71`（`gpuCachingType=0`）RDMA 通信区 | `cudaMalloc` + `cudaHostAlloc` 锁页通信区 | PyTorch 缓存分配器（最低余量仅 `5.10 GiB`） |
| 驱动 ABI 适配与部署体积 | 运行期自动识别 OpenRM `580.196.07`（`368 B`）与 `620.73.04`（`376 B`）· **`5.49 MiB`** | 依赖驱动 `libcuda.so.1` · `15.3 MiB`（`build/cuda-ref/`） | 容器镜像 · `~18 GiB` |

---

## 集群部署架构

![16 台 DGX Spark 双岛 200GbE 物理拓扑与多模型推理部署架构](docs/deployment-architecture.zh-CN.svg)

- **双岛交换机 + 8 条跨岛 200GbE 直连（共 `2 TiB` 统一内存、`32` 个物理口 / `64` 个双轨 RoCEv2 HCA）**：A 岛 8 台 DGX Spark（`spark-00 .. spark-07`，每台 `128 GiB` `GB10`）通过 `P0` 口接 Switch A（`CRS804-4DDQ`），B 岛 8 台（`spark-08 .. spark-15`）通过 `P0` 口接 Switch B。**两台交换机之间不拉上联线**，而是把全部 16 台机器的第二个 200GbE 口（`P1`）用 8 根 QSFP56 铜缆一一跨岛直连（双向跨岛带宽 `1.6 Tb/s`），彻底避开交换机级联瓶颈。
- **单头节点回环接入（`Rank 0` + 15 台无端口 Worker）**：全集群仅 **Rank 0（`spark-07`）** 在本机回环监听推理端口（裸金属 `s16-serve` 为 `127.0.0.1:8199`，容器引擎为 `:8000`）；其余 15 台 Worker 不开放任何 HTTP 端口，由 Rank 0 通过 2 跳有线 RDMA 控制环（`spark-07 → A 岛 + 直连对端 spark-11 → B 岛`）锁步驱动。控制机（`macOS` / `Linux`，本机零权重占用）经 SSH 回环隧道（`:18199` / `:18016`）与本地 `127.0.0.1:18017` 统一网关（内置联网检索 MCP）统一对接 `Claude Code`、`Orca`、`Codex` 与 `OpenCode`。
- **本地 NVMe 多模型只读共存与无损热切换**：多套 1M 上下文权重同时只读保存在各节点本地 NVMe 上，通过 `fleet.lock` 空闲检查安全互斥切换、不删改任何磁盘权重——既运行占满 16 台 `TP=16` 全群的模型（`spark16-fast` Zero-CUDA Direct **Kimi K3.1 Pro**，以及 SGLang 版 **Kimi K3.1 Pro**、**GLM-5.4**、**DeepSeek V4.1 Flash**），也按算子头数约束在图中高亮的 8 台跨岛 200GbE 闭环上运行 `TP=8` 模型（Mistral 5 修改版 vLLM **NemoChonk-Flash-422B** + `MTP-3`，`7.60M` token `fp8_ds_mla` KV 池）。

---

## 快速开始

```bash
# 1. 运行本机单测与模拟器（macOS 或 Linux ARM64 均可，无需 GPU）
make test-all
python3 -m sim.s16sim.cli hindcast

# 2. 在 GB10 上构建并审计默认 Zero-CUDA Direct 后端（build/）与 CUDA 对照后端（build/cuda-ref/，需离线 CUDA 13.0+ 工具链）
make -j8 BACKEND=direct gpu audit && make BACKEND=direct check-direct
make -j8 BACKEND=cuda gpu

# 3. 启动 16 机集群（Rank 0 监听 127.0.0.1:8199；Rank 1..15 不开放任何 HTTP 端口）
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8   # 启动期在线转 MXFP8 公共层
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense    # 原样无损 BF16 公共层

# 4. 优雅停止集群
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

也可通过环境变量 `S16_BACKEND=direct|cuda` 与 `S16_DENSE_PRECISION=mxfp8|bf16` 选择后端与公共层精度。

| 客户端 | 接口地址 | 协议 |
| --- | --- | --- |
| Claude Code | `http://127.0.0.1:8199` | Anthropic `/v1/messages`、`/v1/messages/count_tokens` |
| Orca / OpenCode / OpenAI SDK | `http://127.0.0.1:8199/v1` | OpenAI `/v1/chat/completions`、`/v1/models` |
| Codex | `http://127.0.0.1:8199/v1` | OpenAI `/v1/responses`（`wire_api = "responses"`） |

---

## 文档导航

[Direct 硬件直驱架构](docs/direct-blackwell.md) · [16 机实测验收日志](docs/direct-qualification.md) · [Roofline 与基线账本](docs/roofline-and-targets.md) · [系统架构](docs/architecture.md) · [Kimi K3.1 数学规范](docs/kimi-k31-math.md) · [RoCEv2 集合通信](docs/k2k8-roce-collectives.md) · [无损投机解码](docs/speculative-tree-dspark.md) · [集群运维手册](docs/running-spark16.md) · [验收指南](docs/parity-and-qualification.md) · [实证经验总结](docs/proven-ops-lessons.md)
