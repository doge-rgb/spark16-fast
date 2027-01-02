# spark16-fast

[English](README.md) | **简体中文**

`spark16-fast` 在 16 台 NVIDIA DGX Spark 上运行 Kimi K3.1 Pro（`2.78T` MoE，激活参数 `104B`）和 DSpark。默认的 Zero-CUDA Direct-Blackwell 后端通过 HTTP/SSE 提供 Chat Completions、Messages 和 Responses 接口，运行时无需 Python、PyTorch、NCCL 或 CUDA 运行库。

## 16 台 DGX Spark Zero-CUDA Direct 端到端实测（2027-01-02）

`spark16-fast` 在 **1,031,168 个 token** 的上下文中完成了冷、热两次三针检索，求和与求差结果均准确。冷预填充的首 token 延迟（TTFT）为 **26 分 20.2 秒**。更换问题后复用了 `99.992%` 的输入，TTFT 降至 **530.9 ms**。在这一上下文深度下，两次请求的解码速度分别为 `16.63` 和 `16.36 tok/s`。

全程使用同一组 16 个 GB10 服务进程，每台机器配备 `128 GiB` 统一内存，集群启用 64 条 ConnectX-7 RoCEv2 链路，GPC 频率上限为 `2,200 MHz`。启动时指定 `--dense-mxfp8 --max-slots 32`，未通过环境变量覆盖调优参数。详见[验收记录与构建哈希](docs/direct-qualification.md)和 [SGLang 基线](docs/roofline-and-targets.md#2-measured-sglang-baselines-on-spark16-ordered-newest-first)。

下表仅在双方都有实测值时加粗较优的结果。延迟倍数为 SGLang 耗时除以 `spark16-fast` 耗时，吞吐倍数为 `spark16-fast` 的 E2E 吞吐量除以 SGLang 的 E2E 吞吐量。按 Decode 比较的项目另行标注。横线表示无可比实测值。

### 1. 单流首 token 延迟与吞吐（`C=1`）

质量测试的输出 token 数按 `spark16-fast` / SGLang 的顺序列出。默认思考强度为 `max`，工具调用末轮复用了前缀缓存。

三道解码测试题中，`spark16-fast` 每题生成 `1,024` 个 token，开启投机解码的 SGLang 每题生成 `3,072` 个。`spark16-fast` 在 `max` 和 `high` 质量测试结束后立即开始解码测试，此时 VRM 温度为 `78–79 °C`。

| 单流任务 | 指标 | spark16-fast (MXFP8) | SGLang (BF16) | 对比 SGLang |
| --- | --- | ---: | ---: | ---: |
| `python_codegen` (`high`, 2,712 / 4,384 tok) | TTFT, ms | **522.4** | 825.7 | 1.58× |
| `python_codegen` (`high`, 2,712 / 4,384 tok) | E2E (Decode), tok/s | **64.30** (**65.25**) | 37.31 (37.60) | 1.72× |
| `python_codegen` (`max`, 5,055 / 4,384 tok) | TTFT, ms | **518.7** | 825.7 | 1.59× |
| `python_codegen` (`max`, 5,055 / 4,384 tok) | E2E (Decode), tok/s | **58.35** (**58.77**) | 37.31 (37.60) | 1.56× |
| `math_reasoning` (`max`, 2,956 / 3,851 tok) | TTFT, ms | **441.3** | 719.7 | 1.63× |
| `math_reasoning` (`max`, 2,956 / 3,851 tok) | E2E (Decode), tok/s | **52.84** (**53.32**) | 32.76 (33.00) | 1.61× |
| `chinese_qa` (`max`, 8,192 / 7,307 tok) | TTFT, ms | **378.7** | 586.0 | 1.55× |
| `chinese_qa` (`max`, 8,192 / 7,307 tok) | E2E (Decode), tok/s | **29.34** (**29.38**) | 16.14 (16.16) | 1.82× |
| `multi_turn_tools` 首轮 (`max`, 214 / 210 tok) | TTFT, ms | **664.0** | 1,104.6 | 1.66× |
| `multi_turn_tools` 首轮 (`max`, 214 / 210 tok) | E2E (Decode), tok/s | **44.45** (**52.54**) | 23.42 (26.59) | 1.90× |
| `multi_turn_tools` 末轮 (`max`, 118 / 182 tok) | TTFT, ms | **275.1** | 492.7 | 1.79× |
| `multi_turn_tools` 末轮 (`max`, 118 / 182 tok) | E2E (Decode), tok/s | **41.72** (**45.82**) | 23.78 (26.13) | 1.75× |
| 三题均值 `W=1, T=0` | E2E (Decode), tok/s | 21.65 (**21.84**) | — (12.50) | 1.75× (Decode) |
| `long_code_1k` (`W=24, T=0`) | TTFT, ms | 461.5 | **418.8** | 0.91× |
| `long_code_1k` (`W=24, T=0`) | E2E (Decode), tok/s | **35.00** (**35.52**) | 25.48 (25.56) | 1.37× |
| `deep_math_proof` (`W=24, T=0`) | TTFT, ms | **481.7** | 499.5 | 1.04× |
| `deep_math_proof` (`W=24, T=0`) | E2E (Decode), tok/s | **48.42** (**49.50**) | 32.60 (32.76) | 1.49× |
| `structured_json_spec` (`W=24, T=0`) | TTFT, ms | 477.7 | **407.8** | 0.85× |
| `structured_json_spec` (`W=24, T=0`) | E2E (Decode), tok/s | **36.02** (**36.60**) | 26.06 (26.14) | 1.38× |
| 三题均值 `W=24, T=0` | TTFT, ms | 473.7 | **442.0** | 0.93× |
| 三题均值 `W=24, T=0` | E2E (Decode), tok/s | **39.81** (**40.54**) | 28.05 (28.15) | 1.42× |
| 三题均值 `W=24, T=1.0, top_p=0.95` | E2E (Decode), tok/s | 35.92 (36.51) | — | — |

原始权重中的 `896` 个路由专家（`top_k=16`，约 `2.67T` 参数）以 `MXFP4` 存储，共享层（约 `111B` 参数）以 `BF16` 存储。SGLang 与 `--bf16-dense` 保留共享层的 `BF16` 精度，`--dense-mxfp8` 则在启动时将输出头以外的共享投影在内存中按每 32 个元素一组转为 `MXFP8`，主模型输出头（LM-head）仍保留无损 `BF16`。

### 2. 多流并发（每路生成 512 个 token）

`C=1` 时，`spark16-fast` 的解码速度为 `39.30 tok/s`。SGLang 最高测到 `C=8`，因此 `C=16` 和 `C=32` 的吞吐倍数均以 SGLang 在 `C=8` 时的 `49.89 tok/s` 为参照。

| 并发数 | 指标 | spark16-fast (MXFP8) | SGLang (BF16) | 对比 SGLang |
| --- | --- | ---: | ---: | ---: |
| `C=1` | 整批 E2E, tok/s | **38.03** | 23.38（短）/ 28.05（长） | 1.36×–1.63× |
| `C=1` | 中位 TTFT, ms | 460.4 | **416.4** | 0.90× |
| `C=4` | 整批 E2E, tok/s | **69.48** | 45.95 | 1.51× |
| `C=4` | 中位 TTFT, ms | **1,058.4** | 1,498.4 | 1.42× |
| `C=8` | 整批 E2E, tok/s | **87.99** | 49.89 | 1.76× |
| `C=8` | 中位 TTFT, ms | 1,609.8 | **1,543.2** | 0.96× |
| `C=16` | 整批 E2E, tok/s | 122.95 | — | 2.46× (`C=8`) |
| `C=16` | 中位 TTFT, ms | 2,538.8 | — | — |
| `C=32` | 整批 E2E, tok/s | 153.00 | — | 3.07× (`C=8`) |
| `C=32` | 中位 TTFT, ms | 3,106.4 | — | — |

### 3. 长上下文 TTFT、冷启动与系统占用

热请求只更换问题，每次有 80 个 token 未命中缓存。上下文长度和缓存命中数均为 `spark16-fast` 的数据。未启用温控限速的 SGLang 在 `112,640` 个 token 处触发 `85.5 °C` 的 VRM 过热保护。`spark16-fast` 在 `1M` 冷、热两次请求中的 VRM 峰值为 `77.7 °C`。

| 长上下文与系统指标 | spark16-fast (MXFP8) | SGLang (BF16) | 对比 SGLang |
| --- | ---: | ---: | ---: |
| `8K` 冷预填充 TTFT, ms (tok/s)，`8,192` tok | **11,010.3** (**744.0**) | 13,554.0 (604.3) | 1.23× |
| `8K` 换问 TTFT, ms（复用 `8,112 / 8,192`） | **373.3** | 537.0 | 1.44× |
| `32K` 冷预填充 TTFT, ms (tok/s)，`32,768` tok | **38,028.0** (**861.7**) | 50,552.0 (648.2) | 1.33× |
| `32K` 换问 TTFT, ms（复用 `32,688 / 32,768`） | **380.4** | 547.0 | 1.44× |
| `65K` 冷预填充 TTFT, ms (tok/s)，`65,536` tok | **78,309.3** (**836.9**) | 99,161.9 (660.9) | 1.27× |
| `65K` 换问 TTFT, ms（复用 `65,456 / 65,536`） | **391.2** | 527.0 | 1.35× |
| `1M` 冷预填充 TTFT, ms (tok/s)，`1,031,168` tok | 1,580,156.1 (652.6) | 过热停机 | — |
| `1M` 换问 TTFT, ms（复用 `1,031,088 / 1,031,168`） | 530.9 | — | — |
| 16 机冷启动至就绪, s | **44.5** | 210–300 | 4.72×–6.74× |
| 单节点最低 `MemAvailable`, GiB | **10.48** | 5.10 | +5.38 GiB |
| 实测最高并发数 | **32** | 8 | 4.00× |
| `C=32` VRM 峰值, °C | 81.6 | — | — |
| `libs16_fast.so`, MiB | 6.28 | — | — |

TTFT 从客户端发出 HTTP 请求开始计时，直到收到首个非空流式 token，含思考内容。E2E 为输出 token 数除以请求总耗时。Decode 按 `(completion_tokens - 1) / (t_last - t_first)` 计算。整批 E2E 为所有并发流的输出 token 总数除以整批总耗时。

---

## Roofline 分析

GPC 频率上限为 `2,200 MHz` 时，16 台 GB10 的 LPDDR5X 持续带宽合计为 `3.92 TB/s`。模型按 MXFP8×MXFP4 或 MXFP8×MXFP8 算力 `3.42 PFLOPS`、BF16 算力 `1.71 PFLOPS` 和单向跨岛带宽 `1.6 Tb/s` 估算。每个 token 需要 `208.71 GFLOPs` 的矩阵运算，另有 24 层稀疏 MLA 的 DSA 索引开销。`M=1` 时，负载较高的岛上每台机器约需读取 `5.83 GB` 数据。

![16 台 DGX Spark GB10 Roofline 理论上限与实测折线对比](docs/roofline-analysis.zh-CN.svg)

| 场景 | 估算上限 | 实测 | 达成率 | 主要限制 |
| --- | --- | --- | ---: | --- |
| 贪婪解码 `C=1, W=1` | 33–37 tok/s | 21.84 Decode / 21.65 E2E tok/s | 59%–66% | 权重读取、专家负载不均及 371 段集合通信延迟 |
| 贪婪解码 `C=1, W=24` | 75–110 tok/s | 40.54 Decode / 39.81 E2E tok/s | 37%–54% | 验证成本及每步平均输出 3.535 个 token |
| 并发 `C=1 / 4 / 8 / 16` | — | 38.03 / 69.48 / 87.99 / 122.95 tok/s | — | 每槽树节点上限及验证开销 |
| 并发 `C=32` | 320–470 tok/s | 153.00 tok/s，中位 TTFT 3,106.4 ms | 33%–48% | 每棵树最多 2 个节点，VRM 在 81.6 °C 触发限速 |
| `32K` 冷预填充 | 4,000–6,500 tok/s | 38.03 s，861.7 tok/s | 13%–22% | RS16 归约散射、路由下投影的主机中转及 FFN 计算 |
| `1M` 冷预填充（1,031,168 个 token） | VRM 温控下 2,800–4,300 tok/s | 26.34 min（1,580.2 s），652.6 tok/s | 15%–23% | 每块固定开销、DSA 打分与 MLA 所有者节点通信 |
| `32K` 换问（新增 80 个 token） | 180–250 ms | 380.4 ms | 47%–66% | 前缀恢复及后缀预填充 |
| 单机最低可用统一内存 | 每机 128 GiB | 可用 10.48–10.67 GiB | — | 常驻 1,049,600 个 token 的 KV 池 |

单流解码达成率按 Decode 计算。上下文长度为 `1M` 时，冷、热两次请求的实测 TTFT 之比为 `2,976.2×`。硬件模型详见 [Roofline 与基线](docs/roofline-and-targets.md)。

### 剩余物理优化空间

1. 降低 RS16 归约散射和前馈网络（FFN）在每个预填充块上的固定开销。
2. 提高多块草稿的接受率，使每步平均输出达到 `E[τ] > 3.55` 个 token，同时保持贪婪解码和固定种子采样的输出逐位一致。
3. 当上下文超过 `65K`、可见数据超出单包字典容量时，让 MLA 所有者节点的计算与通信重叠。

---

## 核心架构与工程设计

1. **硬件直驱。** CUDA `13.0.88` 离线编译 `340` 个函数，`6.28 MiB` 的引擎库打包了 `337` 个 `sm_121a` 内核入口，栈帧和寄存器溢出均为零。运行时通过 OpenRM/UVM 的 `ioctl`、用户态 `GPFIFO`、QMD v5.0 和 MMIO 门铃提交任务，兼容 OpenRM `580.196.07` 与 `620.73.04`。验收前后对同一组 16 个进程的 `/proc/<pid>/maps` 检查均未发现 CUDA 库映射。
2. **权重布局。** 每个 8 机岛在启动时将原始分片从 `EP=8 / MoE-TP=2` 原地重排为 `EP=2 / MoE-TP=8`。分片 MLA `Q-A` 每机节省 `0.50 GiB`。引擎只读加载 `Kimi-K3.1-Pro-DERISKED-v2`（`85018f0b8b8724ae033e283a58e4562b7b6e2584`）和 `Kimi-K3.1-Pro-DSpark`（`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`）。
3. **投机解码。** DSpark 从稀疏 MLA 层 `{75, 79, 83, 87, 91}` 取值，结合条件置信度选择前缀闭合的验证树。贪婪与固定种子采样的 6 组 `W=1` 和 `W=24` 输出 SHA-256 均一致。
4. **通信与服务。** 引擎通过 `libibverbs` 执行 RoCEv2 集合通信，在岛内分片管理 KV，并用 `cache_salt` 隔离前缀快照。C++20 服务端支持 `10 s` SSE 心跳及带鉴权的 `GET /v1/requests` 和 `POST /v1/cancel`。取消一个正在预填充的请求（`195,177` 个 token）耗时 `19 ms`。

---

## Zero-CUDA Direct-Blackwell 硬件直驱架构

```mermaid
flowchart LR
  HTTP["s16-serve C++20 HTTP/SSE (Chat, Messages, Responses)"] --> RUN["libs16_fast.so 直驱引擎 (6.28 MiB, 零 CUDA 库)"]
  RUN --> CUBIN["337 个离线 sm_121a 内核入口 (ACQBULK -> PREEXIT, 零溢出)"]
  RUN --> RM["OpenRM / UVM ioctl (自适应 580.196.07 与 620.73.04)"]
  RM --> MEM["RM 0x3e 缓存权重/KV + RM 0x71 一致性 RDMA 通信区"]
  CUBIN --> FIFO["4,096 槽用户态 GPFIFO + QMD v5.0 指令图"]
  FIFO --> BELL["主机步进 GPPut + 用户态 MMIO 门铃"]
  BELL <-->|"单步解码 371 段分段推进, GPU 零空转"| RDMA["64 口 200GbE libibverbs RoCEv2 (14 KiB AR16)"]
  BELL --> GPU["GB10 sm_121a Tensor Core 与 273 GB/s 统一内存"]
```

| 执行栈层级 | Zero-CUDA Direct（`BACKEND=direct`，默认） | CUDA 对照后端（`BACKEND=cuda`） | SGLang 容器基线 |
| --- | --- | --- | --- |
| 运行时 GPU / 语言依赖 | 零 `libcuda` / `libcudart` / Python（直调 `/dev/nvidiactl`、`/dev/nvidia0`、`/dev/nvidia-uvm` `ioctl`） | `libcuda.so.1` + 静态 `libcudart`（零 Python） | Python + PyTorch + FlashInfer + Triton + CUDA |
| 算子封装与硬件提交 | `337` 个离线 `sm_121a` 内核入口 -> `QMD v5.0`（`ACQBULK -> PREEXIT`）+ `4,096` 槽用户态 `GPFIFO` | `.nv_fatbin` + `cudaGraphLaunch`（`WholePassGraph`） | Python 调度器 + 拆分 CUDA Graph + JIT 缓存 |
| MoE 与注意力切分 | 启动期在线 `EP=2 / MoE-TP=8`（每岛 448 专家，`I=384`）+ 分片 MLA `Q-A`（可选 `EP=1/TP=16`） | 同套引擎代码（`build/cuda-ref/`） | 静态 `EP=8 / MoE-TP=2` + 全卡复制 `Q-A` |
| GPU <-> RDMA 集合通信交接 | `QMD RELEASE0` 完成字 + CPU 步进 `GPPut` 与用户态 MMIO 门铃（GPU 零自旋等待） | `WholePassGraph` + GPU 门铃核 | Python / 自定义 Verbs / NCCL 流同步屏障 |
| `GB10` 统一内存映射 | `RM 0x3e` 缓存权重/KV + 一致性 `RM 0x71`（`gpuCachingType=0`）RDMA 通信区（最低余量 `>= 10.48 GiB`） | `cudaMalloc` + `cudaHostAlloc` 锁页通信区 | PyTorch 缓存分配器（最低余量仅 `5.10 GiB`） |

---

## 集群部署架构

![16 台 DGX Spark 双岛 200GbE 物理拓扑与多模型推理部署架构](docs/deployment-architecture.zh-CN.svg)

- **双岛 200GbE 网络。** 16 台机器共有 `2 TiB` 统一内存和 32 个物理端口，提供 64 条 RoCEv2 链路。每个岛的 8 台机器通过 `P0` 连接各自岛内的 `CRS804-4DDQ` 交换机。8 条 QSFP56 铜缆通过 `P1` 将两岛节点一一配对直连，单向跨岛带宽为 `1.6 Tb/s`，两台交换机之间无需上联线。
- **局域网直连**。启动脚本默认让 Rank 0 在 `0.0.0.0:8199` 监听并使用 API 密钥鉴权。客户端直接访问头节点的局域网地址。其余 15 台 Worker 不开放 HTTP 端口，通过有线 RDMA 网络接收指令。仅限本机访问时使用 `--loopback-only`。
- **模型切换。** 每台机器的本地 NVMe 只读存放多套权重。部署环境通过 `fleet.lock` 确认集群空闲后，可在 16 机部署（Direct 或 SGLang 上的 Kimi K3.1 Pro、GLM-5.4、DeepSeek V4.1 Flash 和 MAGI-2 482B）与 8 机 `TP=8` 分组（NemoChonk-Flash-422B）之间切换。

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
# 先将 API 密钥安全地导出为 S16_KEY。仅在可信局域网中开放 HTTP。
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --dense-mxfp8   # 启动期在线转 MXFP8 公共投影
./scripts/cluster_start.sh --backend direct --config scripts/cluster16.conf.example --apply-gpc-cap --bf16-dense    # 原样无损 BF16 公共层

# 4. 优雅停止集群
./scripts/cluster_stop.sh --config scripts/cluster16.conf.example
```

也可通过环境变量 `S16_BACKEND=direct|cuda`、`S16_DENSE_PRECISION=mxfp8|bf16`、`S16_MOE_EP1_TP16=0|1`、`S16_MLA_QA_SHARD=1|0` 与 `S16_LMHEAD_BF16=1|0` 调整后端、精度与并行布局。

| 客户端 | 接口地址 | 协议 |
| --- | --- | --- |
| Claude Code | `http://<rank-0-host>:8199` | Anthropic `/v1/messages`、`/v1/messages/count_tokens` |
| Orca / OpenCode / OpenAI SDK | `http://<rank-0-host>:8199/v1` | OpenAI `/v1/chat/completions`、`/v1/models` |
| Codex | `http://<rank-0-host>:8199/v1` | OpenAI `/v1/responses`（`wire_api = "responses"`） |

---

## 文档导航

[Direct 硬件直驱架构](docs/direct-blackwell.md) · [16 机实测验收日志](docs/direct-qualification.md) · [Roofline 与基线账本](docs/roofline-and-targets.md) · [系统架构](docs/architecture.md) · [Kimi K3.1 数学规范](docs/kimi-k31-math.md) · [RoCEv2 集合通信](docs/k2k8-roce-collectives.md) · [无损投机解码](docs/speculative-tree-dspark.md) · [集群运维手册](docs/running-spark16.md) · [验收指南](docs/parity-and-qualification.md) · [实证经验总结](docs/proven-ops-lessons.md)
