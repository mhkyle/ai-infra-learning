# GPU 性能与常见问题

> 阶段 1 · 性能直觉补充笔记

| 项目 | 说明 |
| --- | --- |
| 对应阶段 | [阶段 1](../RoadMap.md#phase-1) |
| 目标 | 用 6 个问题串起 block/warp、shared memory、显存带宽、SM/HBM/NVLink、规格表与瓶颈判断 |
| 前置知识 | [GPU 硬件基础](GPU-hardware.md) 的 SM / HBM 小节 |
| 参考架构 | 以 H100 SXM、A100 为主；消费卡只用于对比 |
| 说明 | 具体规格以 NVIDIA 官方 datasheet 为准；文中数字用于建立量级直觉 |

本文是一份「性能直觉」问答集：每个问题先给一句话答案，再展开原理、表格或图示，最后收束成可复述的结论。

## 目录

- [Q1：为什么 Block size 通常是 32 的倍数？](#q1)
- [Q2：为什么 Shared Memory 可以减少 Global Memory 访问？](#q2)
- [Q3：为什么推理场景经常先看显存带宽而不是只看峰值算力？](#q3)
- [Q4：SM、HBM、NVLink 对调度和性能有什么影响？](#q4)
- [Q5：如何读懂 GPU 规格表？](#q5)
- [Q6：compute-bound 与 memory-bound 的典型表现是什么？](#q6)
- [一页速记](#summary)
- [参考资料](#references)

---

<a id="q1"></a>

## Q1：为什么 Block size 通常是 32 的倍数？

> **一句话答案：** 因为 **Warp（32 线程）是 GPU 硬件调度和资源分配的最小单位**。block 会被切成若干个 warp，不是 32 的倍数就会产生「残缺 warp」：资源按整 warp 付，算力却只用了一部分。

### 1.1 硬件执行的基本事实

Block 是程序员指定的线程集合，硬件按 32 个线程切成 `ceil(blockDim.x / 32)` 个 warp，Warp Scheduler 以 warp 为单位发射指令：

```mermaid
flowchart TB
    B["Block: blockDim = 100"] --> W0["Warp 0<br/>线程 0-31<br/>32/32 lane 有效"]
    B --> W1["Warp 1<br/>线程 32-63<br/>32/32 lane 有效"]
    B --> W2["Warp 2<br/>线程 64-95<br/>32/32 lane 有效"]
    B --> W3["Warp 3<br/>线程 96-99<br/>4/32 lane 有效<br/>28 lane 空转"]
    W0 --> R["资源按 4 个整 warp 分配<br/>有效算力 100/128 ≈ 78%"]
    W1 --> R
    W2 --> R
    W3 --> R
```

关键点：**Warp 是固定的 32 lane，不存在 20 线程的 warp**。`blockDim = 100` 时，硬件实际创建 4 个 warp，最后一个只有 4 个线程有效。

### 1.2 残缺 warp 的资源账

那 28 个空转 lane **依然占用资源**：

- **寄存器**：寄存器按线程分配，但配额以 warp 为单位预留；即使只有 4 个 lane 活跃，整个 warp 的寄存器配额仍被占用。
- **调度**：残缺 warp 仍要参与调度，Warp Scheduler 仍要为它发射指令。
- **执行**：SIMT 执行时，inactive lane 被 predication 屏蔽，但指令周期不会因此缩短。

| 维度 | 满 warp（32 的倍数） | 残缺 warp |
| --- | --- | --- |
| 调度开销 | 每 warp 一次发射，lane 利用率高 | 同样一次发射，只干一部分活 |
| 寄存器占用 | 充分利用 | 空 lane 照样占寄存器配额 |
| 访存合并 | 32 lane 合并成少量事务 | 同样按 warp 发事务，有效带宽利用率低 |
| Occupancy | 按 warp 数计算 | 残缺 warp 拉低每 block 的有效线程密度 |

所以 `blockDim = 100` 相比 `blockDim = 96` 或 `128`：**没有任何收益，只有浪费**。硬件层面 warp 不可再分，编译器和运行时也不会帮你「省」出那 28 个 lane。

### 1.3 为什么是 32 这个数

- **SIMT 设计的历史选择**：NVIDIA 从 G80（2006）起把 32 线程定为 SIMT 执行宽度，之后所有架构沿用，成为生态事实标准（PTX 语义、指令缓存、记分板都按 warp 设计）。
- **与访存粒度天然对齐**：32 lane × 4 B（float）= **128 B**，正好是一条 cache line / 一个内存事务的大小。完美合并（coalescing）要求线程访问连续内存，32 是理想宽度。
- **上下文切换代价**：warp 越多，调度器状态越多；32 是延迟隐藏能力与硬件复杂度之间的平衡点。

> **对比：** AMD GCN 架构使用 wave64；RDNA 架构同时支持 wave32 和 wave64。不要把「AMD 的 wavefront 就是 64」套到所有 AMD GPU 上。

### 1.4 实际经验

```cuda
// 常见选择及其理由
blockDim = 256;   // 8 个 warp，现代架构的甜点值：占用率高 + 调度开销适中
blockDim = 128;   // 4 个 warp，寄存器压力大时的选择
blockDim = 1024;  // 最大 block 尺寸；注意每 SM 能驻留的 block 数有限
blockDim = 32;    // 极小 block，仅在 warp-level 编程等特定场景使用

// 反例：永远避免
blockDim = 100;   // 4 个 warp 的资源，3.125 个 warp 的算力
```

**例外场景**：只有当你刻意做「每 warp 处理一个数据项」的映射（如 warp-level 聚合、warp shuffle 编程），才用 `blockDim = 32`；此时倍数关系依然成立，只是 block 本身就一个 warp。

### 1.5 常见误区

- ❌ **「`blockDim = 100` 只是少几个线程，影响不大」**：硬件按 4 个整 warp 分配资源，最后一个 warp 有 28 个 lane 空转。
- ❌ **「warp 内线程共享同一套寄存器」**：寄存器按线程分配，warp 只是配额预留和调度粒度。
- ❌ **「所有 GPU 的 warp 都是 32」**：NVIDIA 是 32；AMD GCN 是 64，RDNA 支持 32/64。
- ❌ **「block 越大越好」**：block 受寄存器、shared memory、每 SM 线程数/block 数上限约束，过大反而降低 occupancy。

### 一句话总结

**Warp 是 GPU 的「最小调度单元」，32 是它的固定宽度（访存 128 B 对齐也由此而来）；block 尺寸若不是 32 的倍数，硬件照样按整 warp 分配资源，残缺 warp 的算力白付——所以 32 的倍数不是风格约定，而是避免向硬件白交「过路费」的硬约束。**

---

<a id="q2"></a>

## Q2：为什么 Shared Memory 可以减少 Global Memory 访问？

> **一句话答案：** 因为 **Shared Memory 让「一份数据被多次使用」时只需从 Global Memory（HBM）读一次**——它把昂贵的片外搬运，变成了廉价的片上复用。

### 2.1 先回顾两个事实

| | Shared Memory | Global Memory（HBM） |
| --- | --- | --- |
| 位置 | SM **片上** SRAM | 片外 HBM 颗粒 |
| 延迟 | 约 20～30 周期 | 约 400～800 周期（差 **20～30 倍**） |
| 带宽 | A100 约 19 TB/s 聚合（每 SM 128 B/clk） | 2～3 TB/s |
| 可见范围 | Block 内线程共享 | 全网格（所有线程） |

核心矛盾：**SM 算得飞快，HBM 供不上**。kernel 一旦算术强度低于 roofline 拐点，就会被带宽卡死；提升算术强度的主要途径就是**数据复用**，而 shared memory 正是复用的物理载体。更完整的存储层次见 [GPU 硬件基础](GPU-hardware.md#hbm)。

### 2.2 数据复用：Global Memory 浪费在哪

没有 shared memory 时，每个线程直接从 Global Memory 取数。问题在于：**很多算法里同一份数据会被多个线程反复用到**，每次都去 HBM 拿就是重复付费。

以矩阵乘法 `C = A × B` 为例，每个输出元素 `C[i][j]` 需要 A 的第 i 行和 B 的第 j 列做点积：

- A 的一行 `A[i][:]` 会被第 i 行的所有 N 个输出重复使用 → 每份数据被读 N 次。
- B 的一列同理，会被读 M 次。

```text
朴素实现（FP16，直接从 Global Memory 读）：
每个 C[i][j] 需要 A 的一行 + B 的一列，共 2K 个元素
总访存量 = M×N×K (A) + M×N×K (B) = 2×M×N×K 个元素

N = 4096 时：
  访存量 ≈ 2×N³ 元素 × 2 B = 4×N³ 字节 ≈ 275 GB
  算术强度 = 2×N³ FLOP ÷ 4×N³ Byte = 0.5 FLOP/Byte
```

0.5 FLOP/Byte 远低于 H100 约 300 FLOP/Byte 的拐点，所以朴素 GEMM 是典型的带宽瓶颈。

### 2.3 加上 Shared Memory（Tiling）

把 A、B 切成小块（tile），**一次性从 HBM 搬进 SM 的 shared memory，然后块内线程反复复用片上副本**：

```mermaid
flowchart LR
    G["Global Memory / HBM"]
    S["Shared Memory<br/>A_tile + B_tile"]
    T["寄存器 / 计算"]
    O["输出 C 子块"]
    G -->|"1. 合并加载<br/>每个元素只读一次"| S
    S -->|"2. 块内反复复用"| T
    T -->|"3. 累加"| O
    O -.->|"沿 K 维换下一个 tile"| G
```

具体步骤：

```text
Tile 步骤（每 block 计算 32×32 的输出块）：
1. 协同加载：block 内线程一起把 A 的 32×K 条带 + B 的 K×32 条带
   从 Global Memory 读一次 → 写入 Shared Memory
   （合并访存：32 lane × 4 B = 128 B 满事务，HBM 效率最高）

2. 复用计算：每个线程计算自己负责的 C 子块时，
   从 Shared Memory 读 A/B 元素 —— 重复读多少次都不再碰 HBM

3. 循环推进：沿 K 维循环，每轮换一个新 tile 加载
```

### 2.4 效果对比

以 `M = N = K = 4096`、FP16 为例：

| 实现 | Global Memory 访存量 | 算术强度 |
| --- | --- | --- |
| 朴素（无 shared memory） | `~4×N³ ≈ 275 GB` | 0.5 FLOP/B（带宽卡死） |
| 32×32 tiling | 降至约 `1/32`，约 8.6 GB | 16 FLOP/B（转为计算瓶颈） |

tile 越大，HBM 访问下降倍数越大（理想情况约除以 tile 维度），直到变成计算受限——这就是为什么优化好的 GEMM 几乎都是 shared memory tiling + Tensor Core 的组合。

### 2.5 第二个作用：把「不规则访问」变成「合并访问」

Shared Memory 还能充当**访存模式的转换器**：

- **Global 侧**：按硬件最喜欢的方式访问——连续 128 B 对齐合并加载，哪怕数据逻辑上需要的是「转置后」的布局。
- **Shared 侧**：按算法需要的方式读取——跨步、转置、广播随意，因为 SRAM 没有合并要求（只要不 bank conflict）。

典型场景：矩阵转置、stencil 计算（每线程需要左右邻居）、卷积的 halo 区域交换。没有 shared memory 时，这些不规则模式会直接在 HBM 上产生大量非合并事务，带宽利用率可能从 100% 掉到 10%～25%；先整块搬进 shared memory，就能用一次合并读写换内部无数次随意读。

### 2.6 代价与限制（为什么不是万能）

- **容量小**：A100 每 SM 164 KB、H100 每 SM 228 KB，装不下大数据集，只能 tile 循环。
- **Block 作用域**：数据只在 block 生命周期内有效，跨 block 复用要靠 L2 或重新设计算法。
- **Bank conflict**：32 个 bank，多个线程同周期访问同一 bank 的不同地址会串行化，需要 padding、swizzle 等技巧。
- **同步开销**：`__syncthreads()` 等待全 block 到齐，tile 太小则同步成本吃掉收益。

### 2.7 常见误区

- ❌ **「shared memory 越大越好」**：占用过多会挤压 occupancy，反而降低延迟隐藏能力。
- ❌ **「用了 shared memory 一定更快」**：bank conflict、同步开销、tile 太小都可能让收益归零。
- ❌ **「shared memory 就是 L1 cache」**：两者共享同一块物理 SRAM，但 shared memory 由程序员显式管理，L1 由硬件自动缓存。
- ❌ **「shared memory 可以跨 block 共享」**：它只在 block 内可见；跨 block 复用要走 L2/global memory。

### 一句话总结

**Shared Memory 的本质是「用片上空间换带宽」：把 Global Memory 的读放大（同一份数据被 N 个线程各读一次）转化为「片上读一次、块内随便用」，同时把 HBM 必须面对的合并约束挡在加载阶段——矩阵乘法从带宽瓶颈变计算瓶颈，靠的就是这层缓存级缓冲。**

---

<a id="q3"></a>

## Q3：为什么推理场景经常先看显存带宽而不是只看峰值算力？

> **一句话答案：** 因为**大模型推理的大部分时间（尤其是给用户吐字的那一段）是访存受限的，不是算力受限的**——峰值算力 989 TFLOPS 在那里空转，真正决定速度的是每秒能从 HBM 搬多少 GB。

### 3.1 推理两个阶段，瓶颈截然不同

LLM 推理分两段，这是理解一切的起点：

| 阶段 | 干什么 | 计算形态 | 瓶颈 |
| --- | --- | --- | --- |
| **Prefill** | 一口气并行处理输入 prompt（几千 token 一起过模型） | 大 GEMM，矩阵的每一列权重被几千个 token 复用 | **算力受限**（算术强度高） |
| **Decode** | 逐个生成 token，每生成 1 个都要把模型完整过一遍 | 矩阵-向量乘（GEMV），batch 小 | **带宽受限**（算术强度极低） |

对话式产品里，用户等待时间的体感几乎全在 decode——所以「推理先看带宽」实际说的是 **decode 阶段**。

### 3.2 算术强度算一笔账（roofline 直接套用）

每生成 1 个 token 需要：

```text
FLOPs  ≈ 2 × P        （P = 参数量，每个参数约 2 次运算）
字节数 ≈ 2 × P        （FP16 下每参数 2 字节，且每 token 都要把整个权重读一遍）
─────────────────
算术强度 ≈ 1 FLOP/Byte（batch = 1 时）
```

对照 H100 的拐点（FP16 dense 约 `989 TFLOPS ÷ 3.35 TB/s ≈ 295 ≈ 300 FLOP/Byte`）：

**1 ≪ 300，相差约 300 倍——纯带宽瓶颈。**

代入实际数字（70B 模型，FP16，单卡）：

```text
权重读取量 = 70B × 2 B = 140 GB / token
H100 带宽 3.35 TB/s → 理论上限 ≈ 24 tokens/s

算力侧：2 × 70e9 FLOP ÷ 989e12 FLOPS ≈ 0.14 ms/token
        → 理论 7000+ tokens/s
```

算力余量是带宽余量的 **约 300 倍**——盯着峰值算力选型，等于看错了地方。

### 3.3 KV Cache 让带宽问题雪上加霜

Decode 每步不只是读权重，还要读 KV Cache（历史上下文的注意力缓存）：

```text
每 token 每层 KV 字节 = 2(K, V) × hidden × 2 B
Llama-70B：2 × 8192 × 2 B ≈ 32 KB / 层
         × 80 层 ≈ 2.6 MB / token（80 层合计）
```

上下文 8K 时，每生成一个 token 光 KV Cache 就要扫 **约 21 GB**（`2.6 MB × 8192`），约为权重读取量的 15%；上下文拉到 32K，KV 扫描量就会接近权重本身。长上下文推理的带宽压力是双份的，而且随上下文长度线性膨胀。

### 3.4 带宽 → 吞吐的换算公式（工程估算直接用）

Decode 的理论 token 速率就是一条除法：

```text
tokens/s ≈ 有效带宽 ÷ 每 token 读取字节数
        = HBM 带宽 ÷ (权重 2P + KV 扫描量) × 利用率(约 50%～70%)
```

这也是为什么做推理硬件对比时，大家直接算 **「每美元 / 每瓦特买到的 HBM 带宽」**：H100 的 3.35 TB/s 很贵，消费卡（如 4090 的约 1 TB/s GDDR6X）带宽/价格比好得多——小模型单卡推理用消费卡，就是这个公式的现实投影。

### 3.5 「峰值算力」本身的水分

即便 prefill 阶段看算力，标称峰值也要打折：

- **稀疏性翻倍**：989 TFLOPS 是 dense；NVIDIA 常把「1,979 TFLOPS with sparsity」写进宣传，而结构化 2:4 稀疏在推理里**默认用不上**。
- **低精度打折**：FP8/FP4 峰值翻倍再翻倍，但你的模型可能是 BF16 跑的，用不了。
- **有效算力**：实际 MFU（Model FLOPs Utilization）能到 50% 已属优秀。

所以「峰值算力」是上限中的上限，而「显存带宽」在 decode 场景里几乎是**贴着理论值兑现**的（GEMV 访存模式规整，利用率能到 80%+）——哪个指标更诚实一目了然。

### 3.6 服务化视角：高并发就是「把带宽瓶颈换成算力瓶颈」

上面说的是 batch = 1。batch 增大时：

```text
batch = B 时，权重每读一次喂 B 个 token → 算术强度 ≈ B（对权重项）
```

B 从 1 涨到几百，kernel 从斜线区爬向平台区——这就是为什么推理服务拼命做 **continuous batching**：把无数用户的 decode 请求拼成大 batch，让同一份权重读取服务更多 token，把昂贵的 HBM 带宽摊薄。**吞吐型推理集群的本质，就是一场「带宽换算力」的转换生意**，转换效率（MFU）决定成本。

### 3.7 常见误区

- ❌ **「推理只看峰值算力」**：decode 阶段先撞带宽墙，算力大量闲置。
- ❌ **「batch 越大越好」**：超过拐点后吞吐收益递减，延迟还会上升。
- ❌ **「带宽利用率 100% 就是 HBM 打满」**：要用 NCU `dram__throughput...` 或 DCGM `DCGM_FI_PROF_DRAM_ACTIVE`，不是 `MEM_COPY_UTIL`。
- ❌ **「KV Cache 只影响显存容量」**：每生成一个 token 都要重新扫描 KV Cache，它同时是带宽负担。

### 一句话总结

**Decode 阶段每吐一个字就要把上百 GB 的权重 + KV Cache 重新扫一遍，算术强度仅约 1 FLOP/Byte，离 H100 约 300 FLOP/Byte 的拐点差了约 300 倍——此时 HBM 带宽除以每 token 字节数就是吞吐上限，而峰值算力大部分时间都在围观；只有 prefill 和大 batch 服务化才把天平扳回算力侧，这也是推理选型和训练选型逻辑分道扬镳的根源。**

---

<a id="q4"></a>

## Q4：SM、HBM、NVLink 对调度和性能有什么影响？

> **一句话答案：** 这三者恰好对应**三个不同层次的调度问题**：SM 管 kernel 内部的 warp 调度，HBM 管单卡的容量与带宽约束，NVLink 管多卡的拓扑与通信代价。串起来就是完整的性能地图。

### 4.1 三层调度地图

```mermaid
flowchart TB
    HBM["HBM：容量 + 带宽"]
    HBM -->|"容量不足"| SPLIT["并行切分：TP / PP"]
    HBM -->|"容量足够"| SINGLE["单卡"]
    SPLIT --> LINK["NVLink：拓扑决定通信代价"]
    LINK --> K8S["K8s：拓扑感知 + Gang Scheduling"]
    SINGLE --> BATCH["请求调度：batching"]
    K8S --> BATCH
    BATCH --> SM["SM：warp 调度 / occupancy / Tensor Core"]
    SM --> PERF["实际性能兑现"]
```

对应关系：

```text
SM     → kernel 内部：任务怎么在计算单元上排布（硬件调度，纳秒～微秒级）
HBM    → 单卡视角：数据供不供得上 + 模型装不装得下（容量约束决定并行策略）
NVLink → 多卡视角：卡间协作的通信放在哪条路上（拓扑决定并行切分方式）
```

**总原则：性能由「数据路径上最慢的那一环」决定，调度的本质是让每一环都不闲置。**

### 4.2 SM：决定「算得快不快」，调度发生在硬件内部

**调度机制**

SM 上没有操作系统——调度是**硬件实时完成**的：

- Block 被 CUDA runtime 分发到 SM，受限于每 SM 的最大 block 数 / 线程数 / 寄存器 / shared memory。
- Warp Scheduler 每周期从**驻留的多个 warp** 中挑一个就绪的发射指令（zero-overhead context switch）。

**对性能的影响**

| 情形 | 后果 |
| --- | --- |
| 驻留 warp 太少（occupancy 低） | 等 HBM 数据时无 warp 可切，SM 空转 → **延迟暴露** |
| 驻留 warp 多但都抢同一瓶颈资源 | 比如全是访存 warp → 带宽打满后算力闲置 |
| Tensor Core 任务 vs CUDA Core 任务混合 | Hopper 可并行发射不同管线，互填气泡 |

> **指标翻译：** `GPU-Util` 高 ≠ 算力吃满；SM 活动高也可能只是 warp 在等数据。真正的信号是 **SM 活动 + HBM 带宽利用率 + Tensor Core 活跃度**的组合。指标定义见 [GPU 硬件基础](GPU-hardware.md#sm)。

### 4.3 HBM：决定「喂得够不够」+「装不装得下」，调度发生在并行策略层

HBM 对调度有**两个正交的约束**：

**约束一：带宽**

- **Decode（GEMV）**：算术强度约 1 FLOP/Byte，HBM 是唯一瓶颈 → 此时 SM 调度再优秀也无济于事，唯一有效的「调度」是**提高 batch**，让一次权重读取服务更多 token。
- **Prefill（GEMM）**：算术强度高，瓶颈转移到 SM → 此时 occupancy、寄存器分配、Tensor Core 利用率才是调度重点。

**同一台机器、同一个模型，前后两个阶段的瓶颈资源完全不同**——这就是推理服务要分阶段调优（如 vLLM 的 prefill/decode 分离部署）的物理根源。

**约束二：容量**

HBM 只有 80～192 GB，装不下就轮不到谈带宽：

- 70B FP16 权重 140 GB → **超过单卡容量 → 强制多卡切分** → 并行策略（TP/PP）不是选择题，是容量逼出来的。
- KV Cache 挤占：长上下文下 KV 可能吃掉一半显存 → 调度器（如 vLLM scheduler）决定哪些请求能进、哪些要抢占/换出；**PagedAttention 负责把 KV Cache 按页管理、减少碎片**。这是「调度」概念第一次上升到请求管理层。

### 4.4 NVLink：决定「协作顺不顺」，调度发生在拓扑感知层

**调度机制**

多卡并行时，谁和谁通信、走哪条路，是**显式调度**——NCCL 在初始化时通过 **NVML** 读取 GPU / NIC / NUMA 拓扑，据此建立 ring/tree：

- NCCL 通过 NVML 获取拓扑信息；`nvidia-smi topo -m` 只是人工排查工具，NCCL 并不会去执行它。
- `nvidia-smi topo -m` 中只有 **`NV#` 表示 NVLink**（`#` 是链路数）；`PIX` / `PXB` / `PHB` / `NODE` / `SYS` 都是 PCIe/NUMA 路径，不是 NVLink。
- Ring AllReduce 把通信**摊到所有链路上**，NVLink 域内每步可达 GB 级；走 PCIe 会直接掉一个数量级。

**对性能的影响**

| 决策 | 影响 |
| --- | --- |
| TP=8 放在同一 NVLink 域内 | 每层 2 次 all-reduce，走 900 GB/s（双向合计），开销约 5%～10% |
| TP 跨节点（走 IB/RoCE） | 每层通信走 400 Gbps 网卡，开销可飙到 30%～50%+ → 迫使 TP 尽量留在单机 |
| PP 跨节点 | 只传层间激活（每步一次点对点），网络压力小 → **PP 可以跨机，TP 尽量不出机** |
| 网卡和 GPU 不同 NUMA | 跨节点 all-reduce 在节点内要先绕 CPU 互联（Intel UPI / AMD Infinity Fabric），端到端带宽打折 |

### 4.5 上升到 K8s 层

- **Gang Scheduling**（Volcano / Kueue）：多卡任务要么整体调度成功，要么整体等待——否则先到的 Pod 占住 4 张卡等另外 4 张，其余任务被阻塞（碎片 + 死锁）。
- **拓扑感知调度**：DRA / 自定义插件把「哪几张卡在同一个 NVSwitch 域、哪个 NUMA」暴露给调度器，让 TP=4 的 Pod 拿到同 switch 的 4 张卡，而不是跨 NUMA 的 4 张。

### 4.6 串起来：一个完整例子看三层调度如何咬合

**场景：70B 模型推理，部署到 8×H100 节点**

```text
第 0 层（容量/HBM）：70B FP16 权重 140 GB > 80 GB
   → 至少 TP=2（2×80 GB = 160 GB）；实际还要给 KV Cache 留余量，常见 TP=4/8
   ↓
第 1 层（拓扑/NVLink）：TP 组内的卡应选 NVLink 直连的一对（topo 表中的 NV#），
   否则每层 all-reduce 走 PCIe，decode 吞吐明显下降
   ↓ K8s 调度：Device Plugin 上报具体卡 ID + NUMA → Topology Manager
   绑同 NUMA 的 CPU，调度器保证同 Pod 内的卡在同一个 NVLink 域
   ↓
第 2 层（请求调度）：vLLM 的 continuous batching 把几十路请求拼批，
   目的：把 decode 的 HBM 带宽瓶颈（强度约 1）抬升到强度约 batch，
   逼近 SM / Tensor Core 的算力拐点
   ↓
第 3 层（kernel 内部/SM）：大 batch 的 GEMV 变成 GEMM → 变成计算密集 →
   此时 shared memory tiling、warp 占用率、寄存器压力
   才重新成为性能杠杆
```

注意这条链的**因果顺序**：容量决定「能不能装」→ 拓扑决定「怎么切最划算」→ 批处理决定「瓶颈在带宽还是算力」→ SM 调度决定「算力兑现率」。任何一层配错，下层优化全部白做。

### 4.7 一张表收束

| 资源 | 调度主体 | 时间尺度 | 核心性能指标 | 选错的最典型症状 |
| --- | --- | --- | --- | --- |
| **SM** | Warp Scheduler（硬件） | 纳秒～微秒 | FLOPS 兑现率、Tensor Core 活跃度 | GPU-Util 高但吞吐低（warp 在等数据） |
| **HBM** | 推理引擎 batching / 并行切分 | 毫秒～秒 | tokens/s、DRAM 带宽利用率 | 算力大量闲置、`DCGM_FI_PROF_DRAM_ACTIVE` 打满 |
| **NVLink** | NCCL 拓扑 + K8s 调度器 | 初始化一次，影响全程 | all-reduce 带宽、扩展效率 | 多卡效率 ≠ 单卡×N，NCCL 日志显示走 PXB/SYS |

### 4.8 常见误区

- ❌ **「NCCL 靠执行 `nvidia-smi topo -m` 探测拓扑」**：NCCL 通过 NVML 获取拓扑，命令只是人工排查工具。
- ❌ **「`PIX` / `NODE` 是 NVLink 标签」**：它们都是 PCIe/NUMA 路径；只有 `NV#` 才是 NVLink。
- ❌ **「70B 必须 TP=2」**：TP=2 是容量下限（140 GB > 80 GB），不是唯一选择；实际常按通信代价和 KV 余量选 TP=4/8。
- ❌ **「有 NVLink 就一定走 NVLink」**：NCCL 可能因拓扑、IOMMU/ACS、P2P 支持回退到 PCIe。
- ❌ **「PagedAttention 负责请求准入和抢占」**：它管理 KV Cache 分页；准入/抢占是调度器行为。
- ❌ **「HBM 只是容量问题」**：容量和带宽是两个正交约束，先装得下，才谈喂得够不够。

### 一句话总结

**SM、HBM、NVLink 是「算、存、联」三个维度的资源：容量（HBM）先行决定并行切分方案，拓扑（NVLink）决定切分后的通信代价，而最终的性能兑现取决于请求调度（batching）把瓶颈压在带宽侧还是算力侧——压在哪侧，就把优化火力对准哪侧的调度器。**

---

<a id="q5"></a>

## Q5：如何读懂 GPU 规格表？

> **一句话答案：** 一张 GPU 规格表大概有 10～15 行，其实就四类信息：**算（SM / Tensor Core）、存（HBM）、联（NVLink / PCIe）、电（功耗 / 散热）**。正确读法是「按场景挑行」，并始终追问：什么精度、dense 还是 sparse、能不能在我的机房跑满。

### 5.1 一张典型规格表（H100 SXM）

| 字段 | H100 SXM 示例 | 读法 |
| --- | --- | --- |
| 架构 | Hopper | 决定指令集 / 特性代际 |
| FP64 | 34 TFLOPS | 科学计算才看 |
| FP32 | 67 TFLOPS | CUDA Core 能力（传统 HPC） |
| TF32 Tensor Core | 989 TFLOPS* | `*` = 2:4 稀疏值，dense 为 494 |
| FP16 / BF16 Tensor Core | 1,979 TFLOPS* | dense 为 989 |
| FP8 Tensor Core | 3,958 TFLOPS* | dense 为 1,979 |
| INT8 Tensor Core | 3,958 TOPS* | dense 为 1,979 |
| 显存 | 80 GB HBM3 | 容量 = 能不能装下模型 |
| 显存带宽 | 3.35 TB/s | decode 推理命门 |
| NVLink | 900 GB/s | 多卡扩展命门（双向合计） |
| 互联 | NVLink 4.0, PCIe 5.0 | SXM 走 NVSwitch，PCIe 走插槽 |
| TDP | 700 W | 机房供电 / 散热的账 |
| MIG | 支持，最多 7 实例 | 切分出租 |

> 这是 **H100 SXM** 的数字；H100 PCIe 是 114 SM、80 GB HBM2e、2.0 TB/s，不能直接套用。

### 5.2 算力行：先问「哪个精度、带不带稀疏」

这是规格表里**水最深**的部分。关键规则：

```text
标称值 = 峰值 × 精度系数；带 * 的通常是 2:4 稀疏值 = dense × 2
```

**读法三步：**

1. **先确认精度**：模型用什么精度跑？BF16 训练就看 BF16 那行；FP8 只在 Hopper+ 且框架支持时才兑现。
2. **去掉稀疏性水分**：带 `*` 的数字 = dense × 2。推理默认 dense → **H100 真实 BF16 算力是 989 TFLOPS，不是 1,979**。
3. **注意精度换算**：以 H100 为例，dense 值大致是 FP64 34 / FP32 67 / TF32 494 / BF16 989 / FP8 1,979 TFLOPS，基本每降一档精度翻倍。

```text
H100 实算（dense）：
FP64 34 → FP32 67 → TF32 494 → BF16 989 → FP8 1,979（TFLOPS）
```

**实战对照：**

| 场景 | 该看哪一行 |
| --- | --- |
| LLM 训练（BF16 + 混合精度） | BF16 dense（989） |
| LLM 推理（FP16/BF16 权重） | **不看算力行，看显存带宽**（前面讲过原因） |
| INT8 量化推理 | INT8 TOPS，注意它和 TFLOPS 不是同一量纲 |
| 科学计算（双精度） | FP64 那行——消费卡（4090 FP64 约 1.2 TFLOPS）在这直接被卡死 |

### 5.3 SM 数：藏在规格表里或要自己算

有些表直接给 SM 数，有些只给 FLOPS。换算关系（前面 SM 话题的结论）：

```text
峰值算力 = SM 数 × 每 SM 每周期 FLOP × 频率

FP32 CUDA Core（H100 SXM）：
132 SM × 128 FP32 Core × 2 FLOP/cycle（FMA）× 1.98 GHz ≈ 67 TFLOPS

FP16 Tensor Core（H100 SXM，dense）：
132 SM × 4 Tensor Core × 1024 FLOP/cycle × 1.83 GHz ≈ 989 TFLOPS
```

> 1.83 GHz 是按官方 989 TFLOPS 反推的等效频率；实际 boost clock 会随功耗和温度变化，常见标称约 1.98 GHz。

SM 数的实用意义：**物理规模决定同架构下性能的上下限**——H100 SXM 的 132 SM 就是比 H100 PCIe 的 114 SM 强；同 SM 数比不同架构（如 H100 vs B200）才谈得上代际技术差异。

### 5.4 显存两行：容量 + 带宽（推理选型核心）

| 字段 | 决定什么 | 经验换算 |
| --- | --- | --- |
| **容量** | 模型能不能装下：权重 2P 字节 + KV Cache | 70B FP16 = 140 GB → 至少 2 卡 |
| **带宽** | decode 理论上限 = 带宽 ÷ 每 token 字节数 | 3.35 TB/s ÷ 140 GB ≈ **24 tokens/s**（70B 单流上限） |

**对比时的黄金公式**（前面推过的）：

```text
推理 decode 性价比 ≈ 显存带宽 ÷ 价格
训练性价比 ≈ (dense BF16 算力 × 带宽) ÷ 价格   ← 两个都不能瘸腿
```

**典型对比：**

| 卡 | 显存 | 带宽 | BF16 dense | 推理定位 |
| --- | --- | --- | --- | --- |
| H100 SXM | 80 GB HBM3 | 3.35 TB/s | 989 TF | 大模型训练 / 高并发服务 |
| A100 80G | 80 GB HBM2e | 2.0 TB/s | 312 TF | 上一代主力，性价比好 |
| L40S | 48 GB GDDR6 | 864 GB/s | 362 TF | 推理 / 图形混合，带宽砍半 |
| RTX 4090 | 24 GB GDDR6X | 1.0 TB/s | 165 TF | 小模型 / 开发，带宽 / 价格极佳 |

> **RTX 4090 的 82 TF 是什么？** 常被引用的 82.6 TFLOPS 是 **FP32 CUDA Core** 算力；BF16 Tensor dense（FP32 累加）是 165.2 TFLOPS，FP16 累加可到 330.3 TFLOPS。不要把它们混为一谈。

注意 **L40S 的教训**：算力 362 TF 看着不低，但 864 GB/s 带宽配 48 GB，跑大模型 decode 比 H100 慢近 4 倍——**算力行漂亮、带宽行拉胯的卡，是推理场景的陷阱**。

### 5.5 互联行：NVLink 带宽 = 单机扩展能力

| 字段 | 读法 |
| --- | --- |
| `NVLink 4.0, 900 GB/s` | 单机多卡 TP 的通信上限，约为 HBM 带宽的 27%；900 GB/s 是双向合计，单向约 450 GB/s |
| `PCIe 5.0 ×16, 128 GB/s` | 无 NVLink 的卡（如 L40S、4090）只能走 PCIe → **不适合 TP>1**，多卡主要靠数据并行或跨节点 IB |
| `PCIe H100 + NVLink Bridge, 600 GB/s` | PCIe 版 H100 也能两卡点对点互连，但没有 NVSwitch，只适合 2 卡 |
| 无 NVLink 字段 | 消费卡 / 推理卡，多卡就是多座孤岛 |

**还有一行隐性规格——形态**：

- `SXM`：卡间经 NVSwitch 铜缆，H100 可兑现 900 GB/s，132 SM。
- `PCIe`：插槽形态，H100 PCIe 是 114 SM、600 GB/s 两卡 NVLink Bridge，且无 NVSwitch。

同名 H100，SXM 版多卡效率显著高于 PCIe 版，规格表和价格都不同。

### 5.6 功耗与散热：性能能不能兑现的暗线

| 字段 | 影响 |
| --- | --- |
| TDP 700 W | 机房单机柜供电密度；8 卡 = 5.6 kW 仅 GPU |
| 风冷 / 液冷 | H100 700 W 已到风冷极限；GB200 必须液冷——**买卡前先看机房** |
| 实际功耗 vs TDP | 满载会撞功耗墙降频，规格表的频率是「标称」，持续负载下 MFU 打折 |

### 5.7 容易被忽略但重要的几行

- **MIG**：单卡最多切 7 个实例 → 小任务混部 / 多租户；推理卡常靠这个提高利用率。
- **ECC**：HBM 带纠错，训练长跑必需（A100/H100 全系有，消费卡无——7×24 训练别用 4090 拼集群）。
- **虚拟化 vGPU**：云厂商切分出租用的，自建一般不看。

### 5.8 一页纸选型流程（把前面所有话题串起来）

```mermaid
flowchart TD
    START["拿到一张 GPU 规格表"] --> PREC{"模型用什么精度？"}
    PREC -->|"BF16 / FP16 训练"| TRAIN["看 BF16 dense 算力"]
    PREC -->|"FP8 推理"| FP8["看 FP8 dense 算力<br/>确认框架支持"]
    PREC -->|"FP64 科学计算"| FP64["看 FP64 算力"]
    TRAIN --> SPARSE{"规格值带 * 吗？"}
    FP8 --> SPARSE
    SPARSE -->|"是"| DENSE["除以 2 还原 dense"]
    SPARSE -->|"否"| CAP{"显存容量够吗？<br/>权重 2P + KV Cache"}
    DENSE --> CAP
    CAP -->|"不够"| MULTI["多卡 TP / PP<br/>继续看 NVLink"]
    CAP -->|"够"| BW{"推理 decode？"}
    BW -->|"是"| BAND["看 HBM 带宽 ÷ 价格"]
    BW -->|"否"| POWER["看 TDP / 散热 / 机房"]
    MULTI --> POWER
    BAND --> POWER
```

文字版：

```text
1. 模型多大、什么精度？
   → 定显存容量下限：2P + KV Cache 冗余
2. 训练还是推理？
   → 训练：看 BF16 dense 算力 × 带宽 × NVLink（三件套都重要）
   → 推理 decode：看 带宽÷价格；推理 prefill/高并发：看算力
3. 要不要多卡并行？
   → 要 TP：尽量留在 NVLink 域内（SXM 或同机多卡）→ NVLink 带宽行是硬指标
   → 只 DP/PP：PCIe 卡也能接受，省大钱
4. 机房供得起吗？
   → TDP × 卡数 vs 机柜功率；700 W 卡问液冷
5. 持续负载还是开发测试？
   → 7×24：ECC + 数据中心卡；开发/小模型：消费卡性价比更高
```

### 5.9 常见误区

- ❌ **「规格表上的 1,979 TFLOPS 可以直接用来估算吞吐」**：那是 2:4 稀疏值，dense 要除以 2。
- ❌ **「TF32 989 TFLOPS 是 dense」**：TF32 dense 是 494，989 是稀疏值。
- ❌ **「所有 H100 都是 132 SM / 80 GB HBM3」**：SXM 是 132 SM / HBM3，PCIe 是 114 SM / HBM2e。
- ❌ **「PCIe 版 H100 卡间只能走 PCIe」**：它支持 600 GB/s 的两卡 NVLink Bridge，只是没有 NVSwitch。
- ❌ **「RTX 4090 的 82 TF 是 BF16 Tensor」**：82.6 是 FP32 CUDA Core；BF16 Tensor dense 是 165.2。
- ❌ **「L40S 算力高就适合大模型推理」**：864 GB/s 带宽会先成为瓶颈。
- ❌ **「NVLink 900 GB/s 是单向带宽」**：官方数字是双向合计，单向约 450 GB/s。

### 一句话总结

**规格表的正确读法是「按场景挑行」：训练看 BF16 dense 算力（记得去掉稀疏性水分）× HBM 带宽 × NVLink 三件套；推理 decode 直接拿显存带宽除以价格；每行数字都要追问「什么精度、dense 还是 sparse、能不能在我的机房跑满」——规格表是上限的承诺书，不是你 workload 的成绩单。**

---

<a id="q6"></a>

## Q6：compute-bound 与 memory-bound 的典型表现是什么？

> **一句话答案：** 判断 kernel 是 compute-bound 还是 memory-bound，**看症状比看代码快**——两边在监控指标、profiling 信号、优化方向上完全相反。

### 6.1 一眼症状对照表

| 信号 | Compute-bound | Memory-bound |
| --- | --- | --- |
| `nvidia-smi` GPU-Util | 高 | 也高（**陷阱**：有 kernel 在跑 ≠ 算力吃满） |
| SM 活动（DCGM `DCGM_FI_PROF_SM_UTIL_RATIO`） | 高 | 也可能高（warp 在等数据） |
| HBM 带宽利用率（NCU `dram__throughput...` / DCGM `DCGM_FI_PROF_DRAM_ACTIVE`） | 低（<40%） | **接近 100%** |
| Tensor Core 管线活跃度（NCU） | 高 | 低，大部分时间在 stall |
| 加 batch / 加数据复用 | 吞吐涨（还没饱和） | **吞吐几乎不涨**（带宽已满） |
| 提高 SM 频率 | 性能近似线性提升 | 几乎无提升 |
| 换更高带宽卡 | 几乎无提升 | **性能近似线性提升** |
| 优化方向 | 提 MFU：tiling、指令级优化 | 降访存：cache 友好、量化、融合算子 |

> **重要：** `MEM_COPY_UTIL` 是显存拷贝引擎 / 显存控制器的忙时间占比，**不是 HBM 实际带宽**。判断 memory-bound 请用 NCU 的 `dram__throughput.avg.pct_of_peak_sustained_elapsed` 或 DCGM 的 `DCGM_FI_PROF_DRAM_ACTIVE`。

**最快捷的分辨动作**：把 batch 翻倍——吞吐涨 → 还没到带宽墙；吞吐不动 → 可能撞墙了（还要结合其他指标排除 launch 开销等）。

### 6.2 Profiling 级别的确诊（NCU / Nsight Compute）

看两个核心指标，一切 stall 原因都会汇到这两处：

```text
Compute-bound 特征：
├── SM Busy / Issue Slots Busy        ≈ 80%～100%
├── Tensor Pipe Utilization 高
└── Warp Stall 主因：wait / math pipe throttle / selected
    （"在等计算单元空出来"，不是等数据）

Memory-bound 特征：
├── dram__throughput.avg.pct_of_peak_sustained_elapsed  ≈ 90%～100%
├── sm__throughput 低（<50%）
└── Warp Stall 主因：long_scoreboard（等全局内存返回）
    占 stall 周期 60%+
```

`long_scoreboard` 是 memory-bound 的指纹——SM 发出 load 后，scoreboard 记录该 warp 的寄存器依赖，HBM 数据不回来，warp 就一直挂起，调度器只能干切别的 warp。

### 6.3 两个典型场景的具体表现

#### LLM 推理 decode（教科书级 memory-bound）

```text
现象：
├── 单用户 batch=1 时：GPU-Util 显示 95%+，看似很忙
├── 但 8 卡 H100 跑 70B，总吞吐可能只有 ~150 tok/s
└── DRAM 带宽接近 100%，Tensor Core 活跃度 <5%

误诊与正解：
├── 误诊："GPU 都快满了，是不是该优化 kernel？"
└── 正解：每个 warp 都在等权重从 HBM 流过来，活跃 ≠ 干活
    （这就是前面说"GPU-Util 高 ≠ 算力吃满"的现场）
```

#### 大 GEMM 训练（教科书级 compute-bound）

```text
现象：
├── A100 跑 4096³ GEMM（FP16）：算力冲到 ~280 TFLOPS（峰值 312 的 90%）
├── 显存带宽占用 ~30%（tile 后数据复用充分）
└── NCU：Tensor Core 活跃，stall 主要是 mio_throttle / math

此时优化空间：MFU 从 90% 提到 95%，收益只剩 5%——
             继续优化的边际收益极低，这是"健康"的 compute-bound
```

> A100 的 TF32 dense 是 156 TFLOPS；312 是 FP16 dense。用 TF32 跑时不要拿 312 当峰值。

#### 中间态：prefill 到 decode 的切换（同一模型两种病）

同一个推理请求，**prefill 阶段 compute-bound，decode 阶段 memory-bound**——所以拆开后分别优化（chunked prefill 把 prefill 切块塞进 batch），就是「按瓶颈分治」思想的服务化实现。

### 6.4 劣化信号：病态的 compute / memory-bound

健康瓶颈 vs 病态瓶颈：

| 健康 | 病态 | 病根 |
| --- | --- | --- |
| Memory-bound 且带宽真打满 | Memory-bound 但带宽只跑 30% | **访存模式烂**：非合并访问、bank conflict、随机 gather → 大量事务浪费 |
| Compute-bound 且 Tensor Core 活跃 | GPU-Util 100% 但 Tensor Core 闲置 | **warp 空转**：occupancy 太低 / 分支发散，活跃的是废 warp |
| — | 两者都不高（带宽 50%、SM 50%） | **launch / 同步开销**主导：kernel 太小、grid 太小、频繁 `cudaStreamSynchronize` |

病态 case 的共同点：**瓶颈既不在算也不在存，而在「搬运的组织方式」**——此时 roofline 图上的点落在斜线下方很远处，离两条上限都远。

### 6.5 决策树（现场 30 秒诊断）

```mermaid
flowchart TD
    A["kernel 慢"] --> B{"HBM 带宽利用率<br/>高于 85%？"}
    B -->|"是"| C["memory-bound 健康态<br/>提算术强度：tiling / 融合 / 量化"]
    B -->|"否，30%-60%"| D["病态 memory-bound<br/>查合并访存 / bank conflict / cache"]
    B -->|"低于 30%"| E{"Tensor Core / FMA<br/>活跃度高？"}
    E -->|"是"| F["compute-bound 健康态<br/>MFU 已高，优化收益见顶"]
    E -->|"否，但 GPU-Util 高"| G["病态 compute<br/>查 occupancy / 寄存器溢出 / 发散"]
    E -->|"两者都低"| H["overhead-bound<br/>查 kernel 粒度 / 同步 / dataloader"]
```

### 6.6 和前面所有话题的串联

- **SM 话题**：compute-bound 时它的调度效率（occupancy）直接决定 MFU。
- **HBM 话题**：memory-bound 时它的带宽就是吞吐公式里的分母。
- **推理带宽话题**：decode 症状 = memory-bound 的极端形态（强度约 1）。
- **规格表话题**：选型时先判断 workload 落在哪个 bound → 再按对应那行规格挑卡。

### 6.7 常见误区

- ❌ **「`nvidia-smi` 的 GPU-Util 就是 SM 利用率」**：它只表示「采样周期内至少有一个 kernel 在执行的时间占比」。
- ❌ **「`MEM_COPY_UTIL` 是 HBM 带宽」**：它是拷贝引擎 / 显存控制器忙时间占比；HBM 带宽看 NCU / DCGM 的 DRAM 指标。
- ❌ **「SM 活动高就是 compute-bound」**：memory-bound 时 warp 在等数据，SM 活动也可能很高。
- ❌ **「batch 翻倍吞吐不涨就一定是 memory-bound」**：还要排除 launch 开销、数据加载、同步等其他瓶颈。
- ❌ **「A100 的 TF32 能跑 312 TFLOPS」**：TF32 dense 是 156；312 是 FP16 dense。

### 一句话总结

**Compute-bound 的机器「算得停不下来、仓库门可罗雀」；memory-bound 的机器「仓库门口排长队、机床大多在等料」——两者都可能显示 GPU-Util 高，区别要看 DRAM 带宽利用率：接近 100% 且 batch 加倍吞吐不涨，就是撞在 HBM 墙上了，此时唯一出路是降低每 token 字节数（量化 / 复用 / batching），而不是优化任何计算代码。**

---

<a id="summary"></a>

## 一页速记

| 问题 | 记住这一句 |
| --- | --- |
| Block 为什么是 32 的倍数 | Warp 是 32 线程的调度和资源分配单位；残缺 warp 按整 warp 付费 |
| Shared Memory 为什么省带宽 | 把「多个线程各读一次 HBM」变成「HBM 读一次 + 片上反复复用」 |
| 推理为什么先看带宽 | Decode 算术强度约 1 FLOP/Byte，远低于 H100 约 300 的拐点 |
| SM / HBM / NVLink | 算、存、联三层：容量决定切分，拓扑决定通信，batching 决定瓶颈侧 |
| 规格表怎么读 | 先确认精度和 dense/sparse，再按 workload 挑算力 / 带宽 / 互联行 |
| compute vs memory-bound | 看 DRAM 带宽利用率 + Tensor Core 活跃度，不要只看 GPU-Util |
| 最容易被骗的指标 | `GPU-Util` 只说明有 kernel 在跑；`MEM_COPY_UTIL` 不是 HBM 带宽 |

---

<a id="references"></a>

## 参考资料

- [NVIDIA H100 Tensor Core GPU Datasheet](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)
- [NVIDIA H100 PCIe GPU Product Brief](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf)
- [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- [CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)
- [NVIDIA DCGM Field Identifiers](https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-ids.html)
- [NVIDIA Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
- [NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/)
- [vLLM / PagedAttention Paper](https://arxiv.org/abs/2309.06180)
- [NVIDIA A100 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/a100/)
- [NVIDIA L40S GPU](https://www.nvidia.com/en-us/data-center/l40s/)
