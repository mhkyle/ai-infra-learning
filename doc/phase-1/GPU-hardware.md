# GPU 硬件基础

> 阶段 1 · GPU 硬件与性能直觉

| 项目 | 说明 |
| --- | --- |
| 对应阶段 | [阶段 1](../RoadMap.md#phase-1) |
| 目标 | 理解 SM、Occupancy、HBM 与显存带宽，能读懂 GPU 规格表并判断瓶颈类型 |
| 前置知识 | 计算机体系结构基础、CUDA 编程模型初步 |
| 参考架构 | 以 H100 SXM 为主；A100、H200、B200 仅用于对比 |
| 说明 | 具体规格以 NVIDIA 官方 datasheet 和支持矩阵为准 |

本文先把单卡内部的计算与访存路径讲清楚：**谁在算（SM）、数据放在哪（HBM）、多卡怎么连（NVLink，后续单独展开）**。

## 目录

- [1. SM（Streaming Multiprocessor）](#sm)
- [2. HBM / 显存带宽](#hbm)
- [3. 一页速记](#summary)
- [参考资料](#references)

---

<a id="sm"></a>

## 1. SM（Streaming Multiprocessor）

> **一句话答案：** SM 是 GPU 的核心计算单元。一颗 GPU 可以简化理解为「很多个 SM + 共享的 L2 Cache + 显存控制器 + 对外互联」。

### 1.1 SM 在 GPU 中的位置

以 H100 SXM 为例：

```mermaid
flowchart TB
    subgraph GPU["单张 GPU（H100 SXM）"]
        SM["SM × 132<br/>计算单元"]
        L2["L2 Cache 50 MB<br/>全卡共享"]
        HBM["HBM3 80 GB<br/>3.35 TB/s"]
        IO["NVLink 4 / PCIe<br/>对外互联"]
    end

    SM -->|"load / store"| L2
    L2 -->|"cache miss / fill"| HBM
    IO -.->|"host / peer GPU"| L2
```

- 每个 SM 是独立的计算单元，有自己的寄存器文件、shared memory 和 warp scheduler。
- SM 之间默认通过 L2 / global memory 交换数据；Hopper 起，同一 thread block cluster 内可以通过 **DSMEM（Distributed Shared Memory）** 直接读写其他 SM 的 shared memory。
- 上图的 132 SM、80 GB、3.35 TB/s 是 **H100 SXM** 的数字；H100 PCIe 是 114 SM，H100 NVL 的显存和带宽也不同，不能直接套用。

> **注意：** 「SM 数量」是规格表里最容易跨型号混用的数字。看到 H100 时，先确认是 SXM、PCIe 还是 NVL。

### 1.2 SM 内部结构

以 Hopper 为例，一个 SM 的主要组成：

| 组件 | 作用 |
| --- | --- |
| **CUDA Core** | 每 SM 128 个 FP32 核心（Hopper），执行标量/向量运算 |
| **Tensor Core** | 每 SM 4 个，加速矩阵乘（FP16 / BF16 / FP8 / INT8），AI 算力的主要来源 |
| **SFU / LSU** | SFU 处理特殊函数（sin、cos、rcp 等）；LSU 负责 load/store |
| **Warp Scheduler** | 每 SM 4 个，每个周期从就绪 warp 中选择指令发射 |
| **Register File** | 每 SM 64K 个 32-bit 寄存器，合计 256 KB；按线程分配，单线程最多 255 个 |
| **Shared Memory** | Hopper 每 SM 最多 228 KB，单个 block 最多 227 KB；需要显式申请 |
| **L1 Cache** | 与 shared memory 共用同一块 256 KB 物理 SRAM，可划分比例 |

```mermaid
flowchart LR
    subgraph SM["一个 SM（Hopper）"]
        WS["Warp Scheduler × 4"]
        subgraph PIPE["执行管线"]
            CUDA["CUDA Core × 128"]
            TC["Tensor Core × 4"]
            SFU["SFU / LSU"]
        end
        REG["Register File<br/>64K × 32-bit / 256 KB"]
        MEM["Shared Memory + L1<br/>共 256 KB（shared 最多 228 KB）"]
    end

    WS --> CUDA
    WS --> TC
    WS --> SFU
    CUDA --> REG
    TC --> REG
    MEM --> CUDA
    MEM --> TC
```

> **容易混淆：** Register File 的 256 KB 是「每 SM 的寄存器总量」，不是线程间共享的缓存；Shared Memory 才是 block 内线程显式共享的 SRAM。

### 1.3 CUDA 执行模型

执行层级关系：

```mermaid
flowchart TB
    GRID["Grid<br/>一次 kernel 启动"] --> B0["Block 0"]
    GRID --> B1["Block 1"]
    GRID --> BN["Block N"]
    B0 --> SM0["SM 0"]
    B1 --> SM1["SM 1"]
    BN --> SMN["SM N"]
    SM1 --> W0["Warp 0<br/>32 threads"]
    SM1 --> W1["Warp 1"]
    W0 --> T["Thread 0..31<br/>SIMT 执行"]
```

关键点：

1. **Block 是 SM 的分配单位**：一个 block 只能落在一个 SM 上；一个 SM 可以同时驻留多个 block。Hopper 的 thread block cluster 可以把多个 block 编组到多个 SM 上，但每个 block 仍然只属于一个 SM。
2. **Warp 是调度单位**：32 个线程组成一个 warp，通常执行同一条指令，即 SIMT（Single Instruction, Multiple Threads）。
3. **分支可能发散**：Volta 起支持独立线程调度，warp 内线程走不同分支时可能串行执行，而不是永远锁步。
4. **SM 靠多 warp 隐藏延迟**：一个 warp 等待显存或同步时，warp scheduler 切换到其他就绪 warp。因此**足够的 occupancy 有助于掩盖延迟**，但不是越高越好。

### 1.4 Occupancy

Occupancy 衡量 SM 上实际驻留的 warp 数占最大可容纳 warp 数的比例：

```text
Occupancy = 常驻 warp 数 ÷ SM 最大可容纳 warp 数
```

Hopper 的关键上限：

| 资源 | Hopper 上限 | 说明 |
| --- | --- | --- |
| 每 SM 线程数 | 2048 | 即最多 64 个 warp |
| 每 SM block 数 | 32 | block 太小会先撞到 block 数上限 |
| 每 SM 寄存器 | 64K × 32-bit（256 KB） | 每线程寄存器数 × 线程数 |
| 每 SM shared memory | 228 KB | 单个 block 最多 227 KB |

限制 occupancy 的是「木桶最短的那块板」：寄存器、shared memory、线程数、block 数，哪个先到上限，哪个就是瓶颈。

**例子：** 一个 block 用 1024 个线程、每线程 128 个寄存器，需要 `1024 × 128 = 131,072` 个寄存器，超过 SM 的 65,536 个，**这个 block 无法以该配置启动**。如果通过 `__launch_bounds__` 或 `-maxrregcount` 把寄存器压到 64 个/线程，虽然能启动，但可能产生 register spill；或者把 block 降到 512 线程，此时 occupancy 只有 25%。

> **记住：** Occupancy 是「有多少 warp 常驻」，不是「SM 有多忙」。它能帮助隐藏延迟，但不能单独代表性能。

### 1.5 几个容易混淆的指标

GPU 监控里最容易混用的是「利用率」「SM 活动」「Occupancy」和「管线活动」：

| 指标 | 当前 DCGM 字段 | 含义 | 注意 |
| --- | --- | --- | --- |
| GPU 利用率 | `DCGM_FI_DEV_GPU_UTIL_RATIO`（203；旧名 `DCGM_FI_DEV_GPU_UTIL`） | 采样周期内至少有一个 kernel 在 GPU 上执行的时间占比 | 只说明 GPU「忙」，不代表算力跑满 |
| SM 活动 | `DCGM_FI_PROF_SM_UTIL_RATIO`（1002；exporter 常名 `DCGM_FI_PROF_SM_ACTIVE`） | SM 上至少有一个 warp 处于 active 的周期占比，按所有 SM 平均 | warp 因访存 stall 仍算 active；通常 < 0.5 说明利用不足，≥ 0.8 是有效利用的必要非充分条件 |
| Occupancy | `DCGM_FI_PROF_SM_OCCUPANCY`（1003） | 驻留 warp 数占最大 warp 数的比例 | 反映资源占用，不等于 SM 在有效计算 |
| Tensor Core 活动 | `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`（1004） | Tensor Core 管线活跃的周期占比 | 判断矩阵算力是否真正用上 |
| DRAM 活动 | `DCGM_FI_PROF_DRAM_ACTIVE`（1005） | 显存接口发送/接收数据的周期占比 | 高则更接近 memory-bound |

**为什么 GPU 利用率会骗人：** 一个只占用 1 个 SM 的小 kernel，只要它持续运行，`GPU_UTIL_RATIO` 也可能很高，但 `SM_UTIL_RATIO` 会很低。判断瓶颈时不要只看一个数：

```mermaid
flowchart TD
    A["性能不达预期"] --> U{"GPU_UTIL_RATIO 高?"}
    U -- 否 --> U1["任务没跑满<br/>查调度、数据加载、启动开销"]
    U -- 是 --> B{"SM_UTIL_RATIO 高?"}
    B -- 否 --> B1["并行度不足 / kernel 太小 / 启动开销"]
    B -- 是 --> C{"TENSOR_ACTIVE 高?"}
    C -- 否 --> C1["指令依赖 / occupancy 低 / 非 Tensor 负载"]
    C -- 是 --> D{"DRAM_ACTIVE 高?"}
    D -- 是 --> D1["memory-bound<br/>看带宽与访存效率"]
    D -- 否 --> D2["更接近 compute-bound"]
```

> **注意：** `dcgm-exporter` 的默认 collector 在部分版本仍导出旧指标名，单位也可能是 0–100 而不是 0–1。改告警阈值前先核对实际 `/metrics` 输出。

### 1.6 算力估算

通用公式：

```text
峰值算力 = SM 数 × 每 SM 每周期 FLOPS × 频率
```

以 H100 SXM 的 FP16 Tensor Core 为例：

```text
132 SM × 4 Tensor Core/SM × 1024 FLOP/cycle/Tensor Core × 1.83 GHz ≈ 989 TFLOPS（dense）
```

- 989 TFLOPS 是 **dense FP16** 的官方数字。
- 1,979 TFLOPS 是 **2:4 稀疏**下的数字；常规 dense 模型通常用不到。
- FP8 dense 为 1,979 TFLOPS，2:4 稀疏为 3,958 TFLOPS。
- 1.83 GHz 是按官方 989 TFLOPS 反推的等效频率；实际 boost clock 会随功耗和温度变化。

> **不要用「稀疏翻倍」的数字做容量规划。** 先确认模型和推理框架是否真的利用了 2:4 稀疏；大多数场景应按 dense 算力估算。

### 1.7 常见误区

- ❌ **「SM 之间完全不能通信」**：默认经 L2/global memory；Hopper 的 thread block cluster 内可用 DSMEM 直接访问其他 SM 的 shared memory。
- ❌ **「Occupancy 越高越好」**：足够掩盖延迟即可。盲目追求高 occupancy 可能压缩每线程寄存器，导致 spill 或降低 ILP。
- ❌ **「GPU 利用率 100% 就是算力跑满」**：它只表示有 kernel 在执行，可能是单 SM 小 kernel 或大量 stall。
- ❌ **「所有 H100 都是 132 SM / 80 GB HBM3」**：SXM、PCIe、NVL 的 SM 数、显存和带宽都不同。
- ❌ **「MIG 只切 SM 和显存」**：MIG 还会切 L2 slice、显存控制器和带宽。
- ❌ **「稀疏算力可以无条件翻倍」**：需要模型/权重满足 2:4 稀疏模式。

### 一句话总结

**SM 是 GPU 的「车间」：CUDA Core / Tensor Core 是机床，Warp Scheduler 是工头，Register File 和 Shared Memory 是车间内的工位料架；kernel 的 block 被派发到车间，车间靠同时开多条 warp 流水线来保持机床不闲着。**

---

<a id="hbm"></a>

## 2. HBM / 显存带宽

> **一句话答案：** HBM（High Bandwidth Memory）是 GPU 封装内的堆叠显存，通过超宽总线和 3D 堆叠 DRAM 提供高带宽。它决定「数据供给有多快」，而 SM 决定「算得有多快」。

### 2.1 HBM 是什么

- HBM 把多层 DRAM die 垂直堆叠，通过硅中介层（interposer）与 GPU 连接。
- 相比 GDDR，HBM 的位宽更宽、单位带宽功耗更低，但成本更高，通常用于数据中心 GPU。
- 显存带宽的近似公式：

```text
带宽 = 显存位宽（bit）× 数据速率（Gb/s）÷ 8
```

例如 HBM 的位宽可达数千 bit，因此即使数据速率不如 GDDR，也能获得很高的总带宽。

### 2.2 常见规格

| 平台 | 显存 | 类型 | 带宽 |
| --- | --- | --- | --- |
| A100 SXM | 80 GB | HBM2e | ~2.0 TB/s |
| H100 SXM | 80 GB | HBM3 | 3.35 TB/s |
| H200 SXM | 141 GB | HBM3e | 4.8 TB/s |
| B200 | 192 GB | HBM3e | 8 TB/s |

> 数字用于建立量级直觉，具体以对应型号的 datasheet 为准；同一型号的 SXM / PCIe / NVL 版本也可能不同。

### 2.3 为什么推理常是 memory-bound

用算术强度（Arithmetic Intensity）判断：

```text
Arithmetic Intensity = FLOPs ÷ Bytes
```

H100 SXM 的 FP16 峰值算力约 989 TFLOPS，HBM 带宽 3.35 TB/s，两者的「拐点」约为：

```text
989 TFLOPS ÷ 3.35 TB/s ≈ 295 FLOP/Byte
```

- **算术强度 > 拐点**：更接近 compute-bound，算力是瓶颈。
- **算术强度 < 拐点**：更接近 memory-bound，带宽是瓶颈。

LLM 推理的 Decode 阶段通常是逐 token 的 GEMV/GEMM，算术强度远低于 295 FLOP/Byte，因此**显存带宽往往比峰值算力更能预测吞吐**。Prefill 阶段是较大的 GEMM，算术强度高，更接近 compute-bound。

### 2.4 存储层次

| 层级 | 位置 | 特点 |
| --- | --- | --- |
| Register | SM 内 | 最快，按线程分配 |
| Shared Memory / L1 | SM 内 | 片上 SRAM，低延迟；shared memory 由 block 显式管理 |
| L2 Cache | GPU 内 | 所有 SM 共享，容量小于 HBM，延迟低于 HBM |
| HBM | GPU 封装内 | 容量大、带宽高，但延迟远高于片上 SRAM |

> **不要把 HBM 和 NVLink 混为一谈：** HBM 是 GPU 自己的显存，解决「数据供给」；NVLink 是 GPU 访问另一张 GPU 显存/数据的通路，解决「多卡通信」。

### 一句话总结

**HBM 是 GPU 的「粮仓」：容量决定能放下多大的模型和 KV Cache，带宽决定数据送到 SM 的速度；推理 Decode 阶段通常先撞带宽墙，而不是算力墙。**

---

<a id="summary"></a>

## 3. 一页速记

| 问题 | 记住这一句 |
| --- | --- |
| SM 是什么 | GPU 的核心计算单元；MIG 会切分 SM、L2 slice 和显存资源 |
| Block / Warp | Block 落在单个 SM 上；Warp 是 32 线程的调度单位 |
| Occupancy | 常驻 warp 数 ÷ 最大 warp 数；足够掩盖延迟即可，不是越高越好 |
| GPU_UTIL vs SM_ACTIVE | GPU_UTIL 只表示有 kernel 在跑；SM_ACTIVE 才反映 SM 有多少时间有 warp 驻留 |
| 算力估算 | SM 数 × 每 SM 每周期 FLOPS × 频率；H100 SXM FP16 dense ≈ 989 TFLOPS |
| HBM | 显存带宽决定数据供给；Decode 阶段通常 memory-bound |
| 稀疏算力 | 989 → 1,979 TFLOPS 需要 2:4 稀疏，不能无条件套用 |

---

<a id="references"></a>

## 参考资料

- [NVIDIA H100 Tensor Core GPU Datasheet](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)
- [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- [CUDA C Programming Guide — Compute Capabilities](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capabilities)
- [NVIDIA DCGM — Field Identifiers](https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-ids.html)
- [NVIDIA H200 GPU](https://www.nvidia.com/en-us/data-center/h200/)
- [NVIDIA Blackwell Architecture](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)
