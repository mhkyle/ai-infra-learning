# AI Infra 学习路线图

> **AI Infra（K8s + GPU 节点）学习方案**

| 项目 | 说明 |
| --- | --- |
| 适用对象 | 已有 K8s 基础，准备从事 AI Infra / GPU 节点相关工作 |
| 目标周期 | 4～5 周 |
| 核心目标 | 形成「GPU 节点上线 → 调度分配 → 共享隔离 → 可观测性 → 故障闭环」的完整能力 |
| 说明 | 具体产品能力与版本矩阵以实际环境的官方文档为准 |

---

## 目录

- [1. 总体思路](#overview)
- [2. 能力地图](#capability-map)
- [3. 学习阶段安排](#phases)
  - [阶段 0：建立 GPU 节点全栈地图](#phase-0)
  - [阶段 1：GPU 硬件与性能直觉](#phase-1)
  - [阶段 2：K8s 如何看见和分配 GPU](#phase-2)
  - [阶段 3：GPU 共享与隔离](#phase-3)
  - [阶段 4：调度器与队列](#phase-4)
  - [阶段 5：可观测性与故障闭环](#phase-5)
- [4. 建议时间表](#schedule)
- [5. 必须动手的三个实验](#labs)
- [6. 自检清单](#checklist)
- [7. 推荐学习材料](#materials)
- [8. 关键术语速查](#glossary)

---

<a id="overview"></a>

## 1. 总体思路

学习主线按以下顺序推进：

```mermaid
flowchart TD
    A["GPU 硬件感知"] --> B["软件栈原理"]
    B --> C["K8s 设备分配"]
    C --> D["GPU 共享与隔离"]
    D --> E["调度与队列"]
    E --> F["可观测性与故障闭环"]
```

> **核心判断**
>
> GPU 集群最难的部分通常不是「装 CUDA」，而是长期保持驱动、运行时、设备插件、调度策略和监控数据彼此兼容。

入职后的大部分工作会集中在：

- 兼容性；
- 隔离边界；
- 调度策略；
- 故障检测与自动隔离；
- 资源利用率与性能可观测性。

---

<a id="capability-map"></a>

## 2. 能力地图

需要建立从硬件到 Pod 的完整层次图：

```mermaid
flowchart TD
    HW["GPU 硬件<br/>SM / HBM / NVLink / NVSwitch"]
    SW["驱动 / CUDA Runtime / Container Toolkit"]
    DEV["Device Plugin 或 DRA Driver<br/>设备发现与分配"]
    SCHED["kubelet / scheduler / 队列系统<br/>Kueue、Volcano"]
    SHARE["GPU 共享与隔离<br/>整卡 / MIG / Time-Slicing / MPS"]
    OBS["可观测性（DCGM Exporter）<br/>故障检测（NPD / XID）"]

    HW -->|"硬件层"| SW
    SW -->|"软件栈"| DEV
    DEV -->|"资源暴露"| SCHED
    SCHED -->|"放置决策"| SHARE
    SHARE -->|"运行保障"| OBS
```

---

<a id="phases"></a>

## 3. 学习阶段安排

<a id="phase-0"></a>

### 阶段 0：建立 GPU 节点全栈地图

| 建议时间 | 目标 |
| --- | --- |
| 1～2 天 | 先建立全局视角，后续学习都挂到这张图上 |

> **详细讲解：** [GPU 节点全栈：从物理卡到 Pod](phase-0/GPU-stack-overview.md)

**需要能回答：**

- GPU 从物理卡到 Pod 可见，中间经过哪些层？
- Device Plugin 负责什么？
- 容器运行时和 NVIDIA Container Toolkit 负责什么？
- 调度器负责什么？
- 监控和故障检测分别在哪里介入？

**产出物：**

- [ ] 能独立画出上述全栈层次图；
- [ ] 能解释每一层的职责边界；
- [ ] 能说出「Pod 起不来但 GPU 正常」和「GPU 异常但 Pod 已运行」分别该查哪一层。

---

<a id="phase-1"></a>

### 阶段 1：GPU 硬件与性能直觉

| 建议时间 | 目标 |
| --- | --- |
| 3～4 天 | 不要求写 CUDA Kernel，但要能看懂 GPU 规格、判断瓶颈、理解拓扑 |

**必须理解的概念**

| 概念 | 为什么重要 |
| --- | --- |
| SM（Streaming Multiprocessor） | GPU 计算单元，MIG 切分的本质是切 SM 和显存 |
| HBM / 显存带宽 | 推理 Decode 阶段通常 memory-bound，带宽比峰值算力更能预测吞吐 |
| NVLink / NVSwitch | 节点内多卡通信的物理基础，影响拓扑感知调度 |
| PCIe 拓扑 / NUMA | 单卡场景下也会影响性能 |

**CUDA 执行模型：学到「能读懂」即可**

重点掌握：

- **Thread → Warp**：32 个线程一个 Warp，是硬件调度和执行的基本单位；
- **Block → SM**：Block 被分配到 SM，Block 内线程共享 Shared Memory；
- **Grid**：通常设为 SM 数量的若干倍，用于隐藏延迟；
- **显存层次**：Register → Shared Memory → Global Memory（HBM）。

需要能解释：

- 为什么 Block size 通常是 32 的倍数；
- 为什么 Shared Memory 可以减少 Global Memory 访问；
- 为什么推理场景经常先看显存带宽而不是只看峰值算力。

**产出物：**

- [ ] 能解释 SM、HBM、NVLink 对调度和性能的影响；
- [ ] 能读懂常见 GPU 规格表；
- [ ] 能区分 compute-bound 与 memory-bound 的典型表现。

---

<a id="phase-2"></a>

### 阶段 2：K8s 如何看见和分配 GPU

| 建议时间 | 目标 |
| --- | --- |
| 5～7 天 | 这是核心战场，需要深入到能独立部署、调试和解释每一步 |

```mermaid
flowchart LR
    JOB["训练 / 推理 Job"] --> SCH["调度器<br/>kube-scheduler / Volcano / Kueue"]
    SCH --> DEV["Device Plugin / DRA"]
    DEV --> KL["kubelet"]
    KL --> RT["容器运行时<br/>NVIDIA Container Toolkit"]
    RT --> POD["Pod 内可见 GPU"]
```

#### 2.1 Device Plugin

NVIDIA Device Plugin 以 DaemonSet 形式运行在 GPU 节点上，通过 NVML 发现 GPU 数量、显存、计算能力和互联拓扑，并向 kubelet 注册扩展资源 `nvidia.com/gpu`。

需要理解：

- Pod 通过 `resources.limits` 请求整数个 GPU；
- kube-scheduler 基于扩展资源做放置决策；
- 扩展资源只能整数请求，这是后续共享方案出现的直接原因；
- Device Plugin 的 `Allocate` 与 kubelet / 容器运行时的设备释放边界（Device Plugin API 没有 Deallocate RPC）。

#### 2.2 GPU Operator

GPU Operator 将以下组件作为可协调升级的软件栈管理：

- NVIDIA 驱动；
- Container Toolkit；
- Device Plugin；
- GPU Feature Discovery；
- MIG Manager；
- DCGM Exporter。

需要理解：

- Operator 减少手工安装，但不意味着可以随意跨版本组合；
- 生产升级仍需核对 Kubernetes、OS、内核、驱动和 Operator 的支持矩阵；
- 「Pod 起来了但 nvidia-smi 报错」可能出在驱动、Toolkit、Device Plugin 或 CDI 层。

#### 2.3 从 Device Plugin 到 DRA

传统 Device Plugin 只能表达「节点上有几个 GPU」，无法表达：

- 特定型号；
- 特定显存；
- 多卡之间的 NVLink 拓扑；
- 更细粒度的设备属性。

DRA（Dynamic Resource Allocation）通过 DeviceClass、ResourceSlice、ResourceClaim 结构化表达设备属性和分配需求，被视为 Device Plugin 架构的替代方案，而不只是「另一个驱动」。它在 Kubernetes 1.26 进入 Alpha，1.32 进入 Beta，**1.34 GA 并默认启用**。

NVIDIA 已将 GPU DRA Driver 捐赠给 CNCF，项目现为 `kubernetes-sigs/dra-driver-nvidia-gpu`。截至 0.5.x / GPU Operator 26.7：

| 能力 | 状态 | 默认 |
| --- | --- | --- |
| 整卡与现有 MIG 设备分配 | GA | 启用 |
| ComputeDomains（Multi-Node NVLink） | GA | 启用 |
| Time-Slicing、MPS、DynamicMIG | Alpha | 关闭 |
| ConsumableShares、NVML 设备健康检查、VFIO Passthrough | Alpha | 关闭 |

> **部署注意：** 独立 Helm 安装需要设置 `gpuResourcesEnabledOverride=true`，因为 DRA Driver 目前还不能与标准 Device Plugin 同时运行（受 KEP 5004 约束）。

> **记住：** Device Plugin 表达数量，DRA 表达属性。

**产出物：**

- [ ] 能独立部署 GPU Operator；
- [ ] 能解释 Device Plugin 注册链路；
- [ ] 能说清 DRA 与 Device Plugin 的差异；
- [ ] 能定位 nvidia-smi 失败的大致层次。

---

<a id="phase-3"></a>

### 阶段 3：GPU 共享与隔离

| 建议时间 | 目标 |
| --- | --- |
| 5～7 天 | 回答核心问题：一张卡如何安全地分给多个 Pod |

**四种主流机制对比**

| 机制 | 隔离强度 | 适用场景 | 关键限制 |
| --- | --- | --- | --- |
| 整卡独占 | 显存 + 计算完全独占 | 训练、延迟敏感推理 | 小任务利用率低 |
| MIG | 硬件级显存和故障隔离 | 多租户推理、A100/H100 等 | 档位固定，切换可能需清空任务 |
| Time-Slicing | 仅时间复用，无显存/故障隔离 | Notebook、开发测试 | 一个 Pod OOM 可能拖垮同卡其他任务 |
| MPS | CUDA 进程级并发 | 同一信任域的小任务 | 运维和隔离模型复杂 |

> **常见误解**
>
> `nvidia.com/gpu: 4` 在共享模式下不代表获得四张独占卡的算力；Time-Slicing 申请多个共享资源也不等于按比例获得算力。

#### HAMi

HAMi 是社区活跃的 GPU 共享项目，核心组件：

- **hami-scheduler**：作为 kube-scheduler extender，负责 vGPU 分配决策；
- **hami-device-plugin**：向 kubelet 注册 vGPU 资源，完成设备挂载；
- **HAMi-core（libvgpu.so）**：在容器内拦截 CUDA 调用，实现显存与算力的资源限额；它提供的是限额而非 MIG 那样的硬件隔离。

需要理解：

- HAMi 不取代调度器，而是接入 Volcano、Kueue、Koordinator、KAI Scheduler 等生态；
- Volcano 负责成团和批调度；
- Kueue 负责队列准入和公平配额；
- GPU 资源限额由 HAMi-core 完成，硬件级隔离仍应使用 MIG。

**产出物：**

- [ ] 能对比 MIG / Time-Slicing / HAMi；
- [ ] 能解释「整数 GPU」限制；
- [ ] 能说清资源限额与硬件隔离的实现位置；
- [ ] 能解释共享模式下 OOM 的影响范围。

---

<a id="phase-4"></a>

### 阶段 4：调度器与队列

| 建议时间 | 目标 |
| --- | --- |
| 3～4 天 | 分清「资源暴露」和「放置决策」的层次 |

| 组件 | 职责 |
| --- | --- |
| kube-scheduler + HAMi extender | 单任务、独立调度，适合在线推理共享场景 |
| Volcano | Gang Scheduling、多级队列、公平份额，面向训练和批处理 |
| Kueue | 架在默认调度器之上的作业准入和配额层，通过 ResourceFlavor / ClusterQueue 管理公平性 |
| KAI Scheduler | NVIDIA 开源 AI 批调度器，提供 PodGroup、层级公平队列、Fractional GPU 和拓扑感知放置 |

```mermaid
flowchart TB
    JOB["训练 / 推理作业"]
    ADM["队列与准入<br/>Kueue：ResourceFlavor / ClusterQueue"]
    BATCH["批调度<br/>Volcano / KAI Scheduler：Gang、多级队列"]
    PLACE["放置决策<br/>kube-scheduler + HAMi extender"]
    ISO["隔离执行<br/>MIG / HAMi-core"]

    JOB --> ADM
    JOB --> BATCH
    ADM --> PLACE
    BATCH --> PLACE
    PLACE --> ISO
```

典型生产方案可能是多层层叠：

```text
MIG 做硬件隔离
  + Kueue 做队列公平
  + DCGM 做监控
  + 拓扑感知做放置
```

**产出物：**

- [ ] 能画出「一个训练 Job 从提交到 GPU 分配」的完整链路；
- [ ] 能指出每一层在哪里介入；
- [ ] 能区分「调度」与「隔离」的职责。

---

<a id="phase-5"></a>

### 阶段 5：可观测性与故障闭环

| 建议时间 | 目标 |
| --- | --- |
| 贯穿始终 | 入职后持续深入 |

GPU 节点运维不是装好就结束，而是形成闭环：

```mermaid
flowchart LR
    OBS["观测<br/>DCGM Exporter"] --> ATTR["归因<br/>指标组合 / XID / SXID"]
    ATTR --> ISO["隔离<br/>NPD + Device Plugin"]
    ISO --> REC["恢复<br/>节点级 / 卡级故障域"]
    REC --> OBS
```

#### 监控：不要只看 GPU 利用率

DCGM Exporter 指标中，关键不是单一 `DCGM_FI_DEV_GPU_UTIL_RATIO`，而是组合判断：

| 现象 | 可能原因 |
| --- | --- |
| 高 `GPU_UTIL_RATIO` + 低 `SM_UTIL_RATIO` | 启动开销、同步阻塞或内存争用 |
| 高 `SM_UTIL_RATIO` + 低 `DRAM_UTIL_RATIO` | 更接近计算受限 |
| 推理 Decode 阶段高带宽占用 | 通常 memory-bound，显存带宽是主要瓶颈 |

#### 故障：XID / SXID 与自动隔离

Node Problem Detector（NPD）可检测 GPU 的 XID/SXID 异常，并配合 Device Plugin 或共享 GPU 方案对异常 GPU 进行隔离，使同一节点上正常 GPU 可以继续服务。

需要理解：

- 常见 XID 码的含义；
- NPD 的检测和隔离链路；
- 「节点级故障域」与「卡级故障域」的区别；
- 万卡集群中训练任务容错与 GPU 隔离的关系。

**产出物：**

- [ ] 能用 DCGM 指标判断瓶颈类型；
- [ ] 能读懂常见 XID；
- [ ] 能描述 NPD 隔离流程；
- [ ] 能区分节点级和卡级故障处理策略。

---

<a id="schedule"></a>

## 4. 建议时间表

| 阶段 | 建议时间 | 自检标准 | 状态 |
| --- | --- | --- | --- |
| 全栈地图 + GPU 硬件 | 4～5 天 | 能画出从 SM/HBM 到 Pod 的层次图，解释显存带宽为何常是推理瓶颈 | ☐ |
| Device Plugin / Operator / DRA | 5～7 天 | 能独立部署 GPU Operator，解释 Device Plugin 注册链路，说清 DRA 与 Device Plugin 差异 | ☐ |
| GPU 共享与隔离 | 5～7 天 | 能对比 MIG / Time-Slicing / HAMi，解释「整数 GPU」限制，以及资源限额与硬件隔离的实现位置 | ☐ |
| 调度器与队列 | 3～4 天 | 能画出 Volcano / Kueue / HAMi extender 协作关系，区分「调度」与「隔离」职责 | ☐ |
| 可观测性与故障 | 持续 | 能用 DCGM 指标判断瓶颈类型，读懂 XID 并描述 NPD 隔离流程 | ☐ |

```mermaid
gantt
    title 建议学习节奏（示意，可按入职日期平移）
    dateFormat YYYY-MM-DD
    axisFormat %m/%d
    section 基础
    阶段 0 · 全栈地图          :p0, 2026-01-05, 2d
    阶段 1 · GPU 硬件与性能    :p1, after p0, 4d
    section 核心
    阶段 2 · K8s 设备分配      :p2, after p1, 7d
    阶段 3 · 共享与隔离        :p3, after p2, 7d
    section 运维
    阶段 4 · 调度器与队列      :p4, after p3, 4d
    阶段 5 · 可观测与故障      :p5, 2026-01-05, 30d
```

---

<a id="labs"></a>

## 5. 必须动手的三个实验

### 实验一：GPU Operator 全栈部署与破坏性验证

- [ ] 用 GPU Operator 在一个节点上拉起完整栈；
- [ ] 故意破坏一个版本约束；
- [ ] 观察哪一层先报错；
- [ ] 记录排障路径。

### 实验二：共享模式隔离行为对比

- [ ] 在同一张卡上分别用 Time-Slicing 和 HAMi 跑两个 Pod；
- [ ] 制造 OOM；
- [ ] 观察隔离行为差异；
- [ ] 记录一个 Pod 异常是否影响同卡其他 Pod。

### 实验三：Gang Scheduling 验证

- [ ] 提交一个多卡 Gang 任务；
- [ ] 用 Volcano 验证「部分 Pod 无法调度时整组不启动」；
- [ ] 观察 pending reason；
- [ ] 记录调度器事件和队列状态。

---

<a id="checklist"></a>

## 6. 自检清单

### 硬件与性能

- [ ] 能解释 SM、HBM、NVLink、NUMA 的作用；
- [ ] 能区分 compute-bound 与 memory-bound；
- [ ] 能读懂 GPU 规格表。

### K8s 设备分配

- [ ] 能解释 Device Plugin 注册链路；
- [ ] 能独立部署 GPU Operator；
- [ ] 能说清 DRA 与 Device Plugin 的差异；
- [ ] 能定位 nvidia-smi 失败的层次。

### 共享与隔离

- [ ] 能对比整卡、MIG、Time-Slicing、MPS；
- [ ] 能解释 HAMi 三个核心组件；
- [ ] 能说明共享模式下 OOM 的影响范围。

### 调度与队列

- [ ] 能画出训练 Job 从提交到 GPU 分配的链路；
- [ ] 能区分 Volcano、Kueue、KAI Scheduler 的职责；
- [ ] 能解释 Gang Scheduling 的价值。

### 可观测性与故障

- [ ] 能用 DCGM 指标组合判断瓶颈；
- [ ] 能读懂常见 XID；
- [ ] 能描述 NPD 检测与隔离流程；
- [ ] 能区分节点级和卡级故障域。

---

<a id="materials"></a>

## 7. 推荐学习材料

**CUDA 与 GPU 基础**

- CUDA 官方 Programming Guide 前 3～4 章；
- Caltech CS 179 GPU Computing 讲义中 Warp 和 memory hierarchy 部分。

**Kubernetes 设备与调度**

- NVIDIA Device Plugin 官方文档；
- NVIDIA GPU Operator 官方文档；
- Kubernetes DRA 官方文档；
- Volcano、Kueue、KAI Scheduler 官方文档。

**GPU 共享与隔离**

- HAMi 官方文档与架构说明。

**监控与故障**

- DCGM Exporter 指标说明。

---

<a id="glossary"></a>

## 8. 关键术语速查

| 术语 | 含义 |
| --- | --- |
| SM | Streaming Multiprocessor，GPU 计算单元 |
| HBM | 高带宽显存 |
| NVLink / NVSwitch | 节点内多卡高速互联 |
| Device Plugin | 向 kubelet 注册扩展资源的机制 |
| DRA | Dynamic Resource Allocation，结构化设备分配模型 |
| MIG | Multi-Instance GPU，硬件级 GPU 切分 |
| MPS | Multi-Process Service，CUDA 进程级并发 |
| Time-Slicing | GPU 时间片复用 |
| HAMi | 社区 GPU 共享与隔离项目 |
| DCGM | NVIDIA GPU 监控与诊断工具 |
| XID | NVIDIA GPU 错误码 |
| NPD | Node Problem Detector，节点问题检测组件 |
| Gang Scheduling | 一组 Pod 要么全部启动，要么全部不启动 |
