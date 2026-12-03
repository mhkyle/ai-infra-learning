# GPU 节点全栈：从物理卡到 Pod

> 阶段 0 · 建立 GPU 节点全栈地图

| 项目 | 说明 |
| --- | --- |
| 对应阶段 | [阶段 0](../RoadMap.md#phase-0) |
| 目标 | 能画出从物理 GPU 到 Pod 的完整层次图，并说清每一层的职责边界 |
| 前置知识 | Linux 基础、Kubernetes Pod / 调度基础 |
| 参考版本 | Kubernetes 1.34+、NVIDIA Container Toolkit 1.18+、DCGM 4.7+ |
| 说明 | 具体版本行为以实际环境的官方文档和支持矩阵为准 |

本文用 5 个问题串起整条链路：**硬件 → 内核 → 用户态 → K8s 设备层 → 容器运行时 → Pod**。每一节都给出「一句话答案 + 分层表格 + 图示 + 常见误区」。

## 目录

- [Q1：GPU 从物理卡到 Pod 可见，中间经过哪些层？](#q1)
- [Q2：Device Plugin 负责什么？](#q2)
- [Q3：容器运行时和 NVIDIA Container Toolkit 负责什么？](#q3)
- [Q4：调度器负责什么？](#q4)
- [Q5：监控和故障检测分别在哪里介入？](#q5)
- [一页速记](#summary)

---

<a id="q1"></a>

## Q1：GPU 从物理卡到 Pod 可见，中间经过哪些层？

> **一句话答案：** 物理 GPU 先被内核驱动接管并暴露为 `/dev/nvidia*`，再由用户态驱动提供 CUDA/NVML 能力；Kubernetes 通过 Device Plugin（或 DRA Driver）把设备变成可调度资源；Pod 调度到节点后，由容器运行时配合 NVIDIA Container Toolkit（CDI 或 legacy hook）把设备和驱动库注入容器。

### 分层职责

| 层次 | 主要职责 | 关键产物 |
| --- | --- | --- |
| ① 物理硬件 | 提供 SM、显存、NVLink/NVSwitch 等物理能力 | GPU 卡 / SXM 模块、VBIOS |
| ② 宿主机内核 | PCIe 枚举、加载 NVIDIA 内核模块、创建设备节点 | `nvidia.ko`、`nvidia-uvm.ko`、`nvidia-modeset.ko`、`/dev/nvidia*` |
| ③ 用户态驱动 | 提供 CUDA Runtime 与 NVML 等用户态接口 | `libcuda.so`、`libnvidia-ml.so` |
| ④ K8s 设备层 | 发现设备、注册扩展资源、参与调度与分配 | `nvidia.com/gpu`、`ResourceSlice` / `ResourceClaim` |
| ⑤ 容器运行时 | 创建容器、配置 cgroup 与设备注入 | OCI Runtime Spec、CDI spec |
| ⑥ Pod 容器内 | 让进程真正访问 GPU | `/dev/nvidia*`、驱动库、环境变量 |

> **关于形态：** PCIe 卡插在 PCIe 插槽；SXM 是模块/插座形态，多卡之间通过 NVLink 互联。**NVLink 是互联协议，不是主机插槽。**

### 全栈链路

```mermaid
flowchart TD
    subgraph HW["① 硬件层"]
        GPU["GPU 卡<br/>PCIe 卡 / SXM 模块"]
        NV["NVLink / NVSwitch<br/>卡间互联"]
        FW["GPU VBIOS / 固件"]
    end

    subgraph KERNEL["② 宿主机内核层"]
        PCI["PCIe 枚举<br/>lspci 可见"]
        MOD["nvidia.ko<br/>nvidia-uvm.ko<br/>nvidia-modeset.ko"]
        DEV["设备节点<br/>/dev/nvidia0..N<br/>/dev/nvidiactl<br/>/dev/nvidia-uvm"]
    end

    subgraph USER["③ 用户态驱动"]
        LIB["libcuda.so<br/>libnvidia-ml.so / NVML"]
    end

    subgraph K8S["④ Kubernetes 设备层"]
        DP["Device Plugin<br/>或 DRA Driver"]
        KL["kubelet"]
        API["API Server<br/>nvidia.com/gpu: N"]
        SCH["kube-scheduler"]
    end

    subgraph RUNTIME["⑤ 容器运行时层"]
        CRI["containerd / CRI-O"]
        INJ["CDI / NVIDIA Container Toolkit"]
        RUNC["runc / crun"]
    end

    POD["⑥ Pod 容器内<br/>/dev/nvidia* + CUDA 库"]

    GPU --> PCI --> MOD --> DEV --> LIB
    NV -.-> GPU
    FW -.-> GPU
    LIB --> DP --> KL --> API --> SCH
    SCH -->|"调度到节点"| KL
    KL -->|"Allocate / Prepare"| DP
    KL --> CRI --> INJ --> RUNC --> POD
    DP -->|"设备 ID / CDI 设备名"| INJ
```

> **常见误区**
>
> - ❌ “GPU 通过 PCIe 或 NVLink/SXM 插在主机上” —— SXM 是模块形态，NVLink 是互联，二者都不是 PCIe 插槽。
> - ❌ “`NVIDIA_VISIBLE_DEVICES` 提供隔离” —— 它只控制容器能看到哪些设备；真正的隔离来自 MIG、独立进程或时间片等机制。
> - ⚠️ 注入方式已经变化：Toolkit 1.18+ 默认使用 JIT 生成的 CDI，legacy OCI hook 路径已 deprecated。

---

<a id="q2"></a>

## Q2：Device Plugin 负责什么？

> **一句话答案：** Device Plugin 是把「节点上的硬件设备」翻译成 Kubernetes 可调度资源的 gRPC 服务：向 kubelet 注册资源名、持续上报设备健康状态、在容器启动前返回设备注入配置。它**不做调度决策，也不直接操作容器**。

### 本质与部署形态

Device Plugin **本质是一个 gRPC 服务**，NVIDIA 官方实现通常以 **DaemonSet** 部署在每个 GPU 节点上。DaemonSet 只是部署方式，不是协议本身。

### Device Plugin API（v1beta1）的 RPC

| RPC | 作用 | 备注 |
| --- | --- | --- |
| `Register` | 向 kubelet 注册资源名与 socket | 属于 `Registration` service |
| `GetDevicePluginOptions` | 返回插件支持的可选能力 | 只有 `pre_start_required`、`get_preferred_allocation_available` |
| `ListAndWatch` | 持续推送设备列表与健康状态 | kubelet 据此维护 allocatable |
| `GetPreferredAllocation` | 返回优选的设备组合 | 可选 |
| `Allocate` | 返回注入容器的设备、挂载、环境变量 | 调度后、容器创建前调用 |
| `PreStartContainer` | 每次容器启动前调用 | 可选，需 `pre_start_required` |

> **注意：API 中没有 Topology RPC。** NUMA 拓扑通过 `Device.TopologyInfo` 上报，由 kubelet 的 Topology Manager 消费，不是由 `GetDevicePluginOptions` 返回。

### 注册与分配时序

```mermaid
sequenceDiagram
    autonumber
    participant DP as Device Plugin
    participant KL as kubelet
    participant AS as API Server
    participant SCH as kube-scheduler
    participant RT as 容器运行时

    DP->>KL: Register(resourceName=nvidia.com/gpu)
    KL->>DP: ListAndWatch()
    DP-->>KL: 设备列表 + Healthy / Unhealthy
    KL->>AS: 上报节点 allocatable
    SCH->>AS: 读取节点资源并调度
    SCH->>AS: Bind Pod 到目标节点
    KL->>DP: Allocate(deviceIDs)
    DP-->>KL: 设备路径 / 环境变量 / 挂载
    KL->>RT: 创建容器（含设备配置）
    RT-->>KL: 容器启动
```

### 它不负责什么

- ❌ 不做调度决策 —— 由 `kube-scheduler` 根据扩展资源完成；
- ❌ 不直接操作容器 —— 只返回配置，由 kubelet + 容器运行时执行；
- ❌ 不实现 GPU 共享/切分 —— MIG、Time-Slicing、MPS 是不同机制，插件只上报对应资源；
- ❌ **没有 Deallocate RPC** —— Pod 终止后的设备释放由 kubelet 与容器运行时完成。

### 健康状态与局限

NVIDIA Device Plugin 会通过 NVML 检测 XID / ECC 等异常，并在 `ListAndWatch` 中把设备标记为 `Unhealthy`。需要理解它的边界：

| 行为 | 实际语义 |
| --- | --- |
| Unhealthy | 该卡不再被分配，节点可用 GPU 数减 1；节点上其他健康卡仍可调度 |
| 存量 Pod | 不会被驱逐，仍在运行的任务不受影响 |
| 自动恢复 | 通常不会自动恢复，需要重启插件或恢复设备 |
| 开关 | 受 `DP_DISABLE_HEALTHCHECKS` / `DP_ENABLE_HEALTHCHECKS` 控制；默认忽略 XID 13/31/43/45/68/109 |

> **常见误区**
>
> - ❌ “Device Plugin 是一个 DaemonSet” —— 它是 gRPC 服务，DaemonSet 只是常见部署方式。
> - ❌ “时间片复用是 MPS” —— Time-Slicing 与 MPS 是两种不同机制，且互斥；Time-Slicing 不提供隔离。
> - ❌ “Unhealthy 后调度器不再往这个节点调度” —— 只是该卡不再被分配。

---

<a id="q3"></a>

## Q3：容器运行时和 NVIDIA Container Toolkit 负责什么？

> **一句话答案：** 容器运行时负责容器的生命周期、命名空间、cgroup 与 OCI spec 执行；NVIDIA Container Toolkit 负责把 NVIDIA 设备节点、驱动库和必要环境变量注入容器，让容器内可以直接使用 CUDA 和 `nvidia-smi`。

### 职责边界

| 项目 | 容器运行时（containerd / runc） | NVIDIA Container Toolkit |
| --- | --- | --- |
| 核心职责 | 容器生命周期、隔离性、cgroup 设备白名单 | 把 NVIDIA 设备与驱动库注入容器 |
| 是否理解 GPU | 传统路径不理解，只执行 OCI spec；CDI-aware 运行时可按 CDI spec 解析设备 | 理解 `NVIDIA_VISIBLE_DEVICES`、CUDA 库布局与 CDI |
| 典型产物 | 跑起来的隔离环境 | 容器内可用的 CUDA / `nvidia-smi` |

### 两条注入路径

```mermaid
flowchart LR
    KL["kubelet"] --> CRI["containerd / CRI-O"]

    CRI -->|"默认：CDI"| CDI["CDI spec<br/>由 Device Plugin / DRA Driver 生成"]
    CRI -->|"legacy：OCI hook"| NCR["nvidia-container-runtime"]
    NCR --> HOOK["prestart hook<br/>nvidia-container-cli"]
    HOOK --> LIB["libnvidia-container<br/>修改 OCI spec"]

    CDI --> RUNC["runc / crun"]
    LIB --> RUNC
    RUNC --> POD["容器内<br/>/dev/nvidia* + 驱动库"]
```

- **CDI（当前默认）**：Toolkit 1.18+ 默认使用 JIT 生成的 CDI；containerd 1.7+ 支持 CDI，**containerd 2.0 起默认开启**；GPU Operator 25.10+ 默认启用 CDI。
- **legacy OCI hook（已 deprecated）**：`nvidia-container-runtime` 是 `runc`/`crun` 的薄包装，启动前注入 prestart hook 调用 `nvidia-container-cli`。

### 正确的 OCI 设备白名单写法

OCI Runtime Spec 没有 `deviceCgroupRules` 字段。设备 cgroup 规则应写在 `linux.resources.devices`：

```json
{
  "linux": {
    "resources": {
      "devices": [
        {
          "allow": true,
          "type": "c",
          "major": 195,
          "minor": null,
          "access": "rwm"
        }
      ]
    }
  }
}
```

`minor: null` 表示匹配该主设备号下的所有次设备号；`/dev/nvidia*` 的主设备号通常是 195。

> **常见误区**
>
> - ❌ `"deviceCgroupRules": ["c 195:* rwm"]` —— 不是 OCI 规范字段，实际不会生效。
> - ❌ “containerd 完全不懂 GPU” —— 传统路径成立，但 CDI-aware 运行时可以按 CDI spec 解析设备。
> - ❌ “`NVIDIA_VISIBLE_DEVICES` 是隔离手段” —— 它只做可见性选择。

---

<a id="q4"></a>

## Q4：调度器负责什么？

> **一句话答案：** kube-scheduler 只负责「这个 Pod 该落在哪台节点」：按资源数量做 Filter、按策略做 Score、最后 Bind。它不关心 GPU 型号、驱动版本，也不决定具体用哪一张卡——具体设备由 Device Plugin 的 `Allocate` 或 DRA 的 `Prepare` 决定。

### 调度流程

```mermaid
flowchart LR
    POD["Pod<br/>limits: nvidia.com/gpu: 2"] --> FIL["Filter<br/>NodeResourcesFit"]
    FIL --> SCO["Score<br/>LeastAllocated / MostAllocated"]
    SCO --> BIND["Bind"]
    BIND --> KL["目标节点 kubelet"]
    KL --> ALLOC["Device Plugin Allocate<br/>或 DRA Prepare"]
    ALLOC --> RUN["容器启动"]
```

### 关键点

| 环节 | 说明 |
| --- | --- |
| Filter | 只保留 `allocatable - 已分配 ≥ 请求量` 的节点，本质是数字减法 |
| Score | `NodeResourcesFit` 提供 `LeastAllocated`（打散）与 `MostAllocated`（binpack）策略 |
| Bind | 通过 Binding API 把 Pod 与节点绑定 |
| 设备选择 | 由 `Allocate`（Device Plugin）或 `Prepare`（DRA）完成，调度器只认数量或结构化声明 |

> 旧文档中的 `LeastRequestedPriority` / `MostRequestedPriority` 是历史名称，现代配置对应 `NodeResourcesFit` 的 `LeastAllocated` / `MostAllocated`。

### DRA 的版本演进

DRA（Dynamic Resource Allocation）是 Device Plugin 架构的**替代方案**，而不只是「另一个驱动」：它通过 `DeviceClass`、`ResourceSlice`、`ResourceClaim` 结构化表达设备属性与分配需求。

| Kubernetes 版本 | DRA 状态 |
| --- | --- |
| 1.26 | Alpha |
| 1.32 | Beta |
| 1.34 | 核心 API GA，**默认启用** |
| 1.35+ | 持续稳定化 |

### NVIDIA DRA Driver 当前支持状态

NVIDIA 已将 GPU DRA Driver 捐赠给 CNCF，项目现为 `kubernetes-sigs/dra-driver-nvidia-gpu`。截至 0.5.x / GPU Operator 26.7：

| 能力 | 状态 | 默认 |
| --- | --- | --- |
| 整卡与现有 MIG 设备分配 | GA | 启用 |
| ComputeDomains（Multi-Node NVLink / MNNVL） | GA | 启用 |
| Time-Slicing、MPS、DynamicMIG | Alpha | 关闭 |
| ConsumableShares、NVML 设备健康检查、VFIO Passthrough | Alpha | 关闭 |

> **部署注意：** 独立 Helm 安装需要设置 `gpuResourcesEnabledOverride=true`，因为 DRA Driver 目前还不能与标准 Device Plugin 同时运行（受 KEP 5004 约束）。通过 GPU Operator 管理时，使用 `GPUCluster` 资源而不是 `ClusterPolicy`。

### 调度器不管的事

| 事项 | 负责方 |
| --- | --- |
| GPU 是否健康、驱动是否装好 | Device Plugin / DRA Driver 上报 + kubelet 维护 allocatable |
| 容器里能否真正看到 GPU | 容器运行时 + NVIDIA Container Toolkit |
| 选哪几张具体的卡 | Device Plugin `Allocate` 或 DRA `Prepare` |
| 同节点 GPU 与 CPU 的 NUMA 亲和 | kubelet Topology Manager |
| GPU 型号区分 | 节点 label + `nodeSelector`/`nodeAffinity`；taint 必须配 toleration |

> **常见误区**
>
> - ❌ “DRA 是 1.26+ 渐进 GA” —— 1.26 Alpha、1.32 Beta、**1.34 GA 并默认启用**。
> - ❌ “打个 taint 就能区分 GPU 型号” —— taint 会拒绝没有 toleration 的 Pod，型号选择应使用 label + affinity。
> - ❌ “调度器知道 GPU 型号和健康状态” —— 健康状态体现在 allocatable，型号需要额外 label。

---

<a id="q5"></a>

## Q5：监控和故障检测分别在哪里介入？

> **一句话答案：** 监控回答「现在状态如何」，由 DCGM Exporter 采集 GPU 硬件指标、kube-state-metrics 提供资源分配视图；故障检测回答「哪里坏了、要不要隔离」，按硬件 → NVML/DCGM → Device Plugin → 节点 → 任务逐层升级，最终形成「观测 → 归因 → 隔离 → 恢复」的闭环。

### 监控数据链路

```mermaid
flowchart LR
    OBS["观测<br/>DCGM Exporter / Prometheus"] --> ATTR["归因<br/>XID / ECC / SM_UTIL / DRAM_UTIL"]
    ATTR --> ISO["隔离<br/>Device Plugin Unhealthy / NPD / drain"]
    ISO --> REC["恢复<br/>重启插件 / reset / 换卡 / 迁移"]
    REC --> OBS
```

| 层级 | 组件 | 能回答的问题 |
| --- | --- | --- |
| GPU 硬件 / 驱动 | DCGM + DCGM Exporter | 利用率、显存、温度、功耗、ECC、XID、NVLink |
| K8s 资源视图 | kube-state-metrics | 哪个 Pod 申请了多少 GPU、节点还剩多少 |
| 容器资源 | cAdvisor | 容器 CPU / 内存等通用指标；**不提供 GPU 进程级指标** |
| 展示与告警 | Prometheus + Grafana + Alertmanager | 趋势、面板、告警 |

### DCGM 字段名（按最新规范）

DCGM 4.6 起对大量字段做了重命名，旧名保留为 deprecated alias。写文档和告警时建议使用规范名：

| 用途 | 常见旧名 | 当前规范名 | 说明 |
| --- | --- | --- | --- |
| GPU 利用率 | `DCGM_FI_DEV_GPU_UTIL` (203) | `DCGM_FI_DEV_GPU_UTIL_RATIO` (1613) | 0.0–1.0；旧字段为整数百分比，已 deprecated |
| 显存 | `DCGM_FI_DEV_FB_USED` / `DCGM_FI_DEV_FB_FREE` | `DCGM_FI_DEV_FB_USED_BYTES` / `DCGM_FI_DEV_FB_FREE_BYTES` | 新字段以字节为单位 |
| ECC 单比特 | `DCGM_FI_DEV_ECC_SBE` | `DCGM_FI_DEV_ECC_SBE_VOL_TOTAL` / `_AGG_TOTAL` | 原写法不存在 |
| ECC 双比特 | `DCGM_FI_DEV_ECC_DBE` | `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL` / `_AGG_TOTAL` | 原写法不存在 |
| XID | `DCGM_FI_DEV_XID_ERRORS` | `DCGM_FI_DEV_XID_ERROR` (230) | 旧名为 deprecated alias |
| SM 活动 | `DCGM_FI_PROF_SM_ACTIVE` | `DCGM_FI_PROF_SM_UTIL_RATIO` | 4.6 起重命名 |
| DRAM 活动 | `DCGM_FI_PROF_DRAM_ACTIVE` | `DCGM_FI_PROF_DRAM_UTIL_RATIO` | 4.6 起重命名 |

> **注意：** `dcgm-exporter` 的默认 collector 配置在部分版本中仍导出旧指标名（例如 `DCGM_FI_DEV_GPU_UTIL`），但底层可能已映射到 `..._RATIO` 字段。升级 exporter 或改告警阈值前，先核对实际 `/metrics` 输出和单位。

### 如何组合判断瓶颈

| 现象 | 可能原因 |
| --- | --- |
| 高 `GPU_UTIL_RATIO` + 低 `SM_UTIL_RATIO` | 启动开销、同步阻塞或内存争用 |
| 高 `SM_UTIL_RATIO` + 低 `DRAM_UTIL_RATIO` | 更接近计算受限 |
| 推理 Decode 阶段高显存带宽占用 | 通常 memory-bound，显存带宽是主要瓶颈 |

`GPU_UTIL_RATIO` 只表示「采样周期内有 kernel 在执行」，**不代表 GPU 被用满了**；SM 活动 0.8 以上是有效利用的必要条件，低于 0.5 通常说明利用不足。

### 故障检测按层介入

| 层级 | 检测手段 | 处置动作 |
| --- | --- | --- |
| 硬件 / 驱动 | `dmesg` / `nvidia-smi -q` 中的 XID、ECC DBE、掉卡、PCIe 重传 | 驱动复位（`nvidia-smi --gpu-reset`）或物理换卡 |
| NVML / DCGM | 设备不可访问、`dcgmi health` 诊断 | 输出诊断结果供上游消费 |
| Device Plugin | NVML 检测到 XID / ECC / 掉卡，标记 `Unhealthy` | 该卡从 allocatable 移除；**存量 Pod 不驱逐** |
| K8s 节点 | Node Conditions、节点心跳超时 | 节点 `NotReady` 后触发 taint 驱逐 |
| Pod / 任务 | CrashLoopBackOff、CUDA 错误退出码、NCCL 超时 | 上层平台重试或迁移任务 |
| 告警 / 自愈 | Alertmanager 规则 | 通知人工；进阶可自动 drain + 工单 |

### 关键约束

> **PDB 的边界**
>
> `PodDisruptionBudget` 只保护**自愿驱逐**（如 `kubectl drain` 走 Eviction API）。节点失联后的 taint 驱逐属于非自愿中断，**不查询 PDB**。

> **`nvidia-smi --gpu-reset` 的约束**
>
> 需要 root；设备不能被任何进程占用；NVLink 拓扑下通常需要整组一起 reset；Ampere+ 支持单卡 reset，但 NVSwitch 场景还涉及 Fabric Manager；reset 不保证成功，生产环境不推荐作为常规手段，健康异常时应结合诊断结果决定是否换卡或重启节点。

> **Device Plugin 的局限**
>
> 标记 `Unhealthy` 只影响新调度，不会驱逐已在运行的任务，也不会自动恢复。业务级自愈仍需依赖 DCGM 告警、训练框架的 checkpoint/重启和平台侧迁移策略。

---

<a id="summary"></a>

## 一页速记

```mermaid
flowchart TD
    A["物理 GPU"] --> B["内核驱动 + /dev/nvidia*"]
    B --> C["用户态 CUDA / NVML"]
    C --> D["Device Plugin / DRA<br/>注册与分配"]
    D --> E["kube-scheduler<br/>只做放置决策"]
    E --> F["kubelet + 容器运行时"]
    F --> G["CDI / Toolkit<br/>注入设备与驱动库"]
    G --> H["Pod 内可见 GPU"]
    D --> I["DCGM Exporter<br/>观测与告警"]
    I --> J["Unhealthy / NPD<br/>隔离故障卡"]
    J --> K["reset / 换卡 / 迁移<br/>恢复"]
```

| 问题 | 记住这一句 |
| --- | --- |
| 全栈经过哪些层 | 硬件 → 内核 → 用户态 → 设备层 → 运行时 → Pod |
| Device Plugin 做什么 | 注册资源、上报健康、返回注入配置；不调度、不操作容器 |
| 运行时与 Toolkit 分工 | 运行时管生命周期，Toolkit 管 GPU 注入 |
| 调度器做什么 | 只按数量或结构化声明选节点，不选具体卡 |
| 监控与故障 | DCGM 观测、Device Plugin 隔离、平台层恢复 |
