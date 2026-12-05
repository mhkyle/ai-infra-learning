# AI Infra Learning

一个面向 AI Infra（Kubernetes + GPU 节点）的学习工作区，用于沉淀学习路线、分阶段笔记、实验与运维经验。

学习入口：[**doc/RoadMap.md**](doc/RoadMap.md)

## 学习路线

[RoadMap.md](doc/RoadMap.md) 按「硬件 → 软件栈 → 设备分配 → 共享隔离 → 调度队列 → 可观测性与故障闭环」组织，共 6 个阶段（阶段 0 ～ 阶段 5）：

| 阶段 | 重点 | 核心产出 |
| --- | --- | --- |
| [阶段 0](doc/RoadMap.md#phase-0) | 建立 GPU 节点全栈地图 | 能画出从物理 GPU 到 Pod 的完整层次图 |
| [阶段 1](doc/RoadMap.md#phase-1) | GPU 硬件与性能直觉 | 能读懂规格表，判断 compute-bound / memory-bound |
| [阶段 2](doc/RoadMap.md#phase-2) | K8s 如何看见和分配 GPU | 能部署 GPU Operator，解释 Device Plugin / DRA（Dynamic Resource Allocation，动态资源分配） |
| [阶段 3](doc/RoadMap.md#phase-3) | GPU 共享与隔离 | 能对比整卡、MIG、Time-Slicing、MPS、HAMi |
| [阶段 4](doc/RoadMap.md#phase-4) | 调度器与队列 | 能画出训练 Job 从提交到 GPU 分配的链路 |
| [阶段 5](doc/RoadMap.md#phase-5) | 可观测性与故障闭环 | 能用 DCGM / XID / NPD 完成观测、归因、隔离、恢复 |

阶段 0 的详细问答、分层表格与 Mermaid 图示见 [GPU 节点全栈：从物理卡到 Pod](doc/phase-0/GPU-stack-overview.md)。

阶段 1 的硬件笔记见 [GPU 硬件基础](doc/phase-1/GPU-hardware.md)，覆盖 SM、Occupancy、HBM、显存带宽与常见监控指标。

## 仓库内容

```text
.
├── README.md
└── doc/
    ├── RoadMap.md                     # 学习路线图（主文档）
    ├── phase-0/
    │   └── GPU-stack-overview.md      # 阶段 0：GPU 全栈问答与图示
    └── phase-1/
        └── GPU-hardware.md            # 阶段 1：SM、HBM 与显存带宽
```

后续的实验代码、脚本和排障笔记会按阶段补充到 `doc/` 下的对应目录。

## 如何使用

1. 先通读 [doc/RoadMap.md](doc/RoadMap.md)，建立整体认知。
2. 从 [阶段 0 全栈问答](doc/phase-0/GPU-stack-overview.md) 和 [阶段 1 硬件笔记](doc/phase-1/GPU-hardware.md) 开始，先建立全栈视角，再补齐 SM、HBM 与性能直觉。
3. 按阶段推进，完成每个阶段的产出物并勾选自检清单。
4. 完成路线图中的三个动手实验：GPU Operator 部署、共享模式隔离对比、Gang Scheduling 验证。
5. 将实验代码、可复用脚本和排障记录按阶段归档，便于后续复现与对比。

## 快速开始

```bash
git clone <repo-url>
cd ai-infra-learning
```

从阅读 [doc/RoadMap.md](doc/RoadMap.md) 开始。

## 文档约定

- 正文使用中文，技术术语保留英文原文，便于对照官方文档。
- 复杂链路优先使用 Mermaid 图表达，表格用于对比职责、参数和指标。
- 涉及版本行为时，以实际环境的官方文档和支持矩阵为准。

## 约定

- 实验尽量自包含，附带可复现的安装与运行说明。
- 不提交任何密钥、凭证或私有配置。
- 记录实验环境、版本和关键命令，方便后续复现与对比。
