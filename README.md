# ops-ttir-dev

直接修改 Triton TTIR 的算子优化实验，首个算子为 LayerNorm forward。

[全项目实验报告](all_report.md) 汇总 13 项实验的 379 个 shape。每个算子目录都可以直接查看原始 Triton 源码、对比两份 TTIR，再阅读优化报告。

```text
<算子>/
├── original_triton.py
├── baseline.ttir
├── optimized.ttir
├── report.md
├── ttir/                 # 多配置或多阶段算子的全部分组及 shape 索引
└── tmp/
```

前三个文件是指向本算子归档文件的相对符号链接。`report.md` 开头列出所选 kernel、适用的 shape 或配置族、文件来源和 SHA256。多配置或多阶段算子的顶层两份 TTIR 仅作为示例。查看完整基线时打开该算子的 `ttir/README.md`，按 shape 找到实际使用的配置和 kernel。`tmp/` 保存冻结输入、上游快照、脚本、历轮候选、原始计时和可再生成的编译产物。复现实验时保留整个目录。

**分组 TTIR 快速入口**：[MM](mm/ttir/README.md)（31 个 shape、6 个 autotune 获选配置族）、[Mean](mean/ttir/README.md)（26 组）、[LogSumExp](logsumexp/ttir/README.md)（29 组）、[Sum](sum/ttir/README.md)（两阶段共 39 份基线）、[LayerNorm dX](layer_norm_backward_dx/ttir/README.md)（5 组）、[INT4 GEMM](int4_gemm/ttir/README.md)、[MoE routing](moe_routing/ttir/README.md)、[Norm＋量化](norm_quant/ttir/README.md)、[Attention dK/dV](attention_dkdv/ttir/README.md)、[Partial Top-K](partial_topk/ttir/README.md)。Vector Add、LayerNorm 前向和 VarMean 的报告矩阵各使用一份基线，可直接查看顶层文件。

基础算子报告：[Vector Add](vector_add/report.md)、[LayerNorm 前向](layer_norm/report.md)、[LayerNorm 反向 dX](layer_norm_backward_dx/report.md)、[MM](mm/report.md)、[Mean](mean/report.md)、[VarMean](var_mean/report.md)、[Sum](sum/report.md)、[LogSumExp](logsumexp/report.md)。五个复杂算子的报告见下表。

跨算子的统一实验要求见 [TTIR_EXPERIMENT_REQUIREMENTS.md](TTIR_EXPERIMENT_REQUIREMENTS.md)，包含环境、baseline 冻结、Triton 原生编译/加载/启动链及验证规范。

跨算子复用的优化知识见 [knowledge/README.md](knowledge/README.md)：TTIR 的表达力边界、已验技术目录、失败模式、诊断读法，以及每个数字的证据索引。

## 五个复杂算子的扩展实验

五项实验各自在独立算子目录组织，统一沿用LayerNorm的“契约→验证→主复测→优化→逐项消融→完整shape→复现”形式。

| 算子 | 实验入口 | 当前完整结果 | 最终版消融 | 契约 |
|---|---|---|---|---|
| INT4 反量化 GEMM | [README](int4_gemm/tmp/history/README.md) | [30点](int4_gemm/report.md) | [逐项加入/移除、2×2](int4_gemm/tmp/history/report_ablation.md) | [消融计划](int4_gemm/tmp/history/ablation_plan.md) |
| MoE routing | [README](moe_routing/tmp/history/README.md) | [30点](moe_routing/report.md) | [逐项加入/移除、阶段交叉](moe_routing/tmp/history/report_ablation.md) | [消融计划](moe_routing/tmp/history/ablation_plan.md) |
| Residual RMSNorm＋INT8 | [README](norm_quant/tmp/history/README.md) | [30点](norm_quant/report.md) | [逐项加入/移除、2×2](norm_quant/tmp/history/report_ablation.md) | [消融计划](norm_quant/tmp/history/ablation_plan.md) |
| Attention dK/dV | [README](attention_dkdv/tmp/history/README.md) | [32点](attention_dkdv/report.md) | [D64/D128和结构交互](attention_dkdv/tmp/history/report_ablation.md) | [消融计划](attention_dkdv/tmp/history/ablation_plan.md) |
| Partial Top-K | [README](partial_topk/tmp/history/README.md) | [30点](partial_topk/report.md) | [逐项链和两阶段2×2](partial_topk/tmp/history/report_ablation.md) | [消融计划](partial_topk/tmp/history/ablation_plan.md) |

每个目录都有独立运行与报告生成入口、冻结IR、原始样本、哈希和CSV；`complex_suite/`保留共用基础设施与跨算子历史。完整的第六轮 TTIR 在各目录的 `tmp/multiround/r6/ir/`，各报告标明顶层选用的配置和阶段。跨算子对照见[总览](all_report.md)，逐轮搜索、源码回写及负结果见[历史索引](complex_suite/README.md)。

[本次152点最终版消融结果](complex_suite/final_ablation_report.md) · [机器可读汇总](complex_suite/final_ablation_summary.json)。

[总报告](all_report.md)按13项实验分别展开，覆盖379个shape。每个shape统一只列基线时间、优化时间、加速比三项性能数据，并保留基线来源、优化方法增益和最终算术/几何平均。详细数据见[CSV](complex_suite/operator_details.csv)和[JSON](complex_suite/operator_details_summary.json)。

## 复现归档实验

报告生成器可以从当前布局直接读取证据。在仓库根目录运行：

```bash
python complex_suite/report_operator_details.py
```

归档的 Python 和 shell 脚本保留了实验时的路径和哈希。运行这些脚本时，在原命令前加 `./replay.sh`。它使用 Linux 的私有挂载命名空间，只为该命令还原旧目录；写入已有 `results/` 目录的结果会落在对应算子的 `tmp/results/` 中。需要系统允许 `unshare` 和 bind mount，普通用户还需要启用用户命名空间。示例中的设备号应替换为空闲 GPU，输出文件应使用新路径。

```bash
CUDA_VISIBLE_DEVICES=3 ./replay.sh /root/venvs/ir-ops-dev/bin/python \
  vector_add/verify_pipeline.py --names optimized --output /tmp/vector-add-pipeline-new.json
```
