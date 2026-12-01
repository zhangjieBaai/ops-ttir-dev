# 昇腾 TTIR 实验的复现

[实验报告](report.md)给出 13 个算子的主测、复测及未通过的检查。[逐点索引](shape_results.json)按 H100 顺序列出 379 个 shape、实际执行的各阶段 TTIR 和原始记录。候选和失败记录保存在各自的版本目录。适用范围见[契约](contract.md)。

从仓库根目录进入 ascend_ttir，并通过 npu-smi 选择空闲物理芯片。下例使用设备 0。新运行写入独立目录。

~~~bash
cd /root/ops-ttir-dev/ascend_ttir
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
python freeze.py
python summarize.py
python replay_case.py mm 0 mm_even_k_single
python replay_matrix.py main /tmp/ascend-mean-main --op mean
python replay_matrix.py repeat /tmp/ascend-mean-repeat --op mean
python replay_matrix.py main /tmp/ascend-dx-wide --op layer_norm_backward_dx --index 15
~~~

replay_matrix.py 省略算子时重跑全矩阵。349 个点分别从配对的文件编译同一后端并测量。其余 30 点重编译分块候选并对照 CPU 参考值。main 和 repeat 使用独立进程和不同种子。MM 读取每个 shape 的原教程配置搜索结果。NPU graph 计时覆盖全部阶段，不含分配、编译或参考值计算。大核 MM 和 INT4 的每个 graph 含 1 次算子调用，其余为 16 次。各版本使用相同 graph 大小，按预估耗时确定 replay 次数。LayerNorm 反向的最终计时采用归档 JSON 的 3 轮 × 10ms。

源路径、TTIR 文件路径的解码 IR 和 npubin 哈希在 baseline 记录中。文件前端注册 Ascend 目标属性，并在核对 IR 的参数类型后使用源码 launcher 的 ABI 拼写。H100 的 CUDA 工具链和设备指标在本机对应为 FlagTree、毕昇编译器、NPU graph 和 MindStudio。[实际环境](environment.json)记录编译器与运行库各自的路径。设备频率未锁定或逐点核验，历史记录只包含运行时可见的物理设备号，后置设备快照不能充当逐点遥测。

参考的 FlagGems 版本为 d8dd76860470685354a13bef3b01695cb1e27883。大行归约参考[昇腾 RMSNorm INT8 的按列分块](https://github.com/flagos-ai/FlagGems/blob/d8dd76860470685354a13bef3b01695cb1e27883/src/flag_gems/runtime/backend/_ascend/ops/rms_norm_w8a16_int8.py)，MM 参考[昇腾 MM 的 EVEN_K 路径](https://github.com/flagos-ai/FlagGems/blob/d8dd76860470685354a13bef3b01695cb1e27883/src/flag_gems/runtime/backend/_ascend/ops/mm.py)。源级适配只有 MoE 的 CANN tanh 和 NormQuant 的 CANN rint。INT4 的昇腾分块及缓冲选项、attention 的 key 分块及部分归约配置属于基线配置，配对候选使用相同选项。稀疏尾部和缓冲区容量失败保留在原 shape 上。

stress.py 对 Mean 读取归档全部 42 个 shape 和 8 种分布，对 LayerNorm 使用 H100 原 full 与 round2-boundaries 用例生成器，对 INT4 使用 5 种分布和 30 个性能 shape。sanitizer.py 在单独进程检查代表用例，LayerNorm 前向和反向缩小行数以限制插桩开销。结果逐阶段记录工具是否实际运行、报告是否无告警以及插桩后的数值检查。报告中的研究候选均需结合这些限制解读。
