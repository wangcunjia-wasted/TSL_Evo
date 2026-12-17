# Step 1B-0 · 冻结 M2 的双臂演化探针

[实验报告](STEP1B0_REPORT.md) · [运行前约定](PROTOCOL.md) · [汇总数据](pilot1_results.json) · [事后复核](pilot1_diagnostic.json)

在本目录用 PowerShell 执行。只读依赖同级 step1a 的物理世界、相邻 TSL 工程的 Stage 6 权重及标准化器，沿用本机 tsl 环境。输出全部在本目录。现有 pilot1 已完成，未推进五臂实验。

```powershell
$py = 'D:\Anaconda\anaconda\envs\tsl\python.exe'
& $py -B -m unittest -v test_probe test_integration
& $py -B analyze.py pilot1
& $py -B diagnose.py
```

前两条分别执行测试和复核现有账本。第三条在原独立诊断流复现固定个体，另外记录开阀分布与关闭慢分支的影响。只重新生成目录下的派生汇总，不覆盖原始档案。

单独复现请使用未占用的字母数字名称。重复同一种子不计为独立样本。

```powershell
& $py -B run.py --name replay1
if ($LASTEXITCODE -eq 0) { & $py -B analyze.py replay1 }
```

- [probe.py](probe.py) 实现冻结听觉表征、分块因果漏泄积分、动作头、出生校准、变异、配对状态测量和未来惊奇度的队列测试接口。用不含未来帧的下三角权重一次批量计算多个时刻。每生独立，轮间状态连续。
- [selection.py](selection.py) 将阈值后的非空闲事件交给原版 Collector，分别核算固定长度收益与中途破产。个体没有能量、冷却或环境反馈输入。省略空闲事件与原版逐帧回放的一致性由测试验证。
- [run.py](run.py) 固定运行、保存每代亲子及分差、评估分箱触发和推进条件。[测试](test_probe.py)与[集成测试](test_integration.py)分别覆盖数学、状态边界、结算及真实 M2 接线。
- [运行锁](runs/pilot1/lock.json) 固定依赖摘要与五臂主考卷生成清单。实际主考卷尚未生成。[纯择优](runs/pilot1/pure/curve.json)和[分箱对照](runs/pilot1/reserve/curve.json)记录每代冠军、动作摘要、预算与分差分布。[总判定](runs/pilot1/summary.json)和[归档摘要](runs/pilot1/complete.json)可独立核查。
- 每代同名的 .npy 为全部候选的基因行，.json 中 chosen 为留种行号，train 是对应候选的成绩，diagnostic 按留种顺序记录。0 代为 8 名初代，其余各代前 8 行为亲代，之后按每亲代两对正负扰动排列。
