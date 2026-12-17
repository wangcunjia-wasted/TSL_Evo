# Step 0 · 用 TSL 做第一代父代

[实验设计](PROTOCOL.md) · [实验报告](STEP0_REPORT.md) · [逐折明细](runs/step0a/TABLES.md) · [汇总数据](runs/step0a/results.json)

在此目录用 PowerShell 运行。沿用本机 tsl 环境和相邻 TSL 工程的 Stage 6 权重、标准化器、音频及评测实现。所有写入限在本项目。下方 replay1 是复现实验的新目录名，已有结果 step0a 无需重新评测。

```powershell
$py = 'D:\Anaconda\anaconda\envs\tsl\python.exe'
& $py -B -m unittest -v test_step0
& $py -B run.py --dev-only --run replay1
& $py -B run.py --reuse-dev --run replay1
& $py -B report.py replay1
```

- `evolution.py` 定义遗传、受限变异、共同随机输入、训练、候选选择和流式探针。
- `run.py` 区分开发与外部评测。开发阶段为九个父代保存独立轨迹、权重和锁定摘要。执行外部评测前复核协议、代码、父代、标准化器、数据清单及开发产物摘要。录音依赖清单与原路径，未单独计算所有波形的内容摘要。已有运行目录和外部目录均拒绝覆盖。
- `report.py step0a` 只核验并汇总已存结果，不会重开音频。每个父代的开发文件包含各候选损失、选择、基因、分支状态、诊断、代末状态摘要和预算。外部原始分数及录音编号位于 `runs/step0a/external/`。
- 权重文件保存各组末代模型，需同时读取对应开发文件的 `active` 与 `genes`。所有组都执行分支计算，开关是运行时掩码。模拟个体只能改变两个整数档位和一个布尔开关，不能执行指令或访问文件。
