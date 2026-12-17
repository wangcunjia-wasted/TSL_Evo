# TSL Evo · Step 1A 收集器沙盒

[验收报告](STEP1A_REPORT.md) · [可试听的同轮三考卷](LISTEN.html) · [运行前协议](PROTOCOL.md) · [开发锁](runs/v2/lock.json) · [正式统计](runs/v2/sealed/results.json) · [完成清单](runs/v2/complete.json)

**v2 正式验收已通过。** 已核对 32 份断点与[正式归档](runs/v2/sealed/data.npz)逐生一致。26 项验收条件和 28 项单测全部通过。原先的 19 生进度属于中断时的历史记录，无需续跑或覆盖原结果。

本目录只做环境验收。父工程只读复用 balanced_frontend.py。Gemini 的收益审计文件保持原样。开发用 4 生，正式验收用 32 生。原始声音由种子按需合成，不需要下载数据。音频页面内嵌三段开发集波形，可直接用浏览器打开，适合先听提示音再看时序。

## 代码入口

| 文件 | 作用 |
|---|---|
| [world.py](world.py) | 按语义分离随机数、渲染波形、因果特征、整数采样点计时、实时账户和反事实账户 |
| [policies.py](policies.py) | 12 个固定规则的逐帧参照策略与一次性读出器 |
| [audit.py](audit.py) | 重放符号基准、构造三卷、前端消融、探针、汇总和判定 |
| [test_world.py](test_world.py) | 音频、执行器、边界、反事实、死亡停表和注入泄漏测试 |
| [offline.py](offline.py) | 已锁定 v2 的离线断点续算与完整性复核 |
| [listen.py](listen.py) | 用第一个开发声景和实测事件生成本地试听页 |

## 本机命令

在此目录用 PowerShell 执行。现有 v2 结果只需阅读。以下命令核验锁定文件、重跑单测和再生成试听页面。

```powershell
$py = 'D:\Anaconda\anaconda\envs\tsl\python.exe'
& $py -B -I -S offline.py check
& $py -B -m unittest -v test_world
& $py -B -I -S offline.py listen
```

正式 v2 是从开发锁定点按生断点运行的。命令 `python -B -I -S offline.py sealed` 仅适用于验收目录已经创建且为空的中断状态，已有结果会拒绝覆盖。该入口禁用站点启动脚本和 Python 套接字、子进程等操作。它不是系统级的进程隔离机制。

整套独立复现可用下列命令，换一个未使用的英文数字目录名。两阶段使用相同的种子、逐生函数、探针和验收条件，普通入口不带断点保存。不要把复现当成新增独立样本。

```powershell
& $py -B audit.py dev --name replay1
if ($LASTEXITCODE -eq 0) { & $py -B audit.py sealed --name replay1 }
```

## 数据字典

- [开发数据](runs/v2/dev/data.npz) 可用 numpy.load 读取，正式归档沿用此结构。考卷顺序为原有线索、只打乱早晚、完全独立。策略顺序见 policies.NAMES。
- net 轴为生、轮、卷、策略，记录反事实净收益。ledger 轴为生、卷、策略、字段。字段依次为真实终值、存活标志、死亡采样点（存活为 −1）、固定长度回放开启数、被拒数、命中数。
- labels 末轴为真实释放类别及三卷的提示身份。samples 末三轴为强制渲染的提示身份、帧位（提示中、延迟选择前）、34 维特征。decisions 末三轴为提示身份、消融组、三分类和真提示二选一读出。
- counters 末两轴为真实释放类别和计数（轮数、命中数、存在接受开阀的轮数）。[开发抽样轨迹](runs/v2/dev/traces.json) 的时刻单位为相对本轮起点的采样点。所有评测标签仅供宿主使用。
- v1 是发现前端残留的开发记录。v2 是带双重消融的正式协议。offline_parts 保存 v2 按生计算的恢复记录。
