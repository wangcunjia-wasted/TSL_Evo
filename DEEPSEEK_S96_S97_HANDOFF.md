# TSL_Evo §96 → §97 交接执行细则（给 DeepSeek 的完整自包含 Runbook）

> **目的**：无缝接力执行 GPT 在 `D:\Python_Project\TSL_Evo\EVO_DISCUSSION_DRAFT.md` **第九十六节（真实连续无拼接长录音零重训迁移验证）** 与 **第九十七节（按结果自动分流到唯一一条旧开发集诊断分支）** 的全部指令。所有核心代码已写好并通过语法检查与前置单测，请严格按本细则执行。

---

## 0. 红线与铁律（绝对不可违反）

1. **只读 / 封存 / 已退场目录与数据（严禁改动、严禁重新评分、严禁打开重算哈希）**：
   - `D:\Python_Project\TSL`（原仓只读）
   - `D:\Python_Project\TSL_Evo\step1b`、`real_tsl\runs\phase0_audit`
   - `cc0_music_16k` 的 **8 首封存 `test` 曲目**、`B1` 进化分支
   - 全部历史退场集：`replication_source_manifest.json`（§72）、`s75_blind_source_manifest.json`（§76）、`s79_blind_source_manifest.json`（§80）、`s84_formal_source_manifest.json`（§85，104 源）、`s92_stepB_source_manifest.json`（§92–§93，104 源）
   - `s88_longlife_core.py`、`s90_forgetting_core.py` 保持原封不动（仅只读调用）
2. **科学纪律**：
   - **零重新演训、零新增基因、零看结果换样本/换种子/换 `γ`/改窗口**。
   - 严禁手抄数字：所有写入 `EVO_DISCUSSION_DRAFT.md` 的 Markdown 表格必须由脚本从全精度 JSON 账本自动生成并通过 `< 1e-11`（原始）/ `< 2e-5`（格式化）互检。
   - **不可虚报人工复核**（§96.1 #2）：只有亲自逐条检查完 24 条候选的元数据 JSON（确认真实连续实录依据、无厂牌合成/氛围音乐混入、无历史创作者/别名交叉）后，才能将 `"manual_audit_completed"` 设为 `true`。
   - **PowerShell 5.1 注意**：本项目环境为 Windows PowerShell 5.1，Python 解释器固定为 `D:\Anaconda\anaconda\envs\tsl\python.exe`。

---

## 1. 当前已完成进度（无需重复做）

所有新脚本均在 `D:\Python_Project\TSL_Evo\real_tsl\` 下且已通过 `py_compile`：

| 文件 | 状态 | 作用 |
|---|---|---|
| `s96_continuous_core.py` | **完成** | 无人工拼接连续流引擎（零 97s/193s 标签、零重置）、§96.1 #3 机械质检、主窗 `[30, 271)s` 独立出生切片、§96.3 机会/`U`/`G`/互斥非负遗憾拆分（漏用/错用/次优）、精确四分位（`1486/1500/1500/1520 = 6006` 帧） |
| `verify_s96_continuous_units.py` | **已通过** | 全部 5 项 §96.1 #5 前置单测（机械质检边界、零候选纯正弦流、主窗前 30s 噪声扰动 `0.00e+00` 独立出生 + 四分位、`600s + 317` 非整帧尾部 `0.00e+00` 差异），产物已落盘至 `real_tsl\runs\phase0_v1_audit\s96_continuous_unit_acceptance.json` |
| `fetch_s96_real_continuous.py` | **后台运行中** | 已锁定 `s96_acquisition_rules_lock.json`；**12/12 现场音乐已全部下载完成并保存**，正在下载 12 条真实田野环境录音（目标自然 6 + 人居 6），断点续传保存在 `data\s96_real_continuous_progress.json` |
| `audit_s96_real_continuous_transfer.py` | **完成待跑** | 加载人工复核后的 `s96_real_continuous_manifest.json` → 写协议锁 → 逐条串行流式评估主窗 `[30, 271)s` 与全长 `[0, full_len)`（分别独立出生、分别释放缓存）→ 计算 §96.2 全套 5 条件判定 + 双重 LMO + 10,000 次配对自助法 95% CI（种子 `9501`）→ 自动触发独立进程 WAV 复核 → 输出 `s97_auto_route` 分流结果 |
| `verify_s96_clean_e2e.py` | **完成待跑** | 独立干净进程从原始 24 条 WAV 直接重跑两份 Step B 部署文件主窗口（`24 × 6,006 × 2 = 288,288` 帧），断言 `0` 决策哈希差异与 `< 1e-10` 未舍入 MSE 差 |
| `render_s98_tables.py` | **完成待跑** | 从 `s96_real_continuous_full_precision_ledger.json` 独立重算并 `<1e-11` / `<2e-5` 互检后，直接打印 §98 全部 5 张 Markdown 表格与 §97.1 自动分流结论 |

---

## 2. 接下来严格按顺序执行的 5 个步骤

### 步骤 A：确认 24 条真实连续录音采集完成（`12 音乐 + 12 环境`）
1. 先检查 `D:\Python_Project\TSL_Evo\real_tsl\data\s96_real_continuous_candidates.json` 与 `s96_real_continuous_progress.json` 是否已经凑齐 `music=12` 且 `env_total=12`（自然尽量 6、人居尽量 6）。
2. 若尚未凑齐（例如某类真实田野录音候选池在 4 页内不足 6 条而报 `Shortfall`）：
   - 保留已下载的进度文件 `s96_real_continuous_progress.json`；
   - 仅扩展 `fetch_s96_real_continuous.py` 中对应环境桶的 `pages=(1..8)` 或补充同等严格排音乐/排 `netlabels`/要求 CC/PD 授权与真实录制依据的 IA 田野录音查询，**同步说明规则补充记录**，重新运行：
   ```powershell
   D:\Anaconda\anaconda\envs\tsl\python.exe D:\Python_Project\TSL_Evo\real_tsl\fetch_s96_real_continuous.py
   ```
   - 严禁降低 `>= 16 kHz`、`[300s, 600s]`、机械质检或去 `netlabels`/合成音乐的门槛，也不得以残缺样本（不足 12+12）开跑。

### 步骤 B：人工逐条核查 24 条候选元数据，生成锁定清单 `s96_real_continuous_manifest.json`（§96.1 #1 & #2）
> **核心要求**：在模型接触任何音频前完成！
1. 用 Python 打印 `s96_real_continuous_candidates.json` 中全部 24 条的：`session_id`、`sub_category`、`archive_id`、`creator`、`item_title`、`track_title`、`orig_filename`、`orig_sample_rate`、`duration_sec`、`continuous_evidence`、`mechanical_qc`、`auto_review_flags`。
2. 人工逐条核查以下 4 点：
   - 音乐 12 条：确实为独立表演者/场次的连续现场单曲（无串烧/合集/纯访谈/调音段），具备日期/场地/录源依据；
   - 环境 12 条：确实为真实连续自然或人居环境实录（**无任何氛围音乐/合成器/电子音乐/白噪循环生成器混入**），具备真实录音者与地点/场景/录制说明；
   - 24 条之间无同人/同场演出/同地点重复录次，所有 `auto_review_flags` 均逐条查明并写清判定依据；
   - 与历史上所有清单（§72/§76/§80/§85/§92/`cc0_music`/`DEMAND`）无真实同人/别名交叉。
3. 若发现不合格条次，将其记入 `s96_real_continuous_exclusion_log.json`，从进度中剔除后按原序补采替换，再重新核查。
4. 全部 24 条核查无误后，写入最终锁定清单 `D:\Python_Project\TSL_Evo\real_tsl\data\s96_real_continuous_manifest.json`：
   - 将顶层 `"manual_audit_completed"` 置为 `true`；
   - 为每条录次写入 `"manual_review_status": "verified_clean"` 及具体 `"manual_review_note"`（简明写明连续实录依据与复核结论）。

### 步骤 C：执行一次性零重训迁移验证 + 独立干净进程 WAV 复核（§96.1–§96.3）
```powershell
D:\Anaconda\anaconda\envs\tsl\python.exe D:\Python_Project\TSL_Evo\real_tsl\audit_s96_real_continuous_transfer.py
```
- 预计耗时约 15–25 分钟，峰值内存约 `1.2–1.5 GB`。
- 内部会自动完成：
  1. 加载音频前先锁定 `s96_real_continuous_protocol_lock.json`；
  2. 逐条串行独立跑主窗 `[30, 271)s`（样本 `480,000` 起独立出生）和全长 `[0, full_len)`（样本 `0` 起独立出生）；
  3. 自动调用 `verify_s96_clean_e2e.py` 验证 24 条原始 WAV × 2 部署文件 = **`288,288` 帧 `0` 差异、`< 1e-10` 误差差**；
  4. 落盘 `s96_real_continuous_transfer_audit.json` 与 `s96_real_continuous_full_precision_ledger.json`。

### 步骤 D：运行表格自动互检，撰写 **第九十八节（§98）** 写入 `EVO_DISCUSSION_DRAFT.md`
```powershell
D:\Anaconda\anaconda\envs\tsl\python.exe D:\Python_Project\TSL_Evo\real_tsl\render_s98_tables.py
```
- 确认输出首行 `[CHECK PASSED]` 后，将全部 5 张表格原样写入 `D:\Python_Project\TSL_Evo\EVO_DISCUSSION_DRAFT.md` 文末作为 **第九十八节（§98）**，内容须包含：
  1. 样本来源构成（自然/人居实际条数、授权与连续依据汇总、排除日志条数与人工复核结论）、前置单测与 E2E 复核（`288,288` 帧 `0` 差异）、协议锁与代码 SHA256、耗时与峰值内存；
  2. 逐项如实填写 **Q1–Q4** 的两域均值差、相对差、95% 配对自助法区间（种子 `9501`）、胜/平/负、双重 LMO、分域表现、单文件结论，以及全长表、主窗四分位表、§96.3 机会/`U`/`G`/遗憾三项（漏用/错用/次优）分解表；
  3. 严格遵守 §96.2 诚实措辞：未过判据绝不称等效或反向胜出（相对 95% CI 落在 `±0.25%` 内记“工程上接近”，否则记“证据不足”；若 `Base − C` 未达 `+0.25%` 则只报绝对差、不解释收益占比）；
  4. 明确声明：**本轮 24 条真实连续录音至此整体永久退场，后续只读账本，严禁用于训练或反复调参！**

### 步骤 E：严格按 §97.1 的 `s97_auto_route` 唯一分流，在旧开发集上执行对应诊断分支并写入 **第九十九节（§99）**
> 仅使用允许复用的 **5 条旧开发音乐（`music_dev` ≥60s）+ 10 条旧开发环境（`DEMAND`）**，按每条从 0 秒起、最长 `241.0s` 的原生连续流检查（另用 §88 旧工程配对流作对照并分表，严禁重复计为独立样本）。只走 `render_s98_tables.py` 打印的 `s97_auto_route` 对应的**唯一一条分支**：

- **若分流到 Branch 1（§97.2 候选供给或选择诊断）**：
  - *供给不足分支*（`Base − A/B/C` 均未过且 `U/Base < 0.25%`）：统计快照产生、有效版本存活、重复候选过滤、最少 5 帧证据各自挡掉的机会，并用只读旁路比较“全候选 / 只用当前 saved / 只用历史 snapshots”三组的覆盖与 `U`，给出唯一可证伪改动建议。
  - *选择损失分支*（`B − C` 或 `Base − C` 未过，但 `U/Base ≥ 0.25%`）：以 §96.3 三项遗憾（漏用 / 错用 / 选次优）中最大项为主（分域相反分别报告），按决策时已知的最高分、最近 10 帧相对收益、候选证据数、预测分歧分箱，并报结算后 5 帧收益均值、正收益率与覆盖；若 `B − A` 过关但 `B − C` 不过，同步核查出生向量是否抵消在线收益；交付逐录次诊断账本、损失分解表、最主要失败类型与**一个**可证伪的单一改动建议（在旧开发集做一次固定对照，严禁同时改多个机制）。
- **若分流到 Branch 2（§97.3 首次检验贯穿一生的标量参数 `γ`）**：
  - 复用 5 条旧开发音乐 + 10 条 `DEMAND` 原生连续流（`0s` 起最长 `241s`，独立出生无重置）；
  - 固定两份出生向量（全零 `θ₀ = 0` 与 `s92_stepB_deploy_C0999.json` 的 `θ₀`），穷举 `γ ∈ {1.0, 0.9997, 0.999, 0.998, 0.995, 0.99}`；
  - 严格按 §97.3 #2 的 5 折留出（第 `i` 折留出第 `i` 条音乐与第 `2i-1, 2i` 条环境，其余 4 音 + 8 环选全局最低两域等权误差 `γ`，同分优先 `0.999` 再取较大 `γ`）；
  - 主看部署 `C` 向量下固定 `0.999` 相对折内选档的留出差值（零先验平行报告），按 §97.3 #3–#4 判定（相对改善 `≥ 0.25%`、至少 `3/5` 音与 `6/10` 环改善、去最大正贡献录次仍正），汇总写入 §99。
- **若分流到 Branch 3（§97.4 冻结复验与后续边界）**：
  - 直接基于 §98 已生成的全长表与主窗四分位表核查后半程与全长是否继续有益（禁止重切同批样本），写出下一阶段 15–30 分钟单录次中间台阶方案写入 §99。

**交接底线**：完成 §98 与 §99（含命令、代码摘要、耗时、峰值内存、未解决项）后即收口，新的正式盲测、改变写入路径或联合扩基因均需另立方案待评审后再动。
