# TSL_Evo

研究声音模型如何在变化的环境中利用经验，以及这些能力能否改善预测和生存表现。

## 从哪里开始

- [实验讨论与决策记录](EVO_DISCUSSION_DRAFT.md)　§110 记录标准世界、定点投放和迁徙可行性方案。
- [M0 声场与地图](ocean_v1/M0_REPORT.md)　下载 [M0_OCEAN.html](ocean_v1/M0_OCEAN.html) 后用浏览器离线打开。
- [M1 单体实验](ocean_v1/M1_REPORT.md) 与 [五分钟连续复核](ocean_v1/M1_300_REPORT.md)　区分预测精度、闭环能量收益与动作回放。开发结果见 [M1_300_RESULTS.json](ocean_v1/M1_300_RESULTS.json)。
- 早期实验见 [step0](step0/README.md)、[step1a](step1a/README.md)、[step1b](step1b/README.md) 及 [real_tsl](real_tsl/)。

## 运行与数据边界

使用 Python。主要依赖包括 NumPy、SciPy、PyTorch 和 SoundFile。不同阶段的入口与复核要求见对应报告。先在项目根目录运行纯声场测试。

```shell
cd ocean_v1
python -B -m unittest -v test_ocean
```

部分脚本按相邻目录查找 TSL 项目的音频前端、模型和历史实验资产。完整复跑前需恢复对应版本的依赖、权重和录音。参阅[声源库说明](ocean_v1/sound_bank/README.md)和[来源清单](ocean_v1/sound_bank/SOURCES.csv)，使用素材时遵守各自的许可。

仓库保留源码、测试、方案、报告、来源清单、可视化及结构化实验记录。原始音频、内嵌录音的试听页、模型权重、缓存和逐帧二进制轨迹保留在本地。部分报告中的本地链接和复核脚本依赖这些文件，仅克隆仓库无法完成全部复算。
