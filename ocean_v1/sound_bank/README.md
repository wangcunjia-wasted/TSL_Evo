# 音乐海洋 · 开发声源库 01

[试听](SOUND_BANK.html) · [逐条清单](SOURCES.csv) · [机器索引](bank.json) · [测试记录](test_results.txt)

本目录用于工程开发，所有已展示素材排除出未来独立盲测。来源标签来自发布者元数据，未逐段人工听审。时长按实际解码后的采样点计，六路同时注入时不叠加为模拟时长。

| 分库 | 条数 | 约计时长 | 用法 |
|---|---:|---:|---|
| continuous | 11 | 2:37:32 | 水听器、鸟群、雷暴、雨林、水坝、脚步与虫声等连续录音。保留下载版本的时间轴 |
| structural | 2 | 0:18:08 | Jodi Rose 的金门大桥和布鲁克林大桥桥索声作品。不能假定为未经剪辑的物理测量 |
| event | 12 | 0:09:23 | 美国国家海洋和大气管理局太平洋海洋环境实验室（NOAA PMEL）的海洋声音，经 Internet Archive 镜像取得。部分已变速，仅供压力测试 |
| legacy | 10 | 0:50:00 | 引用原有 DEMAND 开发目录的单声道环境录音，无重复拷贝 |
| 合计 | 35 | 3:55:03 | 本轮新增 25 条，约 3:05:03 |

原 TSL 的 ESC-50、CC0 音乐和语音仅按清单记录汇总数，见 bank.json 的 reference_only。历史封存与退场音频未读取。核对了历史清单中的下载条目标识和可用的音频摘要，未做相似作品或指纹级鉴重。多个同地点、同作者或同档案的声音仍可能相关。三份非商业许可素材为 orca_lab、golden_gate、brooklyn，逐条作者、来源和许可链接见清单。Orcasound – bioacoustic data for marine conservation，访问日期 2026-12-16，https://registry.opendata.aws/orcasound/ 。同一站点的原始数据和镜像可能采用不同版本的元数据，保留来源标注。PDM 表示公共领域标记。请保留各条署名与使用条件。

## 试听与音质

原下载版本存放在 originals。pcm16 中的派生文件采用 16 kHz 单声道、16 位 PCM，算术平均混声、多相低通重采样，不做整段峰值归一化、增速或循环。高于 8 kHz 的信号无法保留在模型输入中，特别是挑战者深渊信号，320 kHz 原件仍在 originals。低采样率片段升采样不会恢复缺失频带。Orcasound 约 0.173% 的模型输入样点接近满幅，已标记，未自动修复。两条桥索录音选用 Ogg 版本。

SOUND_BANK.html 可从本机浏览器打开。试听为各录音最响的一秒附近截取的独立片段，最长 10 秒，单独调节电平并淡入淡出。试听选段和响度数据绝不送入模型。完整文件链接依赖原项目目录关系。metadata 还包含候选来源的检索记录，实际入库以 bank.json 为准。

## 六路输入

| 预设 | 内容 | 最长连续时长 |
|---|---|---:|
| wild | 水听器、少雨雷暴、两地晨鸣、雨林夜声、水下虫声 | 381 秒 |
| steel | 金门大桥、水坝、地铁、公交、车流、交通枢纽 | 300 秒 |
| contrast | 吼猴、雷暴、树根振动、布鲁克林大桥、水听器、河流 | 179.48 秒 |
| events | 冰川崩解、蓝鲸、震颤、冰震、座头鲸、雀鲷 | 10.32 秒 |

从 ocean_v1 目录调用。沿用 M0 的 640 点帧移与 1024 点尾窗。可传六个不同档案的编号代替预设名。读取从零开始，不足长度直接报错，事件必须显式启用。长运行按小块增加 start_frame。原 M0 的默认源和既有结果都没有改动。

```python
from sound_bank.library_ocean import envelopes
from ocean import make_drive, Ocean

drive = make_drive(10501, frames=700, forced=600, envelopes=envelopes('wild', 600))
world = Ocean(True)
for _ in range(700):
    field = world.advance(drive)
# 短事件需明确选择
events = envelopes('events', 150, allow_events=True)
```

## 复现

在 sound_bank 目录运行，现有文件均已就绪。fetch.py 仅在缺失时下载。build.py 会复核已有文件并重建索引。试听页面由 listen.py 生成。测试覆盖全部文件摘要、采样率、声道、试听解码、越界及事件隔离，以及四组各 6 秒的 M0 接入。没有训练模型。

```powershell
$py = 'D:\Anaconda\anaconda\envs\tsl\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B fetch.py
& $py -B build.py
& $py -B listen.py
& $py -B -m unittest -v test_bank
```
