<div align="center">

# 绝区零 · 拍卖大亨战术顾问 (`zzz-bidking-advisor`)

**100% 纯离线 · 零显存占用 · 只读屏幕的《绝区零》拍卖大亨实时决策辅助系统**

[![License](https://img.shields.io/badge/License-PolyForm_Noncommercial_1.0.0-orange)](LICENSE)
![Platform](https://img.shields.io/badge/Platform-Windows-blue)
![Offline](https://img.shields.io/badge/Network-100%25_Offline-green)
![Models](https://img.shields.io/badge/6_ONNX_Models-%3C13MB_%7C_0_VRAM-blueviolet)
[![GitHub Release](https://img.shields.io/github/v/release/EmersonCh1458/zzz-bidking-advisor?include_prereleases&style=flat-square&label=Release&color=blue)](https://github.com/EmersonCh1458/zzz-bidking-advisor/releases)

<br/>

[![下载最新绿色版 (GitHub Releases)](https://img.shields.io/badge/立即下载绿色便携版-GitHub_Releases-2ea44f?style=for-the-badge&logo=github&logoColor=white)](https://github.com/EmersonCh1458/zzz-bidking-advisor/releases/latest)
&nbsp;
[技术原理与边界](README/实现.md) · [反馈与脱敏包](README/反馈与遥测.md) · [实机测试指引](docs/测试教程.txt)

<br/>

<img src="docs/assets/demo_hud.gif" width="88%" alt="控制盒一键启动 → 实机置顶 HUD → 网页大屏 + 手机副屏三端协同演示"/>

<br/><sub>▲ 一点即启：桌面控制盒 → 实机 1:1 置顶 HUD → 网页大屏 / 手机副屏三端协同（<a href="docs/showcase.html">60fps HTML 版</a>）</sub>

</div>

---

> **打《绝区零》拍卖大亨还在凭感觉瞎喊价、来回点格子翻图鉴、算不清对面是不是在演、最后总在 +200 万上头接盘？**
>
> **ZZZ Bidking Advisor (`zzz-bidking-advisor`)** 提供一个置顶半透明、可鼠标穿透的战术悬浮窗与局域网副屏控制台：**100% 纯离线、只读屏幕、绝不注入任何键鼠操作**——扫一眼就知道这盒大概值多少、该买哪张线索、最后到底该按几次加价，还是果断收手让对手亏钱给你发 **25% 溢价分红**。

---

## 一、双端实战界面一览

<table>
  <tr>
    <td width="50%" align="center">
      <b>单屏推荐：原生 Win32 置顶悬浮窗</b><br/>
      <sub>鼠标穿透 · 对 OBS/截屏隐身 · 第 4 行直出 PPG v5.1 Shadow 建议</sub><br/><br/>
      <img src="docs/assets/hud_overlay_preview.png" width="100%" alt="Win32 置顶悬浮窗实机效果图"/>
    </td>
    <td width="50%" align="center">
      <b>双屏 / 手机副屏：网页战术控制台</b><br/>
      <sub>12×10 遮挡透视估价 · 概率密度直方图 · 态势主卡与手修线索</sub><br/><br/>
      <img src="docs/assets/web_console_preview.png" width="100%" alt="网页端战术控制台效果图"/>
    </td>
  </tr>
</table>

---

## 二、核心架构与决策管线

全栈自建视觉管线与双轨概率决策引擎压缩在 **6 个离线 ONNX 模型（合计约 12.1 MB，0 VRAM 推理）** 中，不抢游戏显卡显存、不锁死屏幕比例、零出站网络请求：

```mermaid
flowchart LR
    A["无边框屏幕只读采集<br/>(静止帧差分缓存)"] --> B["YOLO11n v2.1 动态定位<br/>(10.17 MB ONNX)"]
    B --> C["RapidOCR + 12×10 网格<br/>+ 25 变体头像识别"]
    C --> D["实时 MatchState<br/>(线索 / 角色 / 出价 / 倒计时)"]
    D --> E1["System 1: Jev INT8<br/>(118 KB · ~1ms 宏观估值)"]
    D --> E2["System 2: 约束蒙特卡洛<br/>(12×10 尺寸与经济规则推演)"]
    D --> E3["PPG v5.1 四头影子模型<br/>(Buy / Auc / Snipe / Final + S2纠偏)"]
    E1 & E2 & E3 --> F["桌面置顶 HUD + Web 副屏<br/>+ 赛后战报 settlements.jsonl"]
```

- **任意比例动态适配**：自训练 **YOLO11n v2.1** 动态定位棋盘、头像、线索卡与终局面板，协同 **RapidOCR** 与向量化 12×10 网格匹配，无边框桌面窗口、超宽屏或手机投屏都能稳定识别。
- **快慢双轨 + PPG v5.1 全流程影子策略**：
  - 主决策由 **Jev INT8（`jev_student_int8.onnx`）** + **System 2 约束蒙特卡洛** 协同给出期望总价、`P25~P75` 区间、建议上限与明确加价/弃权指令（严格计入 **25% 溢价分红** 与场馆步长）。
  - 并行运行 **PPG v5.1 四头影子模型**（`buy` / `auc` / `snipe` / `policy`），覆盖 R1~R4 线索购买、线索拍卖、抢拍决策与终局 S2 估值纠偏，在 HUD 第 4 行与网页端「态势」页同步对照。
- **25 变体角色全自动联动**：开局识别 `1P~4P` 阵容（支持同局重复角色），R1 结束前可在网页端头像旁从 Top-4 候选一键纠偏。

---

## 三、12 位竞拍角色全覆盖

<table>
  <tr>
    <td align="center" width="16%"><img src="data/characters/01_wanzhou.png" width="56" alt="挽昼"/><br/><b>挽昼</b><br/><sub>高阶线索 (4★+)</sub></td>
    <td align="center" width="16%"><img src="data/characters/02_lemier.png" width="56" alt="蕾米埃尔"/><br/><b>蕾米埃尔·丹</b><br/><sub>R4 品质全显</sub></td>
    <td align="center" width="16%"><img src="data/characters/03_miyabi.png" width="56" alt="星见雅"/><br/><b>星见 雅</b><br/><sub>R1~R3 排空 C/B/A</sub></td>
    <td align="center" width="16%"><img src="data/characters/04_vivian.png" width="56" alt="薇薇安"/><br/><b>薇薇安·班希</b><br/><sub>R2/R3 线索窃取</sub></td>
    <td align="center" width="16%"><img src="data/characters/05_kafka.png" width="56" alt="卡芙卡"/><br/><b>卡芙卡</b><br/><sub>R1 锁定 Z 级总数</sub></td>
    <td align="center" width="16%"><img src="data/characters/06_nangongyu.png" width="56" alt="南宫羽"/><br/><b>南宫羽</b><br/><sub>R1 灰框限 {3,5}</sub></td>
  </tr>
  <tr>
    <td align="center" width="16%"><img src="data/characters/07_pelios.png" width="56" alt="佩洛伊斯"/><br/><b>佩洛伊斯</b><br/><sub>累计 3 次免费线索</sub></td>
    <td align="center" width="16%"><img src="data/characters/08_ellen.png" width="56" alt="艾莲"/><br/><b>艾莲·乔</b><br/><sub>R2 排空收藏纪念</sub></td>
    <td align="center" width="16%"><img src="data/characters/09_severian.png" width="56" alt="赛维里安"/><br/><b>赛维里安</b><br/><sub>拍得线索 +2 完整</sub></td>
    <td align="center" width="16%"><img src="data/characters/10_yeshunguang.png" width="56" alt="叶瞬光"/><br/><b>叶瞬光</b><br/><sub>R1~R3 品类逐轮排空</sub></td>
    <td align="center" width="16%"><img src="data/characters/11_fioni.png" width="56" alt="菲欧妮"/><br/><b>菲欧妮</b><br/><sub>R2~R4 高抢拍威胁</sub></td>
    <td align="center" width="16%"><img src="data/characters/12_nicole.png" width="56" alt="妮可"/><br/><b>妮可·德马拉</b><br/><sub>R4 已知品质全轮廓</sub></td>
  </tr>
</table>

---

## 四、三步直接开用

### 方式一：绿色便携版（推荐，免装 Python / Git）

1. 前往 [**GitHub Releases 最新版本**](https://github.com/EmersonCh1458/zzz-bidking-advisor/releases/latest) 下载压缩包（已内置全套 6 个离线 ONNX 模型与 25 张角色变体图）；
2. 将《绝区零》显示模式设为 **「无边框窗口」**；
3. 解压后双击 **`ZZZ-Bidking-Advisor.exe`** 打开桌面控制盒：
   - 一键切换 **单屏模式（置顶 HUD） / 双屏模式（网页控制台）**；
   - 按需开启本地运行日志与赛后真值战报（`playtest/settlements.jsonl`）；
   - 遇到异常或误识别时，底部可直接按时间范围导出**本地脱敏诊断包**，通过 **GitHub Issues** 反馈。

### 方式二：源码运行（开发者）

```powershell
git clone https://github.com/EmersonCh1458/zzz-bidking-advisor.git
cd zzz-bidking-advisor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .

# 启动控制盒 / 原生悬浮窗模式
.\启动悬浮窗.bat

# 仅本机访问 + 终端日志
.\启动悬浮窗.bat --local-only --console

# 仅启动后端与网页控制台
.\启动.bat --local-only --open-browser
```

### 悬浮窗常用热键

| 默认热键 | 用途 |
| --- | --- |
| `Ctrl+Alt+P` | 切换 **鼠标穿透**（关闭穿透后可拖拽移动 HUD，松手自动记住坐标） |
| `Ctrl+Alt+H` | 一键 **显示 / 隐藏** HUD（穿透状态下同样生效） |
| `Ctrl+Alt+↑` / `↓` | 微调悬浮窗不透明度 |
| `Ctrl+Alt+X` | 切换「截图可见模式」（默认对录屏/截屏隐身） |

---

## 五、赛后真值盘点与复盘工具

每局结算界面（Debrief）会自动识别盲盒总价、获拍者成本/净利与全盒品质分布，原地补全写入 `playtest/settlements.jsonl`，并可运行 `python playtest/analyze_playtest.py` 一键统计 MC 误差与 PPG Shadow 反事实避坑/抓漏战绩。

<div align="center">
  <img src="docs/assets/debrief_preview.png" width="76%" alt="赛后结算真值盘点实机图"/>
</div>

- 深入阅读：
  - **[技术架构、学术边界与工程实现（README/实现.md）](README/实现.md)**
  - **[问题反馈与本地脱敏诊断说明（README/反馈与遥测.md）](README/反馈与遥测.md)**
  - **[1P 视觉信号审计记录（research/1P_VISION_SIGNAL_AUDIT.md）](research/1P_VISION_SIGNAL_AUDIT.md)**

---

## 六、三条实用边界

1. **只提供冷静期望，不承诺每把必赚**：估值基于实录样本统计与离线模拟，真随机发牌本身方差很大，加上真人对手最后 5 秒压秒或钓鱼抬价的心理博弈，建议把它当作“防上头算账参谋”。
2. **显示模式与清晰度底线**：Windows 独占全屏下所有外部置顶窗都会被遮挡，必须用「无边框窗口」；建议游戏或投屏垂直清晰度在 `720p` 及以上，画面糊化会直接拉低小字 OCR 准确度。
3. **转场闪烁有 1~2 帧稳态等待**：回合切换特效、抢拍横幅弹出时一致性闸门会主动拦截异常抖动，画面稳定 1~2 帧后即恢复刷新。

---

## 七、合规边界与协议说明

- **离线只读声明**：严格限定为本地纯离线只读屏幕分析与概率参考工具，**绝不读取游戏内存、不注入进程、不模拟键鼠操作，亦不发起任何出站网络请求**。
- **协议与素材归属**：
  - 本项目全部原创代码、训练脚本与文档采用 **`PolyForm Noncommercial License 1.0.0`**（详见 [LICENSE](LICENSE)），**严禁任何商业售卖、付费分发或盈利性二次利用**。
  - `data/` 目录下的游戏图标、角色立绘与藏品基础元数据版权归 **HoYoverse / miHoYo** 所有，仅限本地个人非商业技术研究与界面兼容用途。
