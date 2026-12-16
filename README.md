# 绝区零 · 拍卖大亨战术顾问 (`zzz-bidking-advisor`)

![License](https://img.shields.io/badge/License-PolyForm_Noncommercial_1.0.0-orange)
![Platform](https://img.shields.io/badge/Platform-Windows-blue)
![Offline](https://img.shields.io/badge/Network-100%25_Offline-green)
![Models](https://img.shields.io/badge/ONNX_Models-%3C19MB_%7C_0_VRAM-blueviolet)
[![GitHub Release](https://img.shields.io/github/v/release/EmersonCh1458/zzz-bidking-advisor?include_prereleases&style=flat-square&label=Release&color=blue)](https://github.com/EmersonCh1458/zzz-bidking-advisor/releases)

> **打《绝区零》拍卖大亨还在凭感觉瞎喊价、来回点格子翻图鉴、算不清对面是不是在演、最后总在 +200 万上头接盘？**
>
> **ZZZ Bidking Advisor (`zzz-bidking-advisor`)** 给你一个置顶半透明、可鼠标穿透的战术悬浮窗：**100% 纯离线、只读屏幕、绝不注入任何键鼠操作**——扫一眼就知道这盒大概值多少、该买哪张线索、最后到底该按几次加价，还是果断收手让对手亏钱给你发 **25% 溢价分红**！

---

## 一、它靠什么比手算更稳、比传统脚本更轻？

我们将**全栈自建视觉管线**与**双轨概率决策引擎**塞进了不到 **19 MB** 的离线模型包里，做到**不抢游戏显卡显存（0 VRAM 决策推理）、不锁死屏幕比例、不联网零隐私顾虑**：

- **任意比例自动识别，PC 宽屏与手机投屏都能认**：告别早年死锁 `16:9` 的固定截图区——自训练 **YOLO11n v2.1（10.17 MB ONNX）** 先在画面中动态定位棋盘、头像、线索卡与终局面板，协同 **RapidOCR** 与向量化 12×10 网格/特征匹配，无论无边框桌面窗口、超宽屏还是 `20:9` 手机投屏都能稳定识别；配合静止帧差分缓存（未变帧仅约 `2.6 ms`），日常挂机极低 CPU 占用。
- **快慢双轨协同，算账比人冷静**：算法层基于开发者实录的 **30+ 场完整对局录像**与公开社区机制独立推导建模。常规局面由 **Jev 轻量网络（`dual_cnn_cross_v6_2`，约 118 KB CPU INT8 ONNX，0 VRAM）** 约 `1 ms` 给出宏观估值与前瞻参考；遇到胶着残局或低置信画面自动切换 **System 2 约束蒙特卡洛** 精细推演——严格结合官方「溢价 25% 分红」与场馆 `+50万 / +200万` 按钮步长，告诉你什么时候该加价压过领先者，什么时候躺拿分红反而赚更多。终拍阶段另并行运行 **PPG v4（`zzz_ppg_policy_v4_best.onnx`，约 583 KB）Shadow 只读观测模式**，仅作旁路参考、不覆盖主决策链路。
- **12 位竞拍角色全自动联动**：开局自动识别 `1P~4P` 阵容（支持同局多人选同一角色），把挽昼高星线索、卡芙卡 Z 级总数锁定、菲欧妮 R2~R4 抢拍高威胁等机制算进模型；若开局动画晃动导致犹豫，R1 结束前在网页控制台点一下头像即可从 Top-4 候选中手动修正。
- **桌面原生悬浮窗 + 手机局域网副屏**：单屏玩家用超轻量原生 Win32 置顶 HUD（默认对 OBS/截屏隐身，鼠标全穿透不误触）；双屏或习惯用手机看 12×10 透视盘面的玩家，同 Wi-Fi 下浏览器直连控制台即可看到每块遮挡的期望均价。
- **零门槛控制盒 + 赛后自动盘点**：告别黑框终端，双击单个 `.exe` 即可切换单/双屏与本地日志开关；每局结算 HUD 自动切出真实总价、获拍者盈亏与 C/B/A/S/Z 件数盘点，复盘一目了然。

---

## 二、12 位竞拍角色全覆盖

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

## 三、三步直接开用

[![Get it from GitHub Releases](https://img.shields.io/badge/Get_it_from-GitHub_Releases-2ea44f?style=for-the-badge&logo=github&logoColor=white)](https://github.com/EmersonCh1458/zzz-bidking-advisor/releases)

### 方式一：绿色便携版（推荐，免装 Python / Git）

1. 前往 [**GitHub Releases（点此直达最新版本下载）**](https://github.com/EmersonCh1458/zzz-bidking-advisor/releases/latest) 下载最新压缩包（已内置离线三 ONNX 模型，后续模型更新亦通过 Releases 分发）；
2. 将《绝区零》显示模式设为 **「无边框窗口」**；
3. 解压后双击 **`ZZZ-Bidking-Advisor.exe`** 打开桌面控制盒：
   - 一键切换 **单屏模式（置顶 HUD） / 双屏模式（网页控制台）**；
   - 按需开关本地运行日志与战报保存（`playtest/runs/settlements.jsonl`）；
   - 遇到异常或误识别时，底部可直接按时间范围导出**本地脱敏诊断包**，通过 **GitHub Issues** 反馈。

### 方式二：源码运行（开发者）

1. 克隆仓库并进入项目目录：

   ```powershell
   git clone https://github.com/EmersonCh1458/zzz-bidking-advisor.git
   cd zzz-bidking-advisor
   ```

2. 创建并激活虚拟环境，安装项目依赖：

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e .
   ```

3. 启动程序（将《绝区零》设为「无边框窗口」）：

   ```powershell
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

## 四、深入原理与问题反馈

- **[技术架构、学术边界与工程实现（README/实现.md）](README/实现.md)**：双轨决策路由、自建视觉管线、模型量化、以及算法层与视觉层的完整学术级局限性剖析。
- **问题反馈**：本工具运行期**100% 离线、零出站网络请求**。如遇误识别或建议 Bug，欢迎用控制盒导出脱敏诊断包后在 **GitHub Issues** 提交。

---

## 五、三条实用边界（先说在前面）

1. **只提供冷静期望，不承诺每把必赚**：估值基于实录样本统计与离线模拟，真随机发牌本身方差很大，加上真人对手最后 5 秒压秒或钓鱼抬价的心理博弈，建议把它当作“防上头算账参谋”。
2. **显示模式与清晰度底线**：Windows 独占全屏下所有外部置顶窗都会被遮挡，必须用「无边框窗口」；软件已摆脱 `16:9` 固定比例限制，但建议游戏或投屏垂直清晰度在 `720p` 及以上，画面糊化会直接拉低小字 OCR 准确度。
3. **转场闪烁有 1~2 帧稳态等待**：回合切换特效、抢拍横幅弹出时一致性闸门会主动拦截异常抖动，画面稳定 1~2 帧后即恢复刷新。

---

## 六、合规边界与协议说明

- **离线只读声明**：严格限定为本地纯离线只读屏幕分析与概率参考工具，**绝不读取游戏内存、不注入进程、不模拟键鼠操作，亦不发起任何出站网络请求**。
- **协议与素材归属**：
  - 本项目全部原创代码、训练脚本与文档采用 **`PolyForm Noncommercial License 1.0.0`**（详见 [LICENSE](LICENSE)），**严禁任何商业售卖、付费分发或盈利性二次利用**。
  - `data/` 目录下的游戏图标、角色立绘与藏品基础元数据版权归 **HoYoverse / miHoYo** 所有，仅限本地个人非商业技术研究与界面兼容用途。
