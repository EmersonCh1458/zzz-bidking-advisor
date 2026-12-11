# 实机测试数据收集

这个目录只服务于本机实机测试，和生产 `data/` 资产隔离。所有脚本仍然只做屏幕识别、推理和 HUD 展示：不点击游戏、不读内存、不注入进程。

## 快速开始

1. 先正常跑一次根目录的 `启动悬浮窗.bat`，确认 `.venv` 和依赖已经可用。
2. 双击 `playtest/启动测试收集.bat`。
3. 录屏时如果希望 HUD 出现在画面里，双击 `playtest/启动测试收集_录屏可见.bat`。

测试脚本不会执行 `uv sync`，也不会修改 `uv.lock`；缺少 `.venv\Scripts\python.exe` 时会直接提示。

## HUD 摆放（录屏可见模式）

默认 `ZZZ_HUD_CAPTURE_VISIBLE=0`，HUD 对截图/录屏不可见，避免遮挡盘面识别。

开启录屏可见后，终端会醒目提示摆放位置。原则是**不要盖住 12×10 盘面识别区**：

- 优先把 HUD 拖到游戏窗口外，或放到第二块屏幕。
- 全屏游戏时，放在盘面外侧的非识别区域；1080p 下可从左侧空白约 `x=250, y=250` 附近开始尝试。
- HUD 可以拖动和缩放。若左侧空间不够，先缩小 HUD 宽度，或降低不透明度。
- 避免盖住：左侧 1P~4P 玩家栏、顶部回合/阶段/倒计时、右侧线索卡、底部终拍按钮和结算弹窗。

## 输出文件

| 路径 | 内容 |
| --- | --- |
| `playtest/runs/settlements.jsonl` | 每局一条结算真值 + 全回合轨迹 + 最终预测/建议 + 误差指标 |
| `playtest/logs/run_YYYYMMDD_HHMMSS.log` | 该次启动的终端 stdout/stderr 双路日志（UTF-8） |

这两个目录已加入 `.gitignore`，不会污染主仓库。`playtest/*.bat`、`README.md`、`run_with_tee.py`、`analyze_playtest.py` 受版本控制。

## 环境变量

测试启动器会设置：

- `ZZZ_SETTLEMENT_LOG=<repo>\playtest\runs\settlements.jsonl`
- `ZZZ_PLAYTEST_MODE=1`
- `ZZZ_PLAYTEST_RUN_ID=<yyyyMMdd_HHMMss>`
- `ZZZ_PLAYTEST_LOG=<repo>\playtest\logs\run_<run_id>.log`
- `ZZZ_HUD_CAPTURE_VISIBLE=0`（录屏可见版为 `1`）

`ZZZ_SETTLEMENT_LOG` 只影响测试脚本；正式 `启动悬浮窗.bat` 不设置它，所以不会往 `data/` 写战报。

## 离线分析

```powershell
.venv\Scripts\python.exe playtest\analyze_playtest.py
```

可选指定文件：

```powershell
.venv\Scripts\python.exe playtest\analyze_playtest.py --path playtest\runs\settlements.jsonl
```

统计内容包括：实测局数、估值 MAE/中位误差/平均有符号误差/MAPE、各场馆真实品质分布、角色识别置信度均值与低置信度数量，以及无真值、未完成、离场兜底、偏差过大、品质件数不一致等异常局提示。没有数据时会给出友好提示。

## 清理测试数据

确认不需要复盘后，直接删除：

```powershell
Remove-Item playtest\runs\* -Force
Remove-Item playtest\logs\* -Force
```

不要删除 `playtest/` 下的 `.bat`、`.py` 和 `README.md`。

## 热键

与正式版一致：

- `Ctrl+Alt+P`：切换鼠标穿透
- `Ctrl+Alt+H`：显示/隐藏 HUD
- `Ctrl+Alt+↑` / `Ctrl+Alt+↓`：调整不透明度
- `Ctrl+Alt+X`：切换截图可见/不可见

## 说明

`quality_counts` 是保守 best-effort：结算盘面立绘遮挡、同品质相邻件较多时可能返回空字典，而不是伪造数字。结算金额、outcome 和 1P~4P 净盈亏才是硬校验字段。

## 数据收集（可选，默认关闭）

- **默认不收集、不联网。** 在控制台「数据贡献（可选）」中明确勾选同意并填写 https 上传地址后才生效；说明更新（同意版本升级）后需要重新同意。
- **收集（基础档）**：场馆类型、估值摘要（期望/中位/分位数、格数）、结算盒子总价/胜负/品质件数、估值误差、客户端与校准包版本、日期（UTC，精确到天）、随机一次性记录编号。详细档额外含每回合估值摘要（最多 40 条）。
- **绝不收集**：玩家名/胜者名/角色、1P~4P 盈亏、截图录屏日志、本机路径、安装 ID、硬件指纹、精确时间。上传的记录均为本地白名单脱敏后的结果，可在设置页「预览将要上传的内容」逐条查看。
- **用途**：仅用于训练估值校准参数（整体尺度/偏移/分位宽度）。云端清洗、回测后由维护者离线签名发布；客户端用内置公钥验签，参数被硬性夹紧，可一键回滚到内置默认。
- **保留期**：云端隔离区原始记录 180 天后删除；已上传记录无法关联到个人，因此无法按人删除。关闭开关即停止收集，设置页可清空本地待上传队列。
- 云端参考实现见 `cloud/README.md`。

