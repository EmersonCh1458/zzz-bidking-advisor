# AGENTS.md — `zzz-bidking-advisor` 工程与模块交接规范

本文档为 `zzz-bidking-advisor` 的工程规范、模块化结构与离线开发约定（内部 Python 包名保持 `src/zzz_auction` 不变）。

---

## 一、项目工程规范与环境约束

1. **Python 与测试命令**：
   - 运行环境：Windows Python 3.10+（仓库内使用 `.venv\Scripts\python.exe`）。
   - 全量单元测试：
     ```powershell
     .\.venv\Scripts\python.exe -m unittest discover -s tests -q
     ```
   - 集成测试与录屏严格验收：
     ```powershell
     .\.venv\Scripts\python.exe -m pytest -q
     .\.venv\Scripts\python.exe research\verify_raw_videos.py --strict
     ```
2. **Windows 中文路径安全（强制规范）**：
   - **禁止**直接使用 `cv2.imread(str(path))` 或 `cv2.imwrite(...)` 读写包含非 ASCII 字符的路径。
   - 图片读取统一使用 `np.fromfile` + `cv2.imdecode`，写图使用 `cv2.imencode(".png", img)[1].tofile(str(path))`。
3. **基准坐标系与多分辨率**：
   - 传统 ROI 基准为 `1280×720`（`data/roi_config.json`）；非 16:9 投屏与自适应视口由 `yolo_locator.py`（`data/models/zzz_yolo11n_v2_1.onnx`）动态定位并映射。
4. **离线与合规底线**：
   - **完全离线零出站网络请求**：不含任何遥测上报或远程在线模型/先验拉取代码；仅支持本地导出脱敏诊断包用于 GitHub Issues 反馈。
   - **只读屏幕分析**：严禁加入任何自动点击、键鼠注入、内存读取或游戏客户端篡改代码。

---

## 二、核心代码分层（`src/zzz_auction/`）

### 1. 视觉感知管线（已模块化拆分）
| 模块 | 职责说明 |
| --- | --- |
| `yolo_locator.py` | 加载 `zzz_yolo11n_v2_1.onnx` 定位 6 类关键视口，支持 Dml/CPU 与非 16:9 坐标重映射 |
| `board_grid.py` | 12×10 向量化网格切分、HSV 品质/虚实掩码与连通域占格计算 |
| `sprite_matcher.py` | 加载 `data/sprites/`（354 张），按「占格数 + 品质」预建索引并执行向量化批量匹配 |
| `ocr_parsers.py` | 场馆、线索文本、价码、最终拍卖与结算页文本解析，对接 `ocr_normalizer.py` 与 `parse_gate.py` |
| `vision.py` | `BoardVisionParser` 门面与 `MatchStateTracker` 状态机，提供帧差分跳过与签名缓存 |

### 2. 决策与建模管线
| 模块 | 职责说明 |
| --- | --- |
| `catalog.py` / `combinations.py` / `hero_skills.py` | 355 件藏品数据库、条件组合过滤、12 位角色规则表（基于 30+ 场实录与公开机制独立建模） |
| `predictor.py` | System 2 约束蒙特卡洛采样兜底引擎 |
| `jev_features.py` / `jev_inference.py` | 共享 64 维状态编码器与 `jev_student_int8.onnx`（`dual_cnn_cross_v6_2`，约 118 KB）CPU INT8 推理引擎（`intra_op_num_threads=2`，0 VRAM） |
| `ppg_policy.py` | PPG v4（`zzz_ppg_policy_v4_best.onnx`，约 583 KB）终拍 Shadow 只读观测引擎，不覆盖主决策链路输出 |
| `policy.py` / `advisor.py` | 官方 25% 溢价分红、步长可达路径规划、System 1/2 双轨路由与每步决策建议聚合 |

### 3. 交互与运行入口
- `gui_launcher.py` / `packaging/launcher.py`：轻量桌面控制盒（单/双屏模式切换、本地日志/战报开关、本地脱敏 Issue 诊断包导出）。
- `overlay.py`：原生 Win32 置顶半透明悬浮窗（鼠标穿透 + 防截屏）。
- `server.py` / `cli.py` / `static/`：FastAPI 本地服务与局域网响应式控制台。

---

## 三、数据资产（`data/`）

- `data/models/`：`zzz_yolo11n_v2_1.onnx`（视口定位）、`jev_student_int8.onnx`（`dual_cnn_cross_v6_2`，约 118 KB，System 1 决策）、`zzz_ppg_policy_v4_best.onnx`（约 583 KB，PPG v4 终拍 Shadow 只读观测模式），通过 GitHub Releases 分发。
- `data/bidking_collectibles.json`：355 件藏品基础数据（含 `width`、`height` 与 9 种不可旋转轮廓）。
- `data/characters/` & `data/characters.json`：12 名竞拍角色头像与元数据。
- `data/sprites/` & `data/sprites_index.json` & `data/templates/`：藏品精灵图、索引与品类图标模板。
- `data/roi_config.json`：基准 ROI 与大众 / 新贵 / 富豪三大场馆经济参数。
