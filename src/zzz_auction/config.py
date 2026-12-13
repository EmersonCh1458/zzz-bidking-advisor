"""悬浮窗配置：热键、透明度、尺寸、位置。

配置落在项目根目录的 `hud_config.json`，改完不用重启程序，
在网页控制台的「悬浮窗设置」里点保存即可热生效。

本模块同时提供一个完全离线、零第三方依赖的二维码矩阵生成器，
供局域网配对码在 Tkinter / Pillow 里本地渲染（绝不请求任何外部二维码服务）。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .paths import runtime_root

CONFIG_PATH = runtime_root() / "hud_config.json"

# 热键键名 -> (界面显示名, 说明)
HOTKEY_META: Dict[str, Dict[str, str]] = {
    "click_through": {"label": "切换鼠标穿透", "hint": "开启后点击直接落到游戏里"},
    "toggle_visible": {
        "label": "显示 / 隐藏 HUD",
        "hint": "热键永远可用，穿透时也能按",
    },
    "opacity_up": {"label": "提高不透明度", "hint": ""},
    "opacity_down": {"label": "降低不透明度", "hint": ""},
    "capture_toggle": {
        "label": "切换截图可见性",
        "hint": "按一下能被截图/录屏拍到，再按一下恢复隐藏",
    },
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "hotkeys": {
        # Ctrl+Alt+O 在部分机器上被其它软件占用（实测会注册失败），默认改用 P
        "click_through": "ctrl+alt+p",
        "toggle_visible": "ctrl+alt+h",
        "opacity_up": "ctrl+alt+up",
        "opacity_down": "ctrl+alt+down",
        # Ctrl+Alt+S / Ctrl+Alt+C 在本机都被占用，改用 X
        "capture_toggle": "ctrl+alt+x",
    },
    "opacity": 92,
    "width": 332,
    "height": 70,
    "pos": None,  # [x, y] 或 null（右上角自动摆放）
    "display_mode": "single",  # single（单屏开 HUD）/ dual（双屏弹网页控制台）
    "hud_enabled": True,  # 是否显示置顶悬浮 HUD
    "auto_capture": True,  # 后端就绪后自动开始持续捕获（显示器 1，除非用户切换）
    "log_to_file": False,  # 是否把运行日志额外写入 playtest/logs/
    "save_settlements": False,  # 独立开关：是否保存本地战报 settlements.jsonl
    "lan_access": True,  # True -> 监听 0.0.0.0 允许同局域网访问；False -> 仅本机 127.0.0.1
    "auto_open_browser": False,  # True -> 启动时自动在本机弹出浏览器控制台（副屏用户可选）
    "lan_pairing_required": False,  # True -> 非本机访问必须输入 6 位配对码
}

# 严格校验用的元数据。所有 DEFAULT_CONFIG 的键都必须落在下面某一类里。
_BOOL_KEYS = (
    "hud_enabled",
    "auto_capture",
    "log_to_file",
    "save_settlements",
    "lan_access",
    "auto_open_browser",
    "lan_pairing_required",
)
_INT_RANGES = {
    "opacity": (20, 100),
    "width": (200, 1200),
    "height": (40, 400),
}
_ENUMS = {"display_mode": ("single", "dual")}
_HOTKEY_NAMES = tuple(DEFAULT_CONFIG["hotkeys"].keys())


def _warn_invalid(key: str, value: Any, reason: str) -> None:
    """用延迟导入写一条可读告警，避免 config <-> issue_export 循环导入。"""
    try:
        from .issue_export import LOG_BUFFER

        LOG_BUFFER.append(
            "CONFIG",
            f"配置项 {key}={value!r} 无效（{reason}），已回退默认值",
            level="WARN",
        )
    except Exception:  # 日志系统不可用时静默，配置读取绝不能因此失败
        pass


def _expected_text(key: str) -> str:
    if key in _BOOL_KEYS:
        return "需要 JSON 布尔值 true/false"
    if key in _INT_RANGES:
        lo, hi = _INT_RANGES[key]
        return f"需要 {lo}~{hi} 之间的整数"
    if key in _ENUMS:
        return "可选值：" + " / ".join(_ENUMS[key])
    if key == "pos":
        return "需要 null 或两个数字组成的坐标"
    if key == "hotkeys":
        return "需要 热键名 -> 组合键字符串"
    return "取值无效"


def _is_number(value: Any) -> bool:
    # 注意 bool 是 int 的子类，必须单独排除
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_value(key: str, value: Any) -> tuple[bool, Any]:
    """返回 (是否合法, 归一化后的值)。"""
    if key in _BOOL_KEYS:
        return (True, value) if isinstance(value, bool) else (False, None)
    if key in _INT_RANGES:
        lo, hi = _INT_RANGES[key]
        if isinstance(value, bool) or not isinstance(value, int):
            return False, None
        return (True, value) if lo <= value <= hi else (False, None)
    if key in _ENUMS:
        return (True, value) if value in _ENUMS[key] else (False, None)
    if key == "pos":
        if value is None:
            return True, None
        if (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and all(_is_number(v) for v in value)
        ):
            return True, [value[0], value[1]]
        return False, None
    # 未知键（理论上不会走到）按原值接受，保持向前兼容
    return True, value


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """合并配置，并对每一类键做严格类型 / 范围 / 枚举校验。

    非法值不会让程序崩溃，而是回退到默认值并写一条 CONFIG 告警。
    """
    out: Dict[str, Any] = {
        k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()
    }
    for k, v in (override or {}).items():
        if k not in DEFAULT_CONFIG:
            continue
        if k == "hotkeys":
            if not isinstance(v, dict):
                _warn_invalid(k, v, _expected_text(k))
                continue
            merged = dict(out.get("hotkeys", {}))
            for hk, hv in v.items():
                if hk not in _HOTKEY_NAMES:
                    # 未知热键名沿用旧行为：忽略，不影响其它配置
                    continue
                if not isinstance(hv, str) or not hv.strip():
                    _warn_invalid(f"hotkeys.{hk}", hv, "需要非空组合键字符串")
                    continue
                merged[hk] = hv.strip()
            out["hotkeys"] = merged
            continue
        ok, normalized = _validate_value(k, v)
        if ok:
            out[k] = normalized
        else:
            _warn_invalid(k, v, _expected_text(k))
    return out


def load_config() -> Dict[str, Any]:
    """读配置；文件不存在或损坏时返回默认值，不抛异常。"""
    if not CONFIG_PATH.exists():
        return json.loads(json.dumps(DEFAULT_CONFIG))
    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return json.loads(json.dumps(DEFAULT_CONFIG))
        return _merge(DEFAULT_CONFIG, raw)
    except Exception:
        return json.loads(json.dumps(DEFAULT_CONFIG))


def save_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """合并后写回，返回真正落盘的配置。"""
    merged = _merge(DEFAULT_CONFIG, cfg)
    CONFIG_PATH.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return merged


def hotkey_items(cfg: Dict[str, Any]) -> list:
    """给前端用的热键清单（含显示名与说明）。"""
    hk = cfg.get("hotkeys", {})
    return [
        {
            "name": name,
            "label": meta["label"],
            "hint": meta["hint"],
            "value": hk.get(name, DEFAULT_CONFIG["hotkeys"].get(name, "")),
        }
        for name, meta in HOTKEY_META.items()
    ]


# ---------------------------------------------------------------------------
# 完全离线的二维码生成器（Byte 模式 / 纠错等级 L / Version 2~4）
# ---------------------------------------------------------------------------
# 说明：项目禁止新增 pip 依赖，也不允许访问任何在线二维码 API，
# 因此这里用标准算法自行生成 QR 矩阵（Reed-Solomon 纠错 + 8 种掩码择优），
# 渲染交给调用方（Tkinter Canvas 或 Pillow）。
# Version 2~4 在纠错等级 L 下均为单块结构，无需交织，代码量最小且足够稳定。

# version -> (数据码字数, 纠错码字数)
_QR_VERSION_PARAMS: Dict[int, tuple[int, int]] = {
    2: (34, 10),
    3: (55, 15),
    4: (80, 20),
}
# version -> 对齐图案中心坐标（Version < 7 只有一个）
_QR_ALIGNMENT_CENTER: Dict[int, int] = {2: 18, 3: 22, 4: 26}


def _gf_mul(x: int, y: int) -> int:
    """GF(2^8) 乘法，本原多项式 0x11D。"""
    z = 0
    for i in range(7, -1, -1):
        z = (z << 1) ^ ((z >> 7) * 0x11D)
        z ^= ((y >> i) & 1) * x
    return z & 0xFF


def _gf_exp_table() -> List[int]:
    table = [0] * 512
    value = 1
    for i in range(255):
        table[i] = value
        value = _gf_mul(value, 2)
    for i in range(255, 512):
        table[i] = table[i - 255]
    return table


_GF_EXP = _gf_exp_table()


def _rs_generator(degree: int) -> List[int]:
    """生成多项式 g(x) = ∏(x - α^i)，系数按高次到低次排列。"""
    poly = [1]
    for i in range(degree):
        nxt = [0] * (len(poly) + 1)
        for j, coef in enumerate(poly):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, _GF_EXP[i])
        poly = nxt
    return poly


def _rs_remainder(data: List[int], degree: int) -> List[int]:
    gen = _rs_generator(degree)
    res = list(data) + [0] * degree
    for i in range(len(data)):
        coef = res[i]
        if coef:
            for j in range(1, len(gen)):
                res[i + j] ^= _gf_mul(gen[j], coef)
    return res[len(data) :]


def _choose_qr_version(payload_len: int) -> int:
    # 模式指示符 4 bit + 字符计数 8 bit = 12 bit 头部
    for version in (2, 3, 4):
        data_cw, _ = _QR_VERSION_PARAMS[version]
        if payload_len + 2 <= data_cw:
            return version
    raise ValueError("待编码内容过长（最多 78 字节），无法用二维码 Version 2~4 表示")


def _qr_encode_data(payload: bytes, version: int) -> List[int]:
    data_cw, ec_cw = _QR_VERSION_PARAMS[version]
    bits: List[int] = []

    def put(value: int, length: int) -> None:
        for i in range(length - 1, -1, -1):
            bits.append((value >> i) & 1)

    put(0b0100, 4)  # Byte 模式
    put(len(payload), 8)
    for byte in payload:
        put(byte, 8)

    capacity_bits = data_cw * 8
    if len(bits) > capacity_bits:
        raise ValueError("数据超出该版本二维码容量")
    for _ in range(min(4, capacity_bits - len(bits))):
        bits.append(0)  # 终止符
    while len(bits) % 8:
        bits.append(0)

    codewords: List[int] = []
    for i in range(0, len(bits), 8):
        byte = 0
        for bit in bits[i : i + 8]:
            byte = (byte << 1) | bit
        codewords.append(byte)
    pad = (0xEC, 0x11)
    k = 0
    while len(codewords) < data_cw:
        codewords.append(pad[k % 2])
        k += 1
    return codewords + _rs_remainder(codewords, ec_cw)


def _format_bits(mask: int) -> List[int]:
    """15 bit 格式信息：纠错等级 L(01) + 掩码编号，BCH(15,5) + 0x5412 掩码。"""
    data = (0b01 << 3) | mask
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    value = ((data << 10) | rem) ^ 0x5412
    # 低位在前：放置顺序要求 (8,0) 放 bit0
    return [(value >> i) & 1 for i in range(15)]


def _draw_function_patterns(
    modules: List[List[int]], is_func: List[List[bool]], version: int
) -> None:
    n = len(modules)

    def place(x: int, y: int, dark: bool) -> None:
        if 0 <= x < n and 0 <= y < n:
            modules[y][x] = 1 if dark else 0
            is_func[y][x] = True

    # 三个定位图案 + 分隔符
    for ox, oy in ((0, 0), (n - 7, 0), (0, n - 7)):
        for dy in range(-1, 8):
            for dx in range(-1, 8):
                inside = 0 <= dx <= 6 and 0 <= dy <= 6
                dark = inside and (
                    dx in (0, 6) or dy in (0, 6) or (2 <= dx <= 4 and 2 <= dy <= 4)
                )
                place(ox + dx, oy + dy, dark)

    # 定时图案
    for i in range(8, n - 8):
        place(i, 6, i % 2 == 0)
        place(6, i, i % 2 == 0)

    # 对齐图案（Version 2~4 只有一个，且不会与定位图案重叠）
    center = _QR_ALIGNMENT_CENTER[version]
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            x, y = center + dx, center + dy
            if not is_func[y][x]:
                place(x, y, max(abs(dx), abs(dy)) != 1)

    # 先按掩码 0 写入格式信息，占住功能区，待选掩码后再覆盖
    _draw_format_info(modules, is_func, 0)


def _draw_format_info(
    modules: List[List[int]], is_func: List[List[bool]], mask: int
) -> None:
    n = len(modules)
    bits = _format_bits(mask)

    def place(x: int, y: int, dark: bool) -> None:
        modules[y][x] = 1 if dark else 0
        is_func[y][x] = True

    for i in range(6):
        place(8, i, bits[i] == 1)
    place(8, 7, bits[6] == 1)
    place(8, 8, bits[7] == 1)
    place(7, 8, bits[8] == 1)
    for i in range(9, 15):
        place(14 - i, 8, bits[i] == 1)
    for i in range(8):
        place(n - 1 - i, 8, bits[i] == 1)
    for i in range(8, 15):
        place(8, n - 15 + i, bits[i] == 1)
    # 固定暗模块
    place(8, n - 8, True)


def _draw_data(
    modules: List[List[int]], is_func: List[List[bool]], codewords: List[int]
) -> None:
    n = len(modules)
    bits: List[int] = []
    for cw in codewords:
        for i in range(7, -1, -1):
            bits.append((cw >> i) & 1)
    index = 0
    right = n - 1
    while right >= 1:
        if right == 6:  # 跳过竖向定时图案所在的整列
            right = 5
        upward = ((right + 1) & 2) == 0
        for vert in range(n):
            for j in range(2):
                x = right - j
                y = (n - 1 - vert) if upward else vert
                if not is_func[y][x] and index < len(bits):
                    modules[y][x] = bits[index]
                    index += 1
        right -= 2


def _apply_mask(modules: List[List[int]], is_func: List[List[bool]], mask: int) -> None:
    n = len(modules)
    for y in range(n):
        for x in range(n):
            if is_func[y][x]:
                continue
            if mask == 0:
                invert = (x + y) % 2 == 0
            elif mask == 1:
                invert = y % 2 == 0
            elif mask == 2:
                invert = x % 3 == 0
            elif mask == 3:
                invert = (x + y) % 3 == 0
            elif mask == 4:
                invert = (y // 2 + x // 3) % 2 == 0
            elif mask == 5:
                invert = (x * y) % 2 + (x * y) % 3 == 0
            elif mask == 6:
                invert = ((x * y) % 2 + (x * y) % 3) % 2 == 0
            else:
                invert = ((x + y) % 2 + (x * y) % 3) % 2 == 0
            if invert:
                modules[y][x] ^= 1


def _penalty_score(modules: List[List[int]]) -> int:
    n = len(modules)
    score = 0

    # 规则 1：连续 5 个以上同色模块
    for lines in (modules, [list(col) for col in zip(*modules)]):
        for line in lines:
            run_color = line[0]
            run = 1
            for value in line[1:]:
                if value == run_color:
                    run += 1
                else:
                    if run >= 5:
                        score += 3 + (run - 5)
                    run_color = value
                    run = 1
            if run >= 5:
                score += 3 + (run - 5)

    # 规则 2：2x2 同色块
    for y in range(n - 1):
        for x in range(n - 1):
            color = modules[y][x]
            if (
                color == modules[y][x + 1]
                and color == modules[y + 1][x]
                and color == modules[y + 1][x + 1]
            ):
                score += 3

    # 规则 3：类似定位图案的 1:1:3:1:1 结构
    pattern_a = [1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    pattern_b = [0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1]
    for lines in (modules, [list(col) for col in zip(*modules)]):
        for line in lines:
            for x in range(n - 10):
                window = line[x : x + 11]
                if window == pattern_a or window == pattern_b:
                    score += 40

    # 规则 4：暗模块比例偏离 50%
    dark = sum(sum(row) for row in modules)
    total = n * n
    score += abs(dark * 20 - total * 10) // total * 10
    return score


def build_qr_matrix(data: str) -> List[List[bool]]:
    """把文本编码为二维码矩阵（True = 黑点）。

    纯 Python 实现：Byte 模式、纠错等级 L、Version 2~4，自动选择最小版本与掩码。
    """
    payload = data.encode("utf-8")
    version = _choose_qr_version(len(payload))
    codewords = _qr_encode_data(payload, version)
    size = version * 4 + 17
    modules = [[0] * size for _ in range(size)]
    is_func = [[False] * size for _ in range(size)]
    _draw_function_patterns(modules, is_func, version)
    _draw_data(modules, is_func, codewords)

    best: Optional[List[List[int]]] = None
    best_score: Optional[int] = None
    for mask in range(8):
        trial = [row[:] for row in modules]
        _apply_mask(trial, is_func, mask)
        _draw_format_info(trial, is_func, mask)
        score = _penalty_score(trial)
        if best_score is None or score < best_score:
            best, best_score = trial, score
    assert best is not None
    return [[bool(v) for v in row] for row in best]


def qr_matrix_to_image(matrix: List[List[bool]], scale: int = 6, border: int = 4):
    """把矩阵渲染成 Pillow 图像（懒导入 PIL，矩阵本身不依赖 Pillow）。"""
    from PIL import Image

    size = len(matrix)
    side = (size + border * 2) * scale
    image = Image.new("L", (side, side), 255)
    pixels = image.load()
    for y, row in enumerate(matrix):
        for x, dark in enumerate(row):
            if not dark:
                continue
            for dy in range(scale):
                for dx in range(scale):
                    pixels[(x + border) * scale + dx, (y + border) * scale + dy] = 0
    return image
