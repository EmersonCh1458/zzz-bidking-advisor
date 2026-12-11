"""OCR 文本归一化：修复 RapidOCR 在拍卖大亨界面上的系统性误读。

RapidOCR 会把字母品质读成形近字，这些不是偶发错误，而是**稳定复现**的：

| 正确 | 常见误读 | 原因 |
| --- | --- | --- |
| `Z级` | `乙级` / `2级` | Z 与 乙、2 形近 |
| `S级` | `5级` | S 与 5 形近 |
| `B级` | `8级` | B 与 8 形近 |

一条「S级共 3 件」被读成「5级」，整条线索就废了，还会污染预测。所以归一化
必须在 OCR 之后、正则解析之前做。

参考上游 `ocr_normalizer.py` 的修正表，本实现只保留文本修复部分
（插件联动的自适应校准枢纽对我们没有意义）。
"""

from __future__ import annotations

import re
from typing import List, Tuple

# 品质前缀：允许「所有/全部/不含/最高品质为」等限定词原样保留
_PREFIX = r"(所有|全部|不含|没有|最高品质为?|最高稀有度为?|显示|揭示|只显示|仅显示)?"

_TIER_CHAR_FIXES: List[Tuple[re.Pattern, str]] = [
    (re.compile(_PREFIX + r"[乙Zz2]级"), r"\1Z级"),
    (re.compile(_PREFIX + r"[5Ss]级"), r"\1S级"),
    (re.compile(_PREFIX + r"[8Bb]级"), r"\1B级"),
    # 常见错字
    (re.compile(r"推品|裁品|蒇品|咸品"), "藏品"),
    (re.compile(r"导示|显赤"), "显示"),
    (re.compile(r"品所|品贡"), "品质"),
    (re.compile(r"单占数|总占数"), "总占格数"),
    (re.compile(r"平[均拘]单[价件价值]*"), "平均单件价值"),
    (re.compile(r"总数量"), "总件数"),
    (re.compile(r"轮[廓郭廊]"), "轮廓"),
    (re.compile(r"稀有[度渡]"), "稀有度"),
]

# 叠加层置信度噪点（如 "BUY 1.00" / "0.62"）。只在 aggressive 模式下清理，
# 因为正常数字里也可能出现小数。
_OVERLAY_NOISE_RE = re.compile(r"(?:BUY|购买|透买)?\s*\b[01]\.\d{2}\b", re.IGNORECASE)

_HAS_CJK = re.compile(r"[\u4e00-\u9fff]")


def has_chinese(text: str) -> bool:
    return bool(_HAS_CJK.search(text or ""))


def normalize_clue_text(raw_text: str, aggressive: bool = False) -> Tuple[str, List[str]]:
    """修复线索文本里的常见误读。

    参数
    ----
    aggressive : 是否清理叠加层置信度噪点。默认关闭 —— 底层 OCR 结果里可能
                 混着价格等纯数字，误删代价大；只在线索日志解析时打开。

    返回 ``(normalized_text, applied_fixes)``。
    """
    if not raw_text:
        return raw_text, []

    txt = raw_text.strip().replace("？", "?").replace("。", "").replace("，", ",")
    applied: List[str] = []

    if aggressive:
        cleaned = _OVERLAY_NOISE_RE.sub("", txt).strip()
        if cleaned != txt:
            applied.append("去除叠加层置信度噪点")
            txt = cleaned

    for pat, repl in _TIER_CHAR_FIXES:
        new_txt = pat.sub(repl, txt)
        if new_txt != txt:
            applied.append("%s -> %s" % (txt, new_txt))
            txt = new_txt

    if applied:
        txt = re.sub(r"\s+", "", txt)
    return txt, applied


class NormalizationStats:
    """统计修正次数，供界面展示「OCR 最近修了什么」。"""

    def __init__(self, max_log: int = 30) -> None:
        self.total = 0
        self.corrected = 0
        self._log: List[dict] = []
        self._max_log = max_log

    def record(self, raw: str, fixed: str, fixes: List[str]) -> None:
        self.total += 1
        if not fixes:
            return
        self.corrected += 1
        self._log.insert(0, {"raw": raw, "fixed": fixed, "fixes": fixes[:3]})
        del self._log[self._max_log:]

    def snapshot(self) -> dict:
        return {
            "total": self.total,
            "corrected": self.corrected,
            "recent": list(self._log[:10]),
        }


stats = NormalizationStats()
