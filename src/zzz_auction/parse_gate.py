"""盘面/线索解析一致性闸门。

只接通三条保守规则，用来决定 ``parse_confidence``：

1. 盘面与线索表冲突（品质/品类/占格/总件数）；
2. 已揭总格数超过 12×10=120；
3. 已揭比例达到 25% 时，任何中等疑点直接降级为 ``low``。

``low`` 仅表示「本帧解析不可信」，由 server 的防抖门控决定是否沿用上一
帧估值，不做任何自动操作。闸门无法发现所有合法形状误切。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .models import (
    AggregateClues,
    BoardItem,
    CATEGORY_NAMES,
    MatchState,
    QUALITY_LABELS,
)

_BOARD_CELLS = 120
_HIGH_STAKES_REVEAL_RATIO = 0.25
_HIGH_STAKES_WARNING = "已揭格较多且边界存疑，暂缓出价建议"
_SINGLE_ROW_RELAX_TAG = "已仅忽略该行线索"


def _group_tag(label: str, key: int) -> str:
    if label == "品质":
        return f"{QUALITY_LABELS.get(key, key)}级"
    if label == "品类":
        return CATEGORY_NAMES.get(key, f"品类{key}")
    return f"{key}格藏品"


@dataclass
class GateResult:
    confidence: str = "high"
    warnings: List[str] = field(default_factory=list)
    dropped_blobs: int = 0
    dropped_blob_details: List[str] = field(default_factory=list)
    suspect_items: int = 0
    relaxed_rows: List[Tuple[str, int]] = field(default_factory=list)

    @property
    def degraded(self) -> bool:
        return self.confidence != "high"


def _find_single_row_relaxation(
    items: List[BoardItem],
    clues: AggregateClues,
    *,
    has_board_uncertainty: bool,
) -> Optional[Tuple[str, int, List[str]]]:
    """Detect when exactly ONE by_quality/by_category table row conflicts with high-confidence solid items."""
    if has_board_uncertainty:
        return None
    solid = [it for it in items if it.has_outline]
    if clues.total_items is not None and len(solid) > clues.total_items:
        return None
    for sz_key, sz_row in clues.by_cell_size.items():
        sz_group = [it for it in solid if it.cells == sz_key]
        if (sz_row.count is not None and len(sz_group) > sz_row.count) or (
            sz_row.total_cells is not None
            and sum(it.cells for it in sz_group) > sz_row.total_cells
        ):
            return None

    conflicts: List[Tuple[str, int, List[str]]] = []
    for label, group_attr, rows, attribute in (
        ("品质", "by_quality", clues.by_quality, "quality"),
        ("品类", "by_category", clues.by_category, "category_id"),
    ):
        for key, row in rows.items():
            group_all = [it for it in items if getattr(it, attribute) == key]
            solid_group = [it for it in group_all if it.has_outline]
            solid_count = len(solid_group)
            solid_cells = sum(it.cells for it in solid_group)
            all_cells = sum(it.cells for it in group_all)
            count_over = row.count is not None and solid_count > row.count
            solid_cells_over = (
                row.total_cells is not None and solid_cells > row.total_cells
            )
            dashed_only_over = (
                row.total_cells is not None
                and all_cells > row.total_cells
                and not solid_cells_over
            )
            if dashed_only_over and not count_over:
                # Dashed-only overflow is not a high-confidence solid conflict; keep strict low gate.
                return None
            if count_over or solid_cells_over:
                tag = _group_tag(label, key)
                warns: List[str] = []
                if count_over:
                    warns.append(
                        f"{tag}盘面 {solid_count} 件超过表格 {row.count} 件（{_SINGLE_ROW_RELAX_TAG}）"
                    )
                if solid_cells_over:
                    warns.append(
                        f"{tag}已揭 {all_cells} 格超过表格 {row.total_cells} 格（{_SINGLE_ROW_RELAX_TAG}）"
                    )
                conflicts.append((group_attr, key, warns))

    if len(conflicts) == 1:
        return conflicts[0]
    return None


def relax_conflicting_clue_rows(
    items: List[BoardItem],
    clues: AggregateClues,
    *,
    dropped_blobs: Optional[Sequence[str]] = None,
    margin_suspects: Optional[Sequence[str]] = None,
) -> Tuple[AggregateClues, List[Tuple[str, int]], List[str]]:
    """Return a copy of `clues` dropping ONLY a single conflicting by_quality/by_category row."""
    found = _find_single_row_relaxation(
        items,
        clues,
        has_board_uncertainty=bool(dropped_blobs or margin_suspects),
    )
    if found is None:
        return clues, [], []
    group_attr, key, warns = found
    rows_copy = dict(getattr(clues, group_attr))
    rows_copy.pop(key, None)
    relaxed_clues = clues.model_copy(update={group_attr: rows_copy})
    return relaxed_clues, [(group_attr, key)], warns


def apply_to_state(
    state: MatchState, gate: GateResult, *, settled: bool = False
) -> None:
    if settled:
        if state.dropped_blobs == 0 and state.suspect_items == 0:
            state.parse_confidence = "high"
            state.parse_warnings = [
                w
                for w in state.parse_warnings
                if "超过表格" not in w
                and "线索表" not in w
                and _HIGH_STAKES_WARNING not in w
            ]
        return
    order = {"high": 0, "medium": 1, "low": 2}
    state.parse_confidence = max(
        (state.parse_confidence, gate.confidence), key=order.__getitem__
    )
    state.parse_warnings = list(dict.fromkeys(state.parse_warnings + gate.warnings))
    state.dropped_blob_details = list(
        dict.fromkeys(state.dropped_blob_details + gate.dropped_blob_details)
    )
    state.dropped_blobs = len(state.dropped_blob_details)
    state.suspect_items = max(state.suspect_items, gate.suspect_items)
    # Rule 3: once a large share of the board is revealed, even a medium
    # suspicion (including a tolerated single clue-row conflict) is too risky
    # to drive the live particle estimate, so degrade to low.
    if (
        state.parse_confidence == "medium"
        and sum(it.cells for it in state.board_items)
        >= _BOARD_CELLS * _HIGH_STAKES_REVEAL_RATIO
    ):
        state.parse_confidence = "low"
        if _HIGH_STAKES_WARNING not in state.parse_warnings:
            state.parse_warnings.append(_HIGH_STAKES_WARNING)


def evaluate(
    items: List[BoardItem],
    clues: AggregateClues,
    dropped_blobs: Optional[List[str]] = None,
    *,
    ref_min_relaxed: bool = False,
    fallback_board_only: bool = False,
    margin_suspects: Optional[List[str]] = None,
    settled: bool = False,
) -> GateResult:
    details = list(dict.fromkeys(dropped_blobs or []))
    suspects = list(dict.fromkeys(margin_suspects or []))
    result = GateResult(
        dropped_blobs=len(details),
        dropped_blob_details=details,
        suspect_items=len(suspects),
    )
    solid = [it for it in items if it.has_outline]
    revealed = sum(it.cells for it in items)

    if suspects:
        if result.confidence == "high":
            result.confidence = "medium"
        result.warnings.append(f"{len(suspects)} 处格缝边界模糊（有替代切分）")

    if details:
        result.confidence = "low"
        result.warnings.append(f"{len(details)} 处盘面轮廓异常，识别可能不全")

    if revealed > _BOARD_CELLS:
        result.confidence = "low"
        result.warnings.append(f"已揭 {revealed} 格超出棋盘上限")

    if not settled:
        single_relax = _find_single_row_relaxation(
            items, clues, has_board_uncertainty=bool(details or suspects)
        )
        if single_relax is not None:
            group_attr, key, warns = single_relax
            result.relaxed_rows.append((group_attr, key))
            if result.confidence == "high":
                result.confidence = "medium"
            result.warnings.extend(warns)
        else:
            if clues.total_items is not None and len(solid) > clues.total_items:
                result.confidence = "low"
                result.warnings.append(
                    f"盘面 {len(solid)} 件超过表格登记总件数 {clues.total_items}"
                )

            for label, rows, attribute in (
                ("品质", clues.by_quality, "quality"),
                ("品类", clues.by_category, "category_id"),
                ("占格", clues.by_cell_size, "cells"),
            ):
                for key, row in rows.items():
                    # 虚线格的面积不等于所属物品的尺寸，不能匹配占格分组。
                    group = [
                        it
                        for it in items
                        if (attribute != "cells" or it.has_outline)
                        and getattr(it, attribute) == key
                    ]
                    count = sum(it.has_outline for it in group)
                    cells = sum(it.cells for it in group)
                    tag = _group_tag(label, key)
                    if row.count is not None and count > row.count:
                        result.confidence = "low"
                        result.warnings.append(
                            f"{tag}盘面 {count} 件超过表格 {row.count} 件"
                        )
                    if row.total_cells is not None and cells > row.total_cells:
                        result.confidence = "low"
                        result.warnings.append(
                            f"{tag}已揭 {cells} 格超过表格 {row.total_cells} 格"
                        )

    if ref_min_relaxed:
        if result.confidence == "high":
            result.confidence = "medium"
        result.warnings.append("参考估值与盘面冲突，已按盘面重算")
    if fallback_board_only and not settled:
        result.confidence = "low"
        result.warnings.append("线索表数字冲突，暂按盘面估算")

    if (
        result.confidence == "medium"
        and (bool(suspects) or ref_min_relaxed)
        and revealed >= _BOARD_CELLS * _HIGH_STAKES_REVEAL_RATIO
    ):
        result.confidence = "low"
        result.warnings.append(_HIGH_STAKES_WARNING)
    return result
