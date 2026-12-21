"""Constrained Monte-Carlo valuation of the BidKing blind box.

The board reveals shapes, qualities and categories; the clue table adds counts,
cell totals and value totals.  This module turns both into a posterior over the
box value with a constrained particle sampler:

1. every revealed item gets a candidate list (shape/quality/category/group
   constraints, character-skill pruning);
2. the whole box is sampled at a plausible cell count (observed 90-118);
3. unknown items fill the remaining cells under per-quality / per-category /
   per-size budgets, with one- and two-item group clues completed first;
4. samples are importance-weighted by value-total, average-value and in-game
   reference-range evidence, then summarised as mean, quantiles and histogram.

All knowledge comes from public game mechanics.  The sampler keeps only the
board state (``MatchState``), the catalogue and a seed for reproducibility.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .catalog import CollectibleCatalog
from .characters import CharacterConstraints, derive_constraints, self_character
from .combinations import FillPool, SmallGroup
from .models import (
    CATEGORY_NAMES,
    QUALITY_LABELS,
    AggregateClues,
    BoardItem,
    Collectible,
    HistogramBin,
    ItemEstimate,
    MatchState,
    PredictionResult,
)

BOARD_ROWS = 10
BOARD_COLS = 12
BOARD_CELLS = BOARD_ROWS * BOARD_COLS
OBSERVED_MIN_CELLS = 90
OBSERVED_MAX_CELLS = 118
OBSERVED_MODE_CELLS = 110
MAX_ITEM_CELLS = 12
LOG_WEIGHT_FLOOR = -30.0

# Immutable zero templates; per-sample accumulators are ``.copy()`` of these
# instead of rebuilding seven dictionaries inside the Monte-Carlo loop.
_QUALITY_VALUE_ZERO: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
_QUALITY_COUNT_ZERO: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
_CATEGORY_VALUE_ZERO: Dict[int, float] = {
    1: 0.0,
    2: 0.0,
    3: 0.0,
    4: 0.0,
    5: 0.0,
    6: 0.0,
}
_CATEGORY_COUNT_ZERO: Dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}


def _accumulate_item(
    item: Collectible,
    q_val: Dict[int, float],
    q_cnt: Dict[int, int],
    q_cells: Dict[int, int],
    c_val: Dict[int, float],
    c_cnt: Dict[int, int],
    c_cells: Dict[int, int],
    sz_cnt: Dict[int, int],
    sz_cells: Dict[int, int],
    size_values: Dict[int, List[float]],
) -> None:
    """Fold one drawn item into a sample's quality/category/size totals."""
    q_val[item.quality] += item.value
    q_cnt[item.quality] += 1
    q_cells[item.quality] += item.occupied_cells
    c_val[item.category_id] += item.value
    c_cnt[item.category_id] += 1
    c_cells[item.category_id] += item.occupied_cells
    sz_cnt[item.occupied_cells] = sz_cnt.get(item.occupied_cells, 0) + 1
    sz_cells[item.occupied_cells] = (
        sz_cells.get(item.occupied_cells, 0) + item.occupied_cells
    )
    size_values.setdefault(item.occupied_cells, []).append(item.value)


def is_transient_prediction_drop(
    previous: Optional[PredictionResult],
    current: Optional[PredictionResult],
) -> bool:
    """Detect a one-frame estimate collapse that is probably screen occlusion.

    A real clue update shifts the value but keeps a meaningful spread.  A
    transition banner or a bad reference-price OCR frame instead produces a
    sudden sub-55% drop together with a nearly point-mass posterior.  Callers
    should hold the previous result for one frame and accept the new one only
    if it repeats.
    """
    if previous is None or current is None:
        return False
    prev_total = float(previous.expected_total or 0.0)
    cur_total = float(current.expected_total or 0.0)
    if prev_total <= 0.0 or cur_total <= 0.0:
        return False
    if cur_total >= prev_total * 0.55:
        return False
    prev_iqr = max(0.0, float(previous.p75) - float(previous.p25))
    cur_iqr = max(0.0, float(current.p75) - float(current.p25))
    return cur_iqr <= max(50_000.0, prev_iqr * 0.35)


def _feasible_shapes_for_dashed(
    r: int,
    c: int,
    occupied_mask: np.ndarray,
    all_shapes: List[Tuple[int, int]],
    exclude_one_cell: bool = False,
) -> List[Tuple[int, int]]:
    """Shapes that fit a dashed clue anchored at its top-left cell ``(r, c)``.

    A dashed cell only proves where an item starts.  The item may therefore be
    any catalogue shape that stays on the board and does not overlap a solid
    rectangle or another dashed anchor.  The 1x1 possibility is dropped only
    when an external clue has exhausted every one-cell outline.
    """
    feasible: List[Tuple[int, int]] = []
    for height, width in all_shapes:
        if exclude_one_cell and height == 1 and width == 1:
            continue
        if r + height > BOARD_ROWS or c + width > BOARD_COLS:
            continue
        region = occupied_mask[r : r + height, c : c + width]
        allowed_overlap = 1 if occupied_mask[r, c] else 0
        if int(region.sum()) <= allowed_overlap:
            feasible.append((height, width))
    if feasible:
        return feasible
    return [] if exclude_one_cell else [(1, 1)]


@dataclass
class _Pruning:
    excluded_qualities: set
    excluded_categories: set
    grey_categories: Optional[set]


@dataclass
class _ItemPlan:
    board: BoardItem
    candidates: List[Collectible]
    ends: np.ndarray
    weights: np.ndarray
    shapes: List[Tuple[int, int]]
    exact: Optional[Collectible]


@dataclass
class _UnknownPools:
    constrained_qualities: set
    constrained_categories: set
    constrained_sizes: set
    quality: Dict[int, FillPool]
    category: Dict[int, FillPool]
    size: Dict[int, FillPool]
    free: FillPool


class AuctionPredictor:
    def __init__(self, catalog: CollectibleCatalog, seed: Optional[int] = None) -> None:
        self.catalog = catalog
        self.rng = np.random.default_rng(seed)
        self._py_rng = random.Random(seed)

    # ------------------------------------------------------------------ public
    def predict(self, state: MatchState, n_sim: int = 2000) -> PredictionResult:
        return self._predict(state, n_sim, use_combinations=True)

    # ----------------------------------------------------------------- private
    @staticmethod
    def _usable_board_items(
        board_items: List[BoardItem], drop_dashed: bool, notes: List[str]
    ) -> List[BoardItem]:
        if drop_dashed:
            kept = [bi for bi in board_items if bi.has_outline]
            if len(kept) != len(board_items):
                notes.append("已忽略全部虚线线索格，仅按实线轮廓与全局线索估计")
            return kept

        solid = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=bool)
        for bi in board_items:
            if bi.has_outline:
                solid[bi.r0 : bi.r1 + 1, bi.c0 : bi.c1 + 1] = True

        kept: List[BoardItem] = []
        dropped: List[str] = []
        for bi in board_items:
            if bi.has_outline:
                kept.append(bi)
                continue
            out_of_bounds = not (0 <= bi.r0 < BOARD_ROWS and 0 <= bi.c0 < BOARD_COLS)
            if out_of_bounds or bool(solid[bi.r0, bi.c0]):
                dropped.append(f"({bi.r0},{bi.c0})")
            else:
                kept.append(bi)
        if dropped:
            notes.append(
                "已忽略落在实线轮廓内部的虚线锚点（几何冲突）：" + "、".join(dropped)
            )
        return kept

    @staticmethod
    def _sanitize_total_items(
        clues: AggregateClues,
        board_items: List[BoardItem],
        notes: List[str],
    ) -> AggregateClues:
        """Drop a total-item count that the board geometry proves impossible."""
        total = clues.total_items
        if total is None:
            return clues

        reason = ""
        if total == 0:
            if board_items:
                reason = "盘面已有显露藏品"
        elif total < 0 or total > BOARD_CELLS:
            reason = f"超出 0～{BOARD_CELLS} 件的合理范围"
        elif total < len(board_items):
            reason = f"少于盘面已显露的 {len(board_items)} 件"
        elif board_items and total * MAX_ITEM_CELLS < OBSERVED_MIN_CELLS:
            reason = (
                f"最多只能覆盖 {total * MAX_ITEM_CELLS} 格，"
                f"低于实测最少 {OBSERVED_MIN_CELLS} 格"
            )
        else:
            known_counts = [
                sum(
                    int(row.count)
                    for row in rows.values()
                    if row.count is not None and row.count > 0
                )
                for rows in (clues.by_quality, clues.by_category)
            ]
            if known_counts and max(known_counts) > total:
                reason = f"少于分类线索合计的 {max(known_counts)} 件"

        if not reason:
            return clues
        notes.append(f"总件数线索 {total} 与盘面/格数约束冲突（{reason}），已忽略")
        return clues.model_copy(update={"total_items": None})

    @staticmethod
    def _sanitize_reference_bounds(
        clues: AggregateClues, notes: List[str]
    ) -> AggregateClues:
        """Ignore a contradictory reference range instead of lifting on a bad floor."""
        ref_min = clues.ref_min
        ref_max = clues.ref_max
        if ref_min is None and ref_max is None:
            return clues
        negative = (ref_min is not None and ref_min < 0) or (
            ref_max is not None and ref_max < 0
        )
        reversed_pair = (
            ref_min is not None and ref_max is not None and ref_min > ref_max
        )
        if not negative and not reversed_pair:
            return clues
        if reversed_pair:
            reason = f"下限 {ref_min:,} 高于上限 {ref_max:,}"
        else:
            reason = "下限或上限为负值"
        notes.append(f"游戏整盒参考区间异常（{reason}），已忽略该参考区间")
        return clues.model_copy(update={"ref_min": None, "ref_max": None})

    @staticmethod
    def _box_cell_bounds(
        board_items: List[BoardItem],
        clues: AggregateClues,
        required_end: int,
        notes: List[str],
    ) -> Tuple[int, int]:
        """Intersect the observed box range with evidence for its row-major end."""
        if clues.total_items == 0 and not board_items:
            return 0, 0

        floor = required_end
        exact: set = set()
        for rows, labels in (
            (clues.by_quality, QUALITY_LABELS),
            (clues.by_category, CATEGORY_NAMES),
        ):
            cells = [
                rows[k].total_cells
                for k in labels
                if k in rows and rows[k].total_cells is not None
            ]
            floor = max(floor, sum(cells))
            if len(cells) == len(labels):
                exact.add(sum(cells))

        floor = max(floor, sum(it.cells if it.has_outline else 1 for it in board_items))

        if len(exact) == 1:
            total = next(iter(exact))
            if floor <= total <= BOARD_CELLS:
                if not OBSERVED_MIN_CELLS <= total <= OBSERVED_MAX_CELLS:
                    notes.append(
                        f"完整占格线索合计 {total} 格，超出实测范围 90～118 格"
                    )
                return total, total
        if exact:
            notes.append("完整占格线索与其他线索或盘面冲突，请核对识别结果")
        if floor > OBSERVED_MAX_CELLS:
            notes.append(
                f"盘面或线索要求至少 {floor} 格，超出实测范围 90～118 格，请核对"
            )
            return min(floor, BOARD_CELLS), BOARD_CELLS

        upper = OBSERVED_MAX_CELLS
        if clues.total_items is not None:
            upper = min(upper, max(0, clues.total_items * BOARD_ROWS))
        if upper < floor:
            upper = floor
        return max(min(OBSERVED_MIN_CELLS, upper), floor), upper

    def _resolve_pruning(
        self,
        clues: AggregateClues,
        board_items: List[BoardItem],
        character_constraints: Optional[CharacterConstraints],
        notes: List[str],
    ) -> _Pruning:
        excluded_q = set(clues.exhausted_qualities)
        excluded_c = set(clues.exhausted_categories)
        grey_categories: Optional[set] = None

        if character_constraints is not None:
            excluded_q |= set(character_constraints.exhausted_qualities)
            excluded_c |= set(character_constraints.exhausted_categories)
            excluded_c |= set(character_constraints.unknown_excluded_categories)
            if character_constraints.grey_allowed_categories:
                grey_categories = set(character_constraints.grey_allowed_categories)
            if character_constraints.exhausted_qualities:
                notes.append(
                    "角色技能排空品质："
                    + "/".join(
                        QUALITY_LABELS[q]
                        for q in sorted(character_constraints.exhausted_qualities)
                    )
                )
            if character_constraints.exhausted_categories:
                notes.append(
                    "角色技能排空品类："
                    + "/".join(
                        CATEGORY_NAMES[c]
                        for c in sorted(character_constraints.exhausted_categories)
                    )
                )

        if clues.highest_quality is not None:
            for q in range(clues.highest_quality + 1, 6):
                excluded_q.add(q)

        revealed_count = {q: 0 for q in range(1, 6)}
        revealed_cells = {q: 0 for q in range(1, 6)}
        for bi in board_items:
            if bi.quality is not None:
                revealed_count[bi.quality] += 1
                revealed_cells[bi.quality] += bi.cells if bi.has_outline else 1

        for q, row in clues.by_quality.items():
            if row.count == 0 or row.total_cells == 0 or row.total_value == 0:
                excluded_q.add(q)
            elif row.count is not None and revealed_count[q] >= row.count:
                excluded_q.add(q)
            elif row.total_cells is not None and revealed_cells[q] >= row.total_cells:
                excluded_q.add(q)

        if excluded_q:
            notes.append(
                "已对灰色未知品质物品及未显露区域剪枝排除: "
                + "/".join(QUALITY_LABELS[q] for q in sorted(excluded_q))
                + "级"
            )
        return _Pruning(excluded_q, excluded_c, grey_categories)

    def _build_groups(
        self,
        clues: AggregateClues,
        board_items: List[BoardItem],
        use_combinations: bool,
        notes: List[str],
    ) -> Dict[Tuple[str, int], SmallGroup]:
        groups: Dict[Tuple[str, int], SmallGroup] = {}
        size_labels = {sz: f"{sz}格" for sz in clues.by_cell_size}

        for attr, rows, labels in (
            ("quality", clues.by_quality, QUALITY_LABELS),
            ("category_id", clues.by_category, CATEGORY_NAMES),
            ("occupied_cells", clues.by_cell_size, size_labels),
        ):
            for key, row in rows.items():
                visible = [
                    it
                    for it in board_items
                    if (
                        (it.cells if it.has_outline else 1)
                        if attr == "occupied_cells"
                        else getattr(it, attr)
                    )
                    == key
                ]
                if row.count is not None and len(visible) > row.count:
                    notes.append(
                        f"{labels[key]}盘面已识别 {len(visible)} 件，超过线索的 {row.count} 件"
                    )
                visible_cells = sum(it.cells if it.has_outline else 1 for it in visible)
                if row.total_cells is not None and visible_cells > row.total_cells:
                    notes.append(
                        f"{labels[key]}盘面至少占 {visible_cells} 格，超过线索的 {row.total_cells} 格"
                    )
                if not use_combinations or row.count not in (1, 2):
                    continue
                if (
                    row.total_cells is None
                    and row.total_value is None
                    and row.avg_value is None
                ):
                    continue
                pool = [it for it in self.catalog.items if getattr(it, attr) == key]
                group = SmallGroup(pool, row, self.catalog)
                if group.support:
                    groups[(attr, key)] = group
                    notes.append(
                        f"{labels[key]}线索有 {len(group.completions[()])} 种藏品组合"
                    )
                else:
                    notes.append(
                        f"{labels[key]}线索在图鉴中无匹配组合，已按近似线索处理"
                    )
        return groups

    def _candidate_list(
        self,
        bi: BoardItem,
        clues: AggregateClues,
        pruning: _Pruning,
        groups: Dict[Tuple[str, int], SmallGroup],
        occupied_mask: np.ndarray,
        all_shapes: List[Tuple[int, int]],
        exclude_dashed_one: bool,
        notes: List[str],
    ) -> Tuple[List[Collectible], List[Tuple[int, int]]]:
        def supported(item: Collectible) -> bool:
            for attr, key in (
                ("quality", item.quality),
                ("category_id", item.category_id),
                ("occupied_cells", item.occupied_cells),
            ):
                group = groups.get((attr, key))
                if group is not None and item.item_id not in group.support:
                    return False
            return True

        if bi.exact_item_id is not None and bi.exact_item_id in self.catalog.by_id:
            exact = self.catalog.by_id[bi.exact_item_id]
            cands = [exact]
            feasible = [(exact.rows, exact.cols)]
        elif bi.has_outline:
            feasible = [(bi.rows, bi.cols)]
            cands = self.catalog.filter_candidates(
                quality=bi.quality,
                category_id=bi.category_id,
                shape=(bi.rows, bi.cols),
            )
            if not cands:  # tolerate a misread quality/category icon
                cands = self.catalog.filter_candidates(
                    quality=bi.quality, shape=(bi.rows, bi.cols)
                )
            if not cands:
                cands = self.catalog.filter_candidates(shape=(bi.rows, bi.cols))
        else:
            feasible = _feasible_shapes_for_dashed(
                bi.r0,
                bi.c0,
                occupied_mask,
                all_shapes,
                exclude_one_cell=exclude_dashed_one,
            )
            if not feasible:
                feasible = _feasible_shapes_for_dashed(
                    bi.r0, bi.c0, occupied_mask, all_shapes
                )
                notes.append(
                    "虚线锚点仅剩 1×1 可放，但与已排空线索冲突，已保留并提示核对"
                )
            cands = self.catalog.filter_candidates(
                quality=bi.quality,
                category_id=bi.category_id,
                allowed_shapes=feasible,
            )
            if not cands:
                cands = self.catalog.filter_candidates(
                    quality=bi.quality, category_id=bi.category_id
                )
            if not cands:
                cands = self.catalog.filter_candidates(quality=bi.quality)

        if not cands:
            cands = list(self.catalog.items)

        # 南宫羽 R1: every grey outline belongs to category 3 or 5.
        if (
            pruning.grey_categories
            and bi.has_outline
            and bi.quality is None
            and bi.category_id is None
        ):
            whitelisted = [c for c in cands if c.category_id in pruning.grey_categories]
            if whitelisted:
                cands = whitelisted

        if bi.quality is None and pruning.excluded_qualities:
            filtered = [c for c in cands if c.quality not in pruning.excluded_qualities]
            if filtered:
                cands = filtered
        elif clues.highest_quality is not None:
            filtered = [c for c in cands if c.quality <= clues.highest_quality]
            if filtered:
                cands = filtered

        if groups:
            narrowed = [it for it in cands if supported(it)]
            if narrowed:
                cands = narrowed
        return cands, feasible

    def _resolve_layout(
        self,
        board_items: List[BoardItem],
        clues: AggregateClues,
        pruning: _Pruning,
        groups: Dict[Tuple[str, int], SmallGroup],
        occupied_mask: np.ndarray,
        exclude_dashed_one: bool,
        notes: List[str],
    ) -> Tuple[
        List[Tuple[BoardItem, List[Collectible], List[Tuple[int, int]], np.ndarray]],
        int,
    ]:
        """Resolve candidate lists and row-major ends for every revealed item."""
        all_shapes = self.catalog.all_shapes
        raw: List[
            Tuple[BoardItem, List[Collectible], List[Tuple[int, int]], np.ndarray]
        ] = []
        required_end = 0

        for bi in board_items:
            cands, feasible = self._candidate_list(
                bi,
                clues,
                pruning,
                groups,
                occupied_mask,
                all_shapes,
                exclude_dashed_one,
                notes,
            )

            if bi.has_outline:
                ends = np.full(len(cands), bi.r1 * BOARD_COLS + bi.c1 + 1)
            else:
                fitting = [
                    it
                    for it in cands
                    if bi.r0 + it.rows <= BOARD_ROWS and bi.c0 + it.cols <= BOARD_COLS
                ]
                if not fitting:
                    fitting = self.catalog.filter_candidates(allowed_shapes=feasible)
                    notes.append("虚线格的识别信息与边界冲突，已按可放入的尺寸估计")
                cands = fitting
                feasible = sorted({(it.rows, it.cols) for it in cands})
                ends = np.array(
                    [
                        (bi.r0 + it.rows - 1) * BOARD_COLS + bi.c0 + it.cols
                        for it in cands
                    ]
                )
            raw.append((bi, cands, feasible, ends))
            if len(ends):
                required_end = max(required_end, int(ends.min()))
        return raw, required_end

    def _finalize_plans(
        self,
        raw: List[
            Tuple[BoardItem, List[Collectible], List[Tuple[int, int]], np.ndarray]
        ],
        max_box_cells: int,
    ) -> Tuple[List[_ItemPlan], List[ItemEstimate], int, int]:
        """Trim candidates by the box end and derive per-item estimates."""
        plans: List[_ItemPlan] = []
        estimates: List[ItemEstimate] = []
        known_min_sum = 0
        known_max_sum = 0

        for bi, cands, feasible, ends in raw:
            order = np.argsort(ends, kind="stable")
            order = order[ends[order] <= max_box_cells]
            cands = [cands[i] for i in order]
            ends = ends[order]

            values = np.array([it.value for it in cands])
            probs = self._candidate_probs(cands)
            c_min = int(values.min())
            c_max = int(values.max())
            c_mean = float(np.dot(values, probs))
            known_min_sum += c_min
            known_max_sum += c_max

            exact = None
            if bi.exact_item_id is not None:
                exact = next((c for c in cands if c.item_id == bi.exact_item_id), None)
            if exact is not None:
                bi.est_min = int(exact.value)
                bi.est_max = int(exact.value)
                bi.est_expected = int(exact.value)
                bi.est_note = f"精确识别：{exact.name}"
            elif cands:
                bi.est_min = c_min
                bi.est_max = c_max
                bi.est_expected = int(round(c_mean))
                bi.est_note = f"候选 {len(cands)} 件 · 占格 {bi.rows}×{bi.cols}"
            else:
                bi.est_min = None
                bi.est_max = None
                bi.est_expected = None
                bi.est_note = ""

            plans.append(
                _ItemPlan(
                    board=bi,
                    candidates=cands,
                    ends=ends,
                    weights=probs,
                    shapes=feasible,
                    exact=exact,
                )
            )
            estimates.append(
                ItemEstimate(
                    r0=bi.r0,
                    c0=bi.c0,
                    r1=bi.r1,
                    c1=bi.c1,
                    has_outline=bi.has_outline,
                    quality=bi.quality,
                    category_id=bi.category_id,
                    candidate_count=len(cands),
                    min_value=c_min,
                    max_value=c_max,
                    mean_value=round(c_mean, 1),
                    allowed_shapes=feasible,
                    sample_names=[
                        c.name for c in sorted(cands, key=lambda x: -x.value)[:3]
                    ],
                )
            )
        return plans, estimates, known_min_sum, known_max_sum

    def _candidate_probs(self, items: List[Collectible]) -> np.ndarray:
        weights = np.array(
            [self.catalog.item_weight(it) for it in items], dtype=np.float64
        )
        total = weights.sum()
        if total > 0:
            return weights / total
        return np.full(len(items), 1.0 / len(items))

    @staticmethod
    def _feasible_unknown_shapes(
        board_items: Sequence[BoardItem], catalog_items: Sequence[Collectible]
    ) -> Optional[set]:
        """Return (rows, cols) shapes that physically fit in at least one free pocket."""
        if not board_items:
            return None
        free = np.ones((BOARD_ROWS, BOARD_COLS), dtype=bool)
        for bi in board_items:
            if bi.has_outline:
                r0 = max(0, bi.r0)
                r1 = min(BOARD_ROWS - 1, bi.r1)
                c0 = max(0, bi.c0)
                c1 = min(BOARD_COLS - 1, bi.c1)
                if r0 <= r1 and c0 <= c1:
                    free[r0 : r1 + 1, c0 : c1 + 1] = False
            elif 0 <= bi.r0 < BOARD_ROWS and 0 <= bi.c0 < BOARD_COLS:
                free[bi.r0, bi.c0] = False
        if not bool(free.any()):
            return None

        unique_shapes = {(int(it.rows), int(it.cols)) for it in catalog_items}
        feasible = set()
        for h, w in unique_shapes:
            if h <= 0 or w <= 0 or h > BOARD_ROWS or w > BOARD_COLS:
                continue
            fits = False
            for r in range(BOARD_ROWS - h + 1):
                for c in range(BOARD_COLS - w + 1):
                    if bool(free[r : r + h, c : c + w].all()):
                        fits = True
                        break
                if fits:
                    break
            if fits:
                feasible.add((h, w))
        return feasible or None

    def _build_unknown_pools(
        self,
        clues: AggregateClues,
        pruning: _Pruning,
        groups: Dict[Tuple[str, int], SmallGroup],
        board_items: Optional[Sequence[BoardItem]] = None,
    ) -> _UnknownPools:
        constrained_q = {
            q
            for q, row in clues.by_quality.items()
            if row.total_cells is not None or row.count is not None
        }
        constrained_c = {
            c
            for c, row in clues.by_category.items()
            if row.total_cells is not None or row.count is not None
        }
        constrained_sizes = {
            sz
            for sz, row in clues.by_cell_size.items()
            if row.total_cells is not None or row.count is not None
        }

        # Groups complete themselves; ordinary pools must not draw their items
        # a second time.
        def blocked_by_group(item: Collectible) -> bool:
            return (
                ("quality", item.quality) in groups
                or ("category_id", item.category_id) in groups
                or ("occupied_cells", item.occupied_cells) in groups
            )

        unknown_pool = [
            it
            for it in self.catalog.items
            if it.quality not in pruning.excluded_qualities
            and it.category_id not in pruning.excluded_categories
            and not blocked_by_group(it)
        ]
        feasible_shapes = (
            self._feasible_unknown_shapes(board_items, unknown_pool)
            if board_items
            else None
        )
        if feasible_shapes:
            topo_pruned = [
                it for it in unknown_pool if (int(it.rows), int(it.cols)) in feasible_shapes
            ]
            if topo_pruned:
                unknown_pool = topo_pruned

        quality_pools = {
            q: [it for it in unknown_pool if it.quality == q] for q in QUALITY_LABELS
        }
        category_pools = {
            cid: [
                it
                for it in unknown_pool
                if it.category_id == cid and it.quality not in constrained_q
            ]
            for cid in CATEGORY_NAMES
        }
        free_pool = [
            it
            for it in unknown_pool
            if it.quality not in constrained_q and it.category_id not in constrained_c
        ]
        size_pools = {
            sz: [
                it
                for it in unknown_pool
                if it.occupied_cells == sz
                and it.quality not in constrained_q
                and it.category_id not in constrained_c
            ]
            for sz in constrained_sizes
        }

        return _UnknownPools(
            constrained_qualities=constrained_q,
            constrained_categories=constrained_c,
            constrained_sizes=constrained_sizes,
            quality={
                q: FillPool(pool, self.catalog, BOARD_CELLS)
                for q, pool in quality_pools.items()
            },
            category={
                cid: FillPool(pool, self.catalog, BOARD_CELLS)
                for cid, pool in category_pools.items()
            },
            size={
                sz: FillPool(pool, self.catalog, BOARD_CELLS)
                for sz, pool in size_pools.items()
            },
            free=FillPool(free_pool, self.catalog, BOARD_CELLS),
        )

    def _predict(
        self,
        state: MatchState,
        n_sim: int,
        use_combinations: bool,
        drop_dashed: bool = False,
    ) -> PredictionResult:
        notes: List[str] = []
        board_items = self._usable_board_items(state.board_items, drop_dashed, notes)
        clues = self._sanitize_total_items(state.clues, board_items, notes)
        clues = self._sanitize_reference_bounds(clues, notes)

        character_constraints: Optional[CharacterConstraints] = None
        try:
            self_char = self_character(state)
            if self_char is not None:
                character_constraints = derive_constraints(
                    self_char, max(1, state.round_num), clues.raw_texts
                )
        except Exception:
            character_constraints = None

        # A dashed cell only proves the top-left corner.  Drop the 1x1 option
        # only when an external clue has exhausted every one-cell outline.
        one_row = clues.by_cell_size.get(1)
        solid_one_count = sum(
            1 for bi in board_items if bi.has_outline and bi.rows == 1 and bi.cols == 1
        )
        exclude_dashed_one = False
        if one_row is not None:
            if one_row.count == 0 or one_row.total_cells == 0:
                exclude_dashed_one = True
            elif one_row.count is not None and solid_one_count >= one_row.count:
                exclude_dashed_one = True
            elif (
                one_row.total_cells is not None
                and solid_one_count >= one_row.total_cells
            ):
                exclude_dashed_one = True
        if exclude_dashed_one:
            notes.append("外部线索已排空 1 格轮廓，虚线锚点不再保留 1×1 候选")

        occupied_mask = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=bool)
        for bi in board_items:
            if bi.has_outline:
                occupied_mask[bi.r0 : bi.r1 + 1, bi.c0 : bi.c1 + 1] = True
            else:
                occupied_mask[bi.r0, bi.c0] = True

        pruning = self._resolve_pruning(
            clues, board_items, character_constraints, notes
        )
        groups = self._build_groups(clues, board_items, use_combinations, notes)

        raw, required_end = self._resolve_layout(
            board_items,
            clues,
            pruning,
            groups,
            occupied_mask,
            exclude_dashed_one,
            notes,
        )
        min_box_cells, max_box_cells = self._box_cell_bounds(
            board_items, clues, required_end, notes
        )
        notes.append(f"本局有效占格范围：{min_box_cells}～{max_box_cells} 格")

        plans, item_estimates, known_min_sum, known_max_sum = self._finalize_plans(
            raw, max_box_cells
        )

        pools = self._build_unknown_pools(
            clues, pruning, groups, board_items=board_items
        )

        if min_box_cells < max_box_cells:
            mode = min(max_box_cells, max(min_box_cells, OBSERVED_MODE_CELLS))
            target_boxes = np.rint(
                self.rng.triangular(min_box_cells, mode, max_box_cells, size=n_sim)
            ).astype(np.int32)
        else:
            target_boxes = np.full(n_sim, max_box_cells, dtype=np.int32)

        sampled_indices: List[np.ndarray] = []
        for plan in plans:
            if len(plan.ends) <= 1:
                sampled_indices.append(np.zeros(n_sim, dtype=np.int32))
                continue
            allowed = np.searchsorted(plan.ends, target_boxes, side="right")
            cdf = np.cumsum(plan.weights)
            mass = cdf[allowed - 1]
            u = self.rng.random(n_sim)
            indices = np.searchsorted(cdf, u * mass, side="right")
            # Zero venue weight on every fitting candidate -> uniform fallback.
            sampled_indices.append(
                np.where(mass > 0, indices, (u * allowed).astype(int))
            )

        sim_total = np.zeros(n_sim, dtype=np.float64)
        sim_raw = np.zeros(n_sim, dtype=np.float64)
        sim_known = np.zeros(n_sim, dtype=np.float64)
        sim_unknown = np.zeros(n_sim, dtype=np.float64)
        sim_weight = np.ones(n_sim, dtype=np.float64)
        sim_box = np.zeros(n_sim, dtype=np.float64)
        sim_unknown_cells = np.zeros(n_sim, dtype=np.float64)

        valid_layout = np.ones(n_sim, dtype=bool)
        valid_budget = np.ones(n_sim, dtype=bool)
        completion_cache: Dict[object, Tuple[list, list]] = {}

        # Draw the most selective group first; later groups see its items.
        group_order = sorted(groups, key=lambda key: len(groups[key].completions[()]))

        quality_totals = {
            q for q, row in clues.by_quality.items() if row.total_value is not None
        }
        category_totals = {
            c for c, row in clues.by_category.items() if row.total_value is not None
        }
        prefer_quality = len(quality_totals) / len(QUALITY_LABELS) >= len(
            category_totals
        ) / len(CATEGORY_NAMES)
        shared = [
            it
            for it in self.catalog.items
            if it.quality in quality_totals
            and it.category_id in category_totals
            and _item_supported(it, groups)
        ]
        soft_qualities = set() if prefer_quality else {it.quality for it in shared}
        soft_categories = {it.category_id for it in shared} if prefer_quality else set()
        universe = [
            it
            for it in self.catalog.items
            if _item_supported(it, groups)
            and (clues.highest_quality is None or it.quality <= clues.highest_quality)
            and it.quality not in pruning.excluded_qualities
            and it.category_id not in pruning.excluded_categories
        ]
        complete_partition = bool(universe) and all(
            it.quality in quality_totals or it.category_id in category_totals
            for it in universe
        )

        # Pre-build the solid occupancy once; only dashed anchors need a fresh
        # copy per sample, and a board with no dashed anchor needs no check.
        solid_placement = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=bool)
        for bi in board_items:
            if bi.has_outline:
                solid_placement[bi.r0 : bi.r1 + 1, bi.c0 : bi.c1 + 1] = True
        has_dashed = any(not plan.board.has_outline for plan in plans)
        plan_candidates = [plan.candidates for plan in plans]
        size_zero = {sz: 0 for sz in clues.by_cell_size}

        ref_max_applied = False
        ref_max_revealed_only_skipped = False
        for sample in range(n_sim):
            target_box = int(target_boxes[sample])
            sim_box[sample] = target_box

            q_val: Dict[int, float] = _QUALITY_VALUE_ZERO.copy()
            q_cnt: Dict[int, int] = _QUALITY_COUNT_ZERO.copy()
            q_cells: Dict[int, int] = _QUALITY_COUNT_ZERO.copy()
            c_val: Dict[int, float] = _CATEGORY_VALUE_ZERO.copy()
            c_cnt: Dict[int, int] = _CATEGORY_COUNT_ZERO.copy()
            c_cells: Dict[int, int] = _CATEGORY_COUNT_ZERO.copy()
            sz_cnt: Dict[int, int] = size_zero.copy()
            sz_cells: Dict[int, int] = size_zero.copy()
            size_values: Dict[int, List[float]] = {}

            drawn = [
                candidates[int(indices[sample])]
                for candidates, indices in zip(plan_candidates, sampled_indices)
            ]

            known_value = 0.0
            known_cells = 0
            for item in drawn:
                known_value += item.value
                known_cells += item.occupied_cells
                _accumulate_item(
                    item,
                    q_val,
                    q_cnt,
                    q_cells,
                    c_val,
                    c_cnt,
                    c_cells,
                    sz_cnt,
                    sz_cells,
                    size_values,
                )

            # Dashed items are top-left anchors: their multi-cell bodies must
            # not overlap one another or a solid rectangle.
            if has_dashed:
                placement = solid_placement.copy()
                for plan, item in zip(plans, drawn):
                    bi = plan.board
                    if bi.has_outline:
                        continue
                    r_end, c_end = bi.r0 + item.rows, bi.c0 + item.cols
                    if r_end > BOARD_ROWS or c_end > BOARD_COLS:
                        valid_layout[sample] = False
                        break
                    if placement[bi.r0 : r_end, bi.c0 : c_end].any():
                        valid_layout[sample] = False
                        break
                    placement[bi.r0 : r_end, bi.c0 : c_end] = True
                if not valid_layout[sample]:
                    continue

            sampled_known_value = known_value
            remaining_cells = max(0, target_box - known_cells)
            sim_unknown_cells[sample] = remaining_cells
            unknown_value = 0.0

            completed = set()
            for key in group_order:
                attr, value = key
                seen = tuple(
                    sorted(it.item_id for it in drawn if getattr(it, attr) == value)
                )
                cache_key = (key, seen)
                if cache_key not in completion_cache:
                    options: List[tuple] = []
                    cumulative: List[float] = []
                    mass = 0.0
                    for combo, weight in groups[key].completions.get(seen, ()):
                        if any(
                            it.quality in pruning.excluded_qualities
                            or it.category_id in pruning.excluded_categories
                            or ("quality", it.quality) in completed
                            or ("category_id", it.category_id) in completed
                            or not _item_supported(it, groups)
                            for it in combo
                        ):
                            continue
                        options.append(combo)
                        mass += weight
                        cumulative.append(mass)
                    completion_cache[cache_key] = (options, cumulative)

                options, cumulative = completion_cache[cache_key]
                if not options:
                    valid_layout[sample] = False
                    break
                if cumulative[-1]:
                    chosen = self._py_rng.choices(options, cum_weights=cumulative)[0]
                else:
                    chosen = self._py_rng.choice(options)
                for item in chosen:
                    drawn.append(item)
                    _accumulate_item(
                        item,
                        q_val,
                        q_cnt,
                        q_cells,
                        c_val,
                        c_cnt,
                        c_cells,
                        sz_cnt,
                        sz_cells,
                        size_values,
                    )
                    unknown_value += item.value
                    remaining_cells -= item.occupied_cells
                completed.add(key)

            if not valid_layout[sample] or remaining_cells < 0:
                valid_layout[sample] = False
                continue

            for constrained, rows, counts, cells, pool_map in (
                (
                    pools.constrained_qualities,
                    clues.by_quality,
                    q_cnt,
                    q_cells,
                    pools.quality,
                ),
                (
                    pools.constrained_categories,
                    clues.by_category,
                    c_cnt,
                    c_cells,
                    pools.category,
                ),
            ):
                for key in constrained:
                    row = rows[key]
                    count = (
                        None if row.count is None else max(0, row.count - counts[key])
                    )
                    if row.total_cells is not None:
                        target = max(0, row.total_cells - cells[key])
                    elif count:
                        target = remaining_cells
                    else:
                        continue
                    for item in pool_map[key].draw(
                        self._py_rng,
                        min(remaining_cells, target),
                        count,
                        exact_cells=row.total_cells is not None,
                    ):
                        _accumulate_item(
                            item,
                            q_val,
                            q_cnt,
                            q_cells,
                            c_val,
                            c_cnt,
                            c_cells,
                            sz_cnt,
                            sz_cells,
                            size_values,
                        )
                        unknown_value += item.value
                        remaining_cells -= item.occupied_cells

            for size in sorted(pools.constrained_sizes):
                row = clues.by_cell_size[size]
                count = None if row.count is None else max(0, row.count - sz_cnt[size])
                if row.total_cells is not None:
                    target = max(0, row.total_cells - sz_cells[size])
                elif count:
                    target = count * size
                else:
                    continue
                if target <= 0 or remaining_cells <= 0:
                    continue
                pool = pools.size.get(size)
                if pool is None:
                    continue
                for item in pool.draw(
                    self._py_rng,
                    min(remaining_cells, target),
                    count,
                    exact_cells=row.total_cells is not None,
                ):
                    _accumulate_item(
                        item,
                        q_val,
                        q_cnt,
                        q_cells,
                        c_val,
                        c_cnt,
                        c_cells,
                        sz_cnt,
                        sz_cells,
                        size_values,
                    )
                    unknown_value += item.value
                    remaining_cells -= item.occupied_cells

            remaining_count = None
            if clues.total_items is not None:
                remaining_count = max(0, clues.total_items - sum(q_cnt.values()))
            for item in pools.free.draw(self._py_rng, remaining_cells, remaining_count):
                _accumulate_item(
                    item,
                    q_val,
                    q_cnt,
                    q_cells,
                    c_val,
                    c_cnt,
                    c_cells,
                    sz_cnt,
                    sz_cells,
                    size_values,
                )
                unknown_value += item.value
                remaining_cells -= item.occupied_cells

            valid_budget[sample] = (
                remaining_cells == 0
                and (
                    clues.total_items is None
                    or sum(q_cnt.values()) == clues.total_items
                )
                and all(
                    (row.count is None or row.count == counts[key])
                    and (row.total_cells is None or row.total_cells == cells[key])
                    for rows, counts, cells in (
                        (clues.by_quality, q_cnt, q_cells),
                        (clues.by_category, c_cnt, c_cells),
                        (clues.by_cell_size, sz_cnt, sz_cells),
                    )
                    for key, row in rows.items()
                )
            )

            # A complete value partition already covers the revealed items;
            # adding the baseline again would double-count them.
            total_value = (
                sampled_known_value if complete_partition else known_value
            ) + unknown_value

            log_weight = 0.0
            for rows, values, keys, soft in (
                (clues.by_quality, q_val, quality_totals, soft_qualities),
                (clues.by_category, c_val, category_totals, soft_categories),
            ):
                for key in keys:
                    row = rows[key]
                    delta = row.total_value - values[key]
                    excess = max(0, abs(delta) - row.total_value_tolerance)
                    if complete_partition and key not in soft:
                        total_value += math.copysign(excess, delta)
                    else:
                        # A partial total is evidence about the items it covers,
                        # not an additive replacement for the whole box.
                        sigma = max(5000.0, 0.25 * row.total_value)
                        log_weight -= 0.5 * (excess / sigma) ** 2

            for q, row in clues.by_quality.items():
                if row.avg_value is not None and q_cnt[q] > 0:
                    sim_avg = q_val[q] / q_cnt[q]
                    sigma = max(5000.0, 0.25 * row.avg_value)
                    log_weight -= 0.5 * ((sim_avg - row.avg_value) / sigma) ** 2
            for cid, row in clues.by_category.items():
                if row.avg_value is not None and c_cnt[cid] > 0:
                    sim_avg = c_val[cid] / c_cnt[cid]
                    sigma = max(5000.0, 0.25 * row.avg_value)
                    log_weight -= 0.5 * ((sim_avg - row.avg_value) / sigma) ** 2
            for size, row in clues.by_cell_size.items():
                if row.avg_value is not None and size_values.get(size):
                    sim_avg = float(np.mean(size_values[size]))
                    sigma = max(3000.0, 0.30 * row.avg_value)
                    log_weight -= 0.5 * ((sim_avg - row.avg_value) / sigma) ** 2

            sim_raw[sample] = total_value
            sim_total[sample] = max(float(clues.ref_min or 0), total_value)
            if clues.ref_max is not None and clues.ref_max >= max(
                clues.ref_min or 0, known_min_sum
            ):
                # The in-game reference range only sums revealed board items.
                # When substantial board cells remain unrevealed and ref_max
                # sits near known_max_sum, treating it as a whole-box cap
                # crushes the unknown-cell contribution and collapses ESS.
                if (
                    known_max_sum > 0
                    and sim_unknown_cells[sample] > 10
                    and clues.ref_max <= known_max_sum * 1.25
                ):
                    ref_max_revealed_only_skipped = True
                else:
                    sigma = max(150_000.0, 0.08 * float(clues.ref_max))
                    excess = sim_total[sample] - float(clues.ref_max)
                    if excess > 0:
                        log_weight -= 0.5 * (excess / sigma) ** 2
                        ref_max_applied = True
            sim_known[sample] = known_value
            sim_unknown[sample] = max(0.0, sim_total[sample] - known_value)
            sim_weight[sample] = math.exp(max(LOG_WEIGHT_FLOOR, log_weight))

        if ref_max_applied:
            notes.append("已启用游戏参考上限软约束，抑制高于参考上限的估值尾部")
        elif ref_max_revealed_only_skipped:
            notes.append("游戏参考上限仅覆盖已揭示藏品（仍有大量未揭示格），未作为整盒总价上限")

        if not valid_layout.any():
            if use_combinations and groups:
                result = self._predict(state, n_sim, use_combinations=False)
                result.notes.append("盘面与小组线索未找到兼容样本，已回退至近似估计")
                return result
            if not drop_dashed:
                result = self._predict(
                    state, n_sim, use_combinations=False, drop_dashed=True
                )
                result.notes.append(
                    "所有采样均与盘面几何冲突，已忽略虚线线索格重新估计"
                )
                return result
            floor = max(float(clues.ref_min or 0.0), float(known_min_sum))
            sim_total[:] = floor
            sim_raw[:] = floor
            sim_known[:] = min(float(known_min_sum), floor)
            sim_unknown[:] = max(0.0, floor - float(known_min_sum))
            sim_weight[:] = 1.0
            valid_layout[:] = True
            notes.append("所有采样均与盘面冲突，已回退至保守下限估计")

        if valid_layout.any():
            sim_weight[~valid_layout] = 0
        feasible = valid_budget & valid_layout
        if feasible.any():
            sim_weight[~feasible] = 0
        elif clues.total_items is not None and clues.total_items > 0:
            # The ALL row is the most fragile table input (it is parsed without
            # its section context).  Retry without it rather than publish a
            # collapsed posterior; an explicit zero stays authoritative.
            relaxed = clues.model_copy(update={"total_items": None})
            relaxed_state = state.model_copy(update={"clues": relaxed})
            result = self._predict(
                relaxed_state,
                n_sim,
                use_combinations=use_combinations,
                drop_dashed=drop_dashed,
            )
            result.notes.append("件数线索与盘面/占格冲突，已忽略件数约束重新估计")
            return result
        else:
            notes.append("没有样本同时满足占格与件数线索，当前区间为近似估计")

        weight_sum = sim_weight.sum()
        if weight_sum <= 0:
            sim_weight = np.ones(n_sim) / n_sim
        else:
            sim_weight /= weight_sum
        ess = float(1.0 / np.sum(sim_weight**2))

        order = np.argsort(sim_total)
        sorted_total = sim_total[order]
        sorted_weight = sim_weight[order]
        cdf = np.cumsum(sorted_weight)

        def weighted_quantile(prob: float) -> float:
            index = int(np.searchsorted(cdf, prob))
            index = min(max(0, index), n_sim - 1)
            return float(sorted_total[index])

        expected_total = float(np.dot(sim_total, sim_weight))
        known_expected = float(np.dot(sim_known, sim_weight))
        unknown_expected = float(np.dot(sim_unknown, sim_weight))
        p10, p25, p50, p75, p90 = (
            weighted_quantile(0.10),
            weighted_quantile(0.25),
            weighted_quantile(0.50),
            weighted_quantile(0.75),
            weighted_quantile(0.90),
        )

        if clues.ref_min is not None and valid_layout.any():
            raw_order = np.argsort(sim_raw)
            raw_cdf = np.cumsum(sim_weight[raw_order])
            raw_index = int(np.searchsorted(raw_cdf, 0.10))
            raw_index = min(max(0, raw_index), n_sim - 1)
            raw_p10 = float(sim_raw[raw_order][raw_index])
            if raw_p10 < float(clues.ref_min):
                notes.append(
                    f"游戏整盒参考下限({clues.ref_min:,})高于后验 P10({raw_p10:,.0f})，"
                    "估值已按参考下限抬升，可能存在未识别的高价值藏品。"
                )

        hist_low, hist_high = weighted_quantile(0.02), weighted_quantile(0.98)
        if hist_high <= hist_low:
            hist_high = hist_low + 100000.0
        edges = np.linspace(hist_low, hist_high, 17)
        counts, _ = np.histogram(sim_total, bins=edges, weights=sim_weight)
        histogram = [
            HistogramBin(
                low=int(edges[i]),
                high=int(edges[i + 1]),
                prob=round(float(counts[i]), 4),
            )
            for i in range(len(counts))
        ]

        def round_50k(value: float) -> int:
            return max(0, int(round(value / 50000.0) * 50000))

        revealed_cells = sum(bi.cells for bi in board_items if bi.has_outline) + sum(
            1 for bi in board_items if not bi.has_outline
        )

        return PredictionResult(
            expected_total=round(expected_total, 0),
            median_total=round(p50, 0),
            p10=round(p10, 0),
            p25=round(p25, 0),
            p75=round(p75, 0),
            p90=round(p90, 0),
            known_expected=round(known_expected, 0),
            known_min=known_min_sum,
            known_max=known_max_sum,
            unknown_expected=round(unknown_expected, 0),
            estimated_total_cells=round(float(np.dot(sim_box, sim_weight)), 1),
            revealed_cells=revealed_cells,
            unknown_cells=round(float(np.dot(sim_unknown_cells, sim_weight)), 1),
            recommended_bid_safe=round_50k(p25 * 0.92),
            recommended_bid_fair=round_50k(p50 * 0.88),
            simulations=n_sim,
            effective_sample_size=round(ess, 1),
            item_estimates=item_estimates,
            histogram=histogram,
            notes=notes,
        )


def _item_supported(
    item: Collectible, groups: Dict[Tuple[str, int], SmallGroup]
) -> bool:
    for attr, key in (
        ("quality", item.quality),
        ("category_id", item.category_id),
        ("occupied_cells", item.occupied_cells),
    ):
        group = groups.get((attr, key))
        if group is not None and item.item_id not in group.support:
            return False
    return True
