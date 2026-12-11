"""Vectorised 12x10 board geometry, colour classification and components.

This module owns only the pixel side of the auction board: the canonical
1280x720 grid, the three orthogonal outline forms (solid grey/white, solid
quality colour, dashed quality anchor) and the connected-component pass that
turns a flat cell matrix into :class:`BoardItem` records.

Sprite recognition is injected through two callbacks (``_match_full_sprite``
and ``_match_category_icon``) so the heavy vector search can live in
``sprite_matcher`` while the component topology stays testable in isolation.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set, Tuple

import cv2
import numpy as np

from .models import BoardItem

REF_W = 1280
REF_H = 720
GRID_ROWS = 10
GRID_COLS = 12
GRID_XS = np.linspace(177.5, 718.5, GRID_COLS + 1)
GRID_YS = np.linspace(157.5, 609.5, GRID_ROWS + 1)

# Quality HSV prototypes used by the settlement grid classifier.
DEBRIEF_QUALITY_PROTOTYPES: Dict[int, Tuple[float, float, float]] = {
    1: (74.0, 96.0, 110.0),
    2: (110.0, 149.0, 160.0),
    3: (138.0, 132.0, 185.0),
    4: (22.0, 170.0, 180.0),
    5: (3.0, 215.0, 180.0),
}

DEBRIEF_VALID_SHAPES = {
    (1, 1),
    (1, 2),
    (2, 1),
    (2, 2),
    (2, 3),
    (3, 2),
    (3, 3),
    (3, 4),
    (4, 3),
}

SEAM_COLOR_GATE = 0.30
SEAM_VALUE_RATIO = 0.88
SEAM_MIN_FRACTION = 0.50
SEAM_MIN_ROWS = 6

# Multi-cell artwork searches only these legal non-rotatable footprints.
SPRITE_SHAPES: Tuple[Tuple[int, int], ...] = (
    (2, 2),
    (2, 3),
    (3, 2),
    (3, 3),
    (3, 4),
    (4, 3),
)


def outline_kind(
    has_outline: bool,
    quality: Optional[int],
    dashed: bool = False,
    border_saturation: float = 0.0,
    border_value: float = 0.0,
) -> str:
    """Classify form A (grey/white), form B (colour) or form C (dashed)."""
    if dashed or not has_outline:
        return "dashed"
    if quality is not None:
        return "colored"
    if float(border_saturation) < 35.0:
        return "white" if float(border_value) >= 140.0 else "grey"
    return "colored"


def _round(value: float) -> int:
    return int(round(float(value)))


def cell_box(r: int, c: int, inset: int = 0) -> Tuple[int, int, int, int]:
    """Pixel bounds of one cell, optionally shrunk by ``inset`` on each edge."""
    return (
        _round(GRID_XS[c]) + inset,
        _round(GRID_YS[r]) + inset,
        _round(GRID_XS[c + 1]) - inset,
        _round(GRID_YS[r + 1]) - inset,
    )


def block_box(r0: int, c0: int, r1: int, c1: int) -> Tuple[int, int, int, int]:
    return (
        _round(GRID_XS[c0]),
        _round(GRID_YS[r0]),
        _round(GRID_XS[c1 + 1]),
        _round(GRID_YS[r1 + 1]),
    )


def _pairwise_median(points: np.ndarray) -> Tuple[float, float, float]:
    h, s, v = np.median(points, axis=0)
    return float(h), float(s), float(v)


def classify_cell(hsv: np.ndarray, r: int, c: int) -> Tuple[str, Optional[int]]:
    """Classify one cell from its four corners (centre sprite is ignored)."""
    x0, y0, x1, y1 = cell_box(r, c, 5)
    patch = hsv[y0:y1, x0:x1]
    if patch.size == 0:
        return "empty", None
    corners = np.concatenate(
        (
            patch[:6, :6].reshape(-1, 3),
            patch[:6, -6:].reshape(-1, 3),
            patch[-6:, :6].reshape(-1, 3),
            patch[-6:, -6:].reshape(-1, 3),
        ),
        axis=0,
    )
    h, s, v = _pairwise_median(corners)
    if v < 42.0:
        return "empty", None
    if s < 35.0:
        return "grey", None
    if (h <= 14.0 or h >= 165.0) and s >= 110.0:
        return "q", 5
    if 15.0 <= h <= 36.0 and s >= 120.0:
        return "q", 4
    if 52.0 <= h <= 92.0 and s >= 65.0:
        return "q", 1
    if 95.0 <= h <= 124.0 and s >= 100.0:
        return "q", 2
    if 125.0 <= h <= 158.0 and s >= 95.0:
        return "q", 3
    return "grey", None


def dashed_edges(hsv: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> int:
    """Count outer edges whose brightness oscillates like a dash pattern."""
    x0, x1 = _round(GRID_XS[c0]), _round(GRID_XS[c1 + 1])
    y0, y1 = _round(GRID_YS[r0]), _round(GRID_YS[r1 + 1])
    profiles = (
        hsv[y0 + 1 : y0 + 4, x0 + 6 : x1 - 6, 2].max(axis=0),
        hsv[y1 - 3 : y1, x0 + 6 : x1 - 6, 2].max(axis=0),
        hsv[y0 + 6 : y1 - 6, x0 + 1 : x0 + 4, 2].max(axis=1),
        hsv[y0 + 6 : y1 - 6, x1 - 3 : x1, 2].max(axis=1),
    )
    stds = [float(arr.astype(np.float32).std()) for arr in profiles if arr.size > 4]
    if len(stds) < 3:
        return 0
    return sum(1 for value in stds if value > 18.5)


def is_dashed_single(hsv: np.ndarray, r: int, c: int) -> bool:
    return dashed_edges(hsv, r, c, r, c) >= 3


def is_dashed_block(hsv: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> bool:
    return dashed_edges(hsv, r0, c0, r1, c1) >= 3


def has_trench(
    hsv: np.ndarray,
    r1: int,
    c1: int,
    r2: int,
    c2: int,
    same_color: bool = True,
) -> bool:
    """Continuous dark seam test between two side-adjacent revealed cells."""
    if r1 == r2:
        sx = _round(GRID_XS[max(c1, c2)])
        y0, y1 = _round(GRID_YS[r1]) + 4, _round(GRID_YS[r1 + 1]) - 4
        band = hsv[y0:y1, sx - 2 : sx + 3, 2]
        if band.size == 0:
            return True
        profile = band.min(axis=1)
    else:
        sy = _round(GRID_YS[max(r1, r2)])
        x0, x1 = _round(GRID_XS[c1]) + 4, _round(GRID_XS[c1 + 1]) - 4
        band = hsv[sy - 2 : sy + 3, x0:x1, 2]
        if band.size == 0:
            return True
        profile = band.min(axis=0)
    threshold = 0.78 if same_color else 0.50
    return float((profile < 40).mean()) >= threshold


def quality_frame(hsv: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> bool:
    """All four outer edges are saturated enough to be a real quality frame."""
    x0, x1 = _round(GRID_XS[c0]), _round(GRID_XS[c1 + 1])
    y0, y1 = _round(GRID_YS[r0]), _round(GRID_YS[r1 + 1])
    strips = (
        hsv[y0 + 4 : y0 + 7, x0 + 6 : x1 - 6],
        hsv[y1 - 7 : y1 - 4, x0 + 6 : x1 - 6],
        hsv[y0 + 6 : y1 - 6, x0 + 4 : x0 + 7],
        hsv[y0 + 6 : y1 - 6, x1 - 7 : x1 - 4],
    )
    fractions: List[float] = []
    for strip in strips:
        if strip.size == 0:
            return False
        fractions.append(float(((strip[..., 1] > 75) & (strip[..., 2] > 35)).mean()))
    return min(fractions) >= 0.85


def _border_pixels(hsv: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
    x0, x1 = _round(GRID_XS[c0]), _round(GRID_XS[c1 + 1])
    y0, y1 = _round(GRID_YS[r0]), _round(GRID_YS[r1 + 1])
    return np.concatenate(
        (
            hsv[y0 + 1 : y0 + 5, x0 + 4 : x1 - 4].reshape(-1, 3),
            hsv[y1 - 5 : y1 - 1, x0 + 4 : x1 - 4].reshape(-1, 3),
            hsv[y0 + 4 : y1 - 4, x0 + 1 : x0 + 5].reshape(-1, 3),
            hsv[y0 + 4 : y1 - 4, x1 - 5 : x1 - 1].reshape(-1, 3),
        ),
        axis=0,
    )


def border_quality(
    hsv: np.ndarray,
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    cell_kind: List[List[Tuple[str, Optional[int]]]],
) -> Optional[int]:
    border = _border_pixels(hsv, r0, c0, r1, c1)
    if border.size == 0:
        return cell_kind[r0][c0][1]
    saturated = (border[:, 1] >= 75) & (border[:, 2] >= 60)
    if float(saturated.mean()) < 0.15:
        return None
    hue = float(np.median(border[saturated, 0]))
    if hue <= 14.0 or hue >= 165.0:
        return 5
    if 15.0 <= hue <= 36.0:
        return 4
    if 52.0 <= hue <= 92.0:
        return 1
    if 95.0 <= hue <= 124.0:
        return 2
    if 125.0 <= hue <= 158.0:
        return 3
    return cell_kind[r0][c0][1]


def border_stats(
    hsv: np.ndarray, r0: int, c0: int, r1: int, c1: int
) -> Tuple[float, float]:
    border = _border_pixels(hsv, r0, c0, r1, c1)
    if border.size == 0:
        return 0.0, 0.0
    return float(np.median(border[:, 1])), float(np.median(border[:, 2]))


# ---------------------------------------------------------------------------
# Settlement grid (debrief) helpers
# ---------------------------------------------------------------------------


def debrief_quality_gate(hsv_band: np.ndarray, quality: int) -> np.ndarray:
    prototype = DEBRIEF_QUALITY_PROTOTYPES.get(quality)
    plane = hsv_band[..., :3].astype(np.float32)
    if prototype is None or plane.size == 0:
        return np.zeros(plane.shape[:2], dtype=bool)
    ph, ps, pv = prototype
    dh = np.abs(plane[..., 0] - ph)
    dh = np.minimum(dh, 180.0 - dh) / 180.0
    ds = np.abs(plane[..., 1] - ps) / 255.0
    dv = np.abs(plane[..., 2] - pv) / 255.0
    distance = 2.0 * dh + 0.8 * ds + 0.4 * dv
    return (distance <= SEAM_COLOR_GATE) & (plane[..., 1] >= 55) & (plane[..., 2] >= 50)


def debrief_seam_fraction(
    hsv: np.ndarray,
    r1: int,
    c1: int,
    r2: int,
    c2: int,
    quality: int,
    cell_w: float,
    cell_h: float,
) -> Tuple[float, int]:
    height, width = hsv.shape[:2]
    if r1 == r2:
        boundary = int(round(max(c1, c2) * cell_w))
        y0 = int(round(r1 * cell_h)) + 3
        y1 = int(round((r1 + 1) * cell_h)) - 3
        line_a = hsv[y0:y1, boundary - 5 : boundary - 3]
        line_b = hsv[y0:y1, boundary + 3 : boundary + 6]
        mid = hsv[y0:y1, boundary - 1 : boundary + 2, 2]
        axis = 1
        ok = boundary - 5 >= 0 and boundary + 6 <= width
    else:
        boundary = int(round(max(r1, r2) * cell_h))
        x0 = int(round(c1 * cell_w)) + 3
        x1 = int(round((c1 + 1) * cell_w)) - 3
        line_a = hsv[boundary - 5 : boundary - 3, x0:x1]
        line_b = hsv[boundary + 3 : boundary + 6, x0:x1]
        mid = hsv[boundary - 1 : boundary + 2, x0:x1, 2]
        axis = 0
        ok = boundary - 5 >= 0 and boundary + 6 <= height
    if not ok or mid.size == 0 or line_a.size == 0 or line_b.size == 0:
        return 0.0, 0
    usable = debrief_quality_gate(line_a, quality).any(
        axis=axis
    ) & debrief_quality_gate(line_b, quality).any(axis=axis)
    usable_rows = int(usable.sum())
    if usable_rows == 0:
        return 0.0, 0
    v_a = np.full(usable.shape, np.nan)
    v_b = np.full(usable.shape, np.nan)
    med_axis = 1 if axis == 1 else 0
    sel_a = line_a[usable] if axis == 1 else line_a[:, usable]
    gate_a = (
        debrief_quality_gate(line_a, quality)[usable]
        if axis == 1
        else debrief_quality_gate(line_a, quality)[:, usable]
    )
    sel_b = line_b[usable] if axis == 1 else line_b[:, usable]
    gate_b = (
        debrief_quality_gate(line_b, quality)[usable]
        if axis == 1
        else debrief_quality_gate(line_b, quality)[:, usable]
    )
    v_a[usable] = np.nanmedian(np.where(gate_a, sel_a[..., 2], np.nan), axis=med_axis)
    v_b[usable] = np.nanmedian(np.where(gate_b, sel_b[..., 2], np.nan), axis=med_axis)
    v_mid = mid.min(axis=axis)
    seams = v_mid <= SEAM_VALUE_RATIO * np.maximum(v_a, v_b)
    return float((seams & usable).sum()) / usable_rows, usable_rows


def classify_debrief_cell(hsv_cell: np.ndarray) -> Optional[int]:
    if hsv_cell.size == 0:
        return None
    flat = hsv_cell.reshape(-1, 3)
    usable = flat[(flat[:, 1] >= 55) & (flat[:, 2] >= 50)]
    if usable.shape[0] < 12:
        return None
    h, s, v = (float(x) for x in np.median(usable, axis=0))
    if v < 45.0:
        return None
    best_quality = None
    best_distance = 1e9
    for quality, (ph, ps, pv) in DEBRIEF_QUALITY_PROTOTYPES.items():
        dh = abs(h - ph)
        dh = min(dh, 180.0 - dh) / 180.0
        ds = abs(s - ps) / 255.0
        dv = abs(v - pv) / 255.0
        distance = 2.0 * dh + 0.8 * ds + 0.4 * dv
        if distance < best_distance:
            best_distance = distance
            best_quality = quality
    return best_quality if best_distance <= 0.42 else None


def count_debrief_qualities(
    frame_bgr: np.ndarray,
    board_roi: Optional[Tuple[int, int, int, int]] = None,
    roi_config: Optional[dict] = None,
    to_720p=None,
) -> Dict[int, int]:
    """Best-effort per-quality item count on the settlement grid."""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return {}
    if board_roi is None:
        if roi_config is None:
            from .ocr_parsers import load_roi_config

            roi_config = load_roi_config()
        board_roi = tuple(roi_config["rois"]["debrief"]["board_grid"])
    x0, y0, x1, y1 = (int(v) for v in board_roi)
    if to_720p is None:
        h, w = frame_bgr.shape[:2]
        f720 = (
            frame_bgr
            if (w, h) == (REF_W, REF_H)
            else cv2.resize(
                frame_bgr,
                (REF_W, REF_H),
                interpolation=cv2.INTER_AREA if w > REF_W else cv2.INTER_LINEAR,
            )
        )
    else:
        f720 = to_720p(frame_bgr)
    x0, x1 = max(0, min(REF_W, x0)), max(0, min(REF_W, x1))
    y0, y1 = max(0, min(REF_H, y0)), max(0, min(REF_H, y1))
    if x1 - x0 < 120 or y1 - y0 < 100:
        return {}
    hsv = cv2.cvtColor(f720[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    cell_w, cell_h = width / GRID_COLS, height / GRID_ROWS

    labels: List[List[Optional[int]]] = [[None] * GRID_COLS for _ in range(GRID_ROWS)]
    for r in range(GRID_ROWS):
        py0, py1 = int(round(r * cell_h)), int(round((r + 1) * cell_h))
        for c in range(GRID_COLS):
            px0, px1 = int(round(c * cell_w)), int(round((c + 1) * cell_w))
            if px1 - px0 < 8 or py1 - py0 < 8:
                continue
            ring = np.concatenate(
                (
                    hsv[py0 + 4 : py0 + 7, px0 + 5 : px1 - 5].reshape(-1, 3),
                    hsv[py1 - 7 : py1 - 4, px0 + 5 : px1 - 5].reshape(-1, 3),
                    hsv[py0 + 5 : py1 - 5, px0 + 4 : px0 + 7].reshape(-1, 3),
                    hsv[py0 + 5 : py1 - 5, px1 - 7 : px1 - 4].reshape(-1, 3),
                ),
                axis=0,
            )
            labels[r][c] = classify_debrief_cell(ring)

    parent = list(range(GRID_ROWS * GRID_COLS))

    def find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def separated(r1: int, c1: int, r2: int, c2: int, quality: int) -> bool:
        fraction, usable = debrief_seam_fraction(
            hsv, r1, c1, r2, c2, quality, cell_w, cell_h
        )
        return usable >= SEAM_MIN_ROWS and fraction >= SEAM_MIN_FRACTION

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            quality = labels[r][c]
            if quality is None:
                continue
            idx = r * GRID_COLS + c
            if c + 1 < GRID_COLS and labels[r][c + 1] == quality:
                if not separated(r, c, r, c + 1, quality):
                    union(idx, idx + 1)
            if r + 1 < GRID_ROWS and labels[r + 1][c] == quality:
                if not separated(r, c, r + 1, c, quality):
                    union(idx, idx + GRID_COLS)

    components: Dict[int, List[Tuple[int, int, int]]] = {}
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            quality = labels[r][c]
            if quality is None:
                continue
            components.setdefault(find(r * GRID_COLS + c), []).append((r, c, quality))

    counts: Dict[int, int] = {}
    valid = 0
    ambiguous = 0
    for cells in components.values():
        quality = cells[0][2]
        rs = [cell[0] for cell in cells]
        cs = [cell[1] for cell in cells]
        rows = max(rs) - min(rs) + 1
        cols = max(cs) - min(cs) + 1
        if (rows, cols) not in DEBRIEF_VALID_SHAPES:
            ambiguous += 1
            continue
        missing = rows * cols - len(cells)
        if missing < 0 or missing > 2:
            ambiguous += 1
            continue
        counts[quality] = counts.get(quality, 0) + 1
        valid += 1
    if valid == 0:
        return {}
    if ambiguous > max(2, int(valid * 0.1)):
        return {}
    return counts


# ---------------------------------------------------------------------------
# Board parser mixin
# ---------------------------------------------------------------------------


class BoardGridMixin:
    """Board-only methods mixed into :class:`BoardVisionParser`.

    Keeping these methods on the parser preserves the public/patched method
    surface used by the regression suite while the pure helpers above stay
    independently testable.
    """

    def _classify_cell_color(
        self, hsv_720: np.ndarray, r: int, c: int
    ) -> Tuple[str, Optional[int]]:
        return classify_cell(hsv_720, r, c)

    def _is_dashed_single_cell(self, hsv_720: np.ndarray, r: int, c: int) -> bool:
        return is_dashed_single(hsv_720, r, c)

    def _is_dashed_border(
        self, hsv_720: np.ndarray, r0: int, c0: int, r1: int, c1: int
    ) -> bool:
        return is_dashed_block(hsv_720, r0, c0, r1, c1)

    def _has_separating_trench(
        self,
        hsv_720: np.ndarray,
        r1: int,
        c1: int,
        r2: int,
        c2: int,
        same_color: bool = True,
    ) -> bool:
        return has_trench(hsv_720, r1, c1, r2, c2, same_color=same_color)

    def _has_quality_frame(
        self, hsv_720: np.ndarray, r0: int, c0: int, r1: int, c1: int
    ) -> bool:
        return quality_frame(hsv_720, r0, c0, r1, c1)

    def _classify_item_border_quality(
        self,
        hsv_720: np.ndarray,
        r0: int,
        c0: int,
        r1: int,
        c1: int,
        cell_kind: List[List[Tuple[str, Optional[int]]]],
    ) -> Optional[int]:
        return border_quality(hsv_720, r0, c0, r1, c1, cell_kind)

    def _item_border_stats(
        self, hsv_720: np.ndarray, r0: int, c0: int, r1: int, c1: int
    ) -> Tuple[float, float]:
        return border_stats(hsv_720, r0, c0, r1, c1)

    def is_board_complete(self, frame_bgr: np.ndarray) -> bool:
        value = cv2.cvtColor(self._f720(frame_bgr), cv2.COLOR_BGR2HSV)[:, :, 2]
        left = float(np.median(value[165:600, 175:179]))
        right = float(np.median(value[165:600, 717:721]))
        top = float(np.median(value[155:159, 185:710]))
        bottom = float(np.median(value[608:612, 185:710]))
        if left > 38 or right > 38 or top > 38 or bottom > 38:
            return False
        bezel = float(np.median(value[165:600, 723:730]))
        return bezel >= 35 and (bezel - right) >= 22

    def _board_cache_read(self, f720: np.ndarray) -> Optional[List[BoardItem]]:
        signature = cv2.resize(
            cv2.cvtColor(f720[157:610, 177:719], cv2.COLOR_BGR2GRAY),
            (96, 72),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        cached = getattr(self, "_board_cache", None)
        if cached is not None:
            old, items = cached
            if old.shape == signature.shape:
                if float(np.abs(signature - old).mean()) < 0.6:
                    return [item.model_copy() for item in items]
        self._board_cache = (signature, [])
        return None

    def _board_cache_store(self, items: List[BoardItem]) -> None:
        cached = getattr(self, "_board_cache", None)
        if cached is not None:
            self._board_cache = (cached[0], [item.model_copy() for item in items])

    def parse_board(self, frame_bgr: np.ndarray) -> List[BoardItem]:
        f720 = self._f720(frame_bgr)
        cached = self._board_cache_read(f720)
        if cached is not None:
            return cached
        hsv = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)

        kinds: List[List[Tuple[str, Optional[int]]]] = [
            [("empty", None) for _ in range(GRID_COLS)] for _ in range(GRID_ROWS)
        ]
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                kinds[r][c] = self._classify_cell_color(hsv, r, c)

        dashed: Set[Tuple[int, int]] = set()
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                if kinds[r][c][0] != "empty" and self._is_dashed_single_cell(hsv, r, c):
                    dashed.add((r, c))

        parent: Dict[Tuple[int, int], Tuple[int, int]] = {
            (r, c): (r, c)
            for r in range(GRID_ROWS)
            for c in range(GRID_COLS)
            if kinds[r][c][0] != "empty"
        }

        def find(x: Tuple[int, int]) -> Tuple[int, int]:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for r, c in list(parent):
            if (r, c) in dashed:
                continue
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if nr >= GRID_ROWS or nc >= GRID_COLS:
                    continue
                if kinds[nr][nc][0] == "empty" or (nr, nc) in dashed:
                    continue
                if not self._has_separating_trench(
                    hsv, r, c, nr, nc, same_color=kinds[nr][nc] == kinds[r][c]
                ):
                    union((r, c), (nr, nc))

        # Geometric components repair a textured multi-cell sprite whose own
        # artwork produced fake trenches; only a confirmed sprite merges them.
        geo_parent: Dict[Tuple[int, int], Tuple[int, int]] = dict(parent)

        def geo_find(x: Tuple[int, int]) -> Tuple[int, int]:
            while geo_parent[x] != x:
                geo_parent[x] = geo_parent[geo_parent[x]]
                x = geo_parent[x]
            return x

        def geo_union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
            ra, rb = geo_find(a), geo_find(b)
            if ra != rb:
                geo_parent[ra] = rb

        for r, c in list(geo_parent):
            for dr, dc in ((0, 1), (1, 0)):
                neighbour = (r + dr, c + dc)
                if neighbour in geo_parent:
                    geo_union((r, c), neighbour)

        geo_groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for cell in geo_parent:
            geo_groups.setdefault(geo_find(cell), []).append(cell)
        for cells in geo_groups.values():
            if len(cells) < 2:
                continue
            gr0 = min(r for r, _ in cells)
            gr1 = max(r for r, _ in cells)
            gc0 = min(c for _, c in cells)
            gc1 = max(c for _, c in cells)
            if (gr1 - gr0 + 1) * (gc1 - gc0 + 1) > 12:
                continue
            if not self._has_quality_frame(hsv, gr0, gc0, gr1, gc1):
                continue
            quality = self._classify_item_border_quality(hsv, gr0, gc0, gr1, gc1, kinds)
            if self._match_full_sprite(f720, gr0, gc0, gr1, gc1, quality):
                first = cells[0]
                for cell in cells[1:]:
                    union(first, cell)

        texture = [[False] * GRID_COLS for _ in range(GRID_ROWS)]
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                if kinds[r][c][0] == "empty":
                    continue
                x0, x1 = _round(GRID_XS[c]) + 8, _round(GRID_XS[c + 1]) - 8
                y0, y1 = _round(GRID_YS[r]) + 8, _round(GRID_YS[r + 1]) - 8
                patch = gray[y0:y1, x0:x1]
                texture[r][c] = patch.size > 0 and float(patch.std()) >= 18.0

        for sr, sc in SPRITE_SHAPES:
            for r in range(GRID_ROWS - sr + 1):
                for c in range(GRID_COLS - sc + 1):
                    block = [
                        (rr, cc) for rr in range(r, r + sr) for cc in range(c, c + sc)
                    ]
                    if not all(kinds[rr][cc][0] != "empty" for rr, cc in block):
                        continue
                    if not any(texture[rr][cc] for rr, cc in block):
                        continue
                    if len({find(cell) for cell in block}) < 2:
                        continue
                    if not self._has_quality_frame(hsv, r, c, r + sr - 1, c + sc - 1):
                        continue
                    quality = self._classify_item_border_quality(
                        hsv, r, c, r + sr - 1, c + sc - 1, kinds
                    )
                    if self._match_full_sprite(
                        f720, r, c, r + sr - 1, c + sc - 1, quality
                    ):
                        for cell in block[1:]:
                            union(block[0], cell)

        groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for cell in parent:
            groups.setdefault(find(cell), []).append(cell)

        items: List[BoardItem] = []
        for cells in groups.values():
            r0 = min(r for r, _ in cells)
            r1 = max(r for r, _ in cells)
            c0 = min(c for _, c in cells)
            c1 = max(c for _, c in cells)
            rows, cols = r1 - r0 + 1, c1 - c0 + 1
            icon_r1, icon_c1 = r1, c1
            quality = self._classify_item_border_quality(hsv, r0, c0, r1, c1, kinds)
            border_sat, border_val = self._item_border_stats(hsv, r0, c0, r1, c1)

            is_dashed = rows == 1 and cols == 1 and (r0, c0) in dashed
            if not is_dashed and (rows > 1 or cols > 1):
                if self._is_dashed_border(hsv, r0, c0, r1, c1):
                    is_dashed = True
                    r1, c1 = r0, c0
                    rows = cols = 1
            has_outline = not is_dashed
            if is_dashed and quality is None:
                quality = kinds[r0][c0][1]

            category = self._match_category_icon(gray, r0, c0, icon_r1, icon_c1)
            is_full = False
            exact_id = None
            if has_outline and (category is None or rows * cols > 1):
                matched = self._match_full_sprite(f720, r0, c0, r1, c1, quality)
                if matched is not None:
                    is_full = True
                    exact_id = int(matched["item_id"])
                    category = int(matched["category_id"])
                    quality = int(matched["quality"])
            items.append(
                BoardItem(
                    r0=r0,
                    c0=c0,
                    r1=r1,
                    c1=c1,
                    has_outline=has_outline,
                    outline_kind=outline_kind(
                        has_outline,
                        quality,
                        dashed=is_dashed,
                        border_saturation=border_sat,
                        border_value=border_val,
                    ),
                    quality=quality,
                    category_id=category,
                    is_full_info=is_full,
                    exact_item_id=exact_id,
                )
            )

        items.sort(key=lambda item: (item.r0, item.c0))
        self._board_cache_store(items)
        return items
