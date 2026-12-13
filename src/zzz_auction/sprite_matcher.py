"""Sprite and category-icon matching with grouped vector indexes.

Startup work is paid once: 349 sprite crops are reduced to two 32x32
mean-subtracted, L2-normalised feature vectors and bucketed by their exact
non-rotatable footprint and quality.  A frame then only compares against the
small bucket that the board component already proved possible.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .board_grid import cell_box

SPRITE_SIZE = 32
SPRITE_INSET = 4
MIN_SPRITE_STD = 22.0
MIN_COLOR_SCORE = 0.76
MIN_GRAY_SCORE = 0.72
MIN_SCORE_MARGIN = 0.06

MIN_TEMPLATE_STD = 18.0
MIN_TEMPLATE_SCALE = 0.45
TEMPLATE_SCALE_STEP = 0.15
MIN_TEMPLATE_SCORE = 0.66
MIN_TEMPLATE_MARGIN = 0.08

MIN_ICON_STD = 12.0
MIN_ICON_SCORE = 0.65

# ``match_sprite_template`` walks only the records whose footprint (and quality)
# matches the patch.  Indexes are memoised per records sequence; the cache holds
# a strong reference so ``id(records)`` cannot be recycled while cached.
_TEMPLATE_INDEX_CACHE: "OrderedDict[int, tuple]" = OrderedDict()
_TEMPLATE_INDEX_CACHE_MAX = 4
_TEMPLATE_INDEX_LOCK = threading.Lock()

# Resized templates are reused across frames (a board keeps the same sprites
# for many seconds).  Bounded LRU so a long session cannot grow without limit.
_SCALED_TEMPLATE_CACHE: "OrderedDict[Tuple[int, float], np.ndarray]" = OrderedDict()
_SCALED_TEMPLATE_CACHE_MAX = 1024
_SCALED_TEMPLATE_LOCK = threading.Lock()


def _imread_unicode(path: Path, flags: int) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


SPRITE_MASK = np.ones((SPRITE_SIZE, SPRITE_SIZE), dtype=bool)
SPRITE_MASK[21:, 21:] = False
FEATURE_LEN = int(SPRITE_MASK.sum())


def _feature(patch_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean-subtracted, L2-normalised colour and gray vectors.

    The bottom-right 11x11 corner carries the quality badge in the
    encyclopedia art; masking it keeps the descriptor about the item itself.
    """
    small = cv2.resize(
        patch_bgr, (SPRITE_SIZE, SPRITE_SIZE), interpolation=cv2.INTER_AREA
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    color = small.astype(np.float32)[SPRITE_MASK].reshape(-1)
    color -= float(color.mean())
    gray = gray[SPRITE_MASK]
    gray -= float(gray.mean())
    color_norm = float(np.sqrt((color * color).sum()))
    gray_norm = float(np.sqrt((gray * gray).sum()))
    if color_norm <= 1e-6 or gray_norm <= 1e-6:
        return np.zeros(FEATURE_LEN * 3, np.float32), np.zeros(FEATURE_LEN, np.float32)
    return (
        (color / color_norm).astype(np.float32),
        (gray / gray_norm).astype(np.float32),
    )


@dataclass
class SpriteRecord:
    item_id: int
    category_id: int
    quality: int
    rows: int
    cols: int
    file: str
    img: np.ndarray
    vec: np.ndarray
    gvec: np.ndarray


class SpriteLibrary:
    """Grouped sprite feature index (footprint + quality -> score matrix)."""

    def __init__(self, sprites_dir: Path, index_path: Path) -> None:
        self.records: List[SpriteRecord] = []
        self._groups: Dict[
            Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, List[int]]
        ] = {}
        if not sprites_dir.is_dir() or not index_path.is_file():
            return
        try:
            raw = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for entry in raw if isinstance(raw, list) else []:
            try:
                record = self._load_record(entry, sprites_dir)
            except (KeyError, TypeError, ValueError):
                continue
            if record is not None:
                self.records.append(record)
        self.rebuild()

    def _load_record(self, entry: dict, sprites_dir: Path) -> Optional[SpriteRecord]:
        image = _imread_unicode(sprites_dir / entry["file"], cv2.IMREAD_COLOR)
        if image is None:
            return None
        if image.shape[0] < 24 or image.shape[1] < 24:
            return None
        image = image.copy()
        vec, gvec = _feature(image)
        if not np.any(vec):
            return None
        return SpriteRecord(
            item_id=int(entry["item_id"]),
            category_id=int(entry["category_id"]),
            quality=int(entry["quality"]),
            rows=int(entry["rows"]),
            cols=int(entry["cols"]),
            file=str(entry["file"]),
            img=image,
            vec=vec,
            gvec=gvec,
        )

    def rebuild(self) -> None:
        buckets: Dict[Tuple[int, int, int], List[int]] = {}
        for idx, record in enumerate(self.records):
            buckets.setdefault((record.rows, record.cols, record.quality), []).append(
                idx
            )
        self._groups = {}
        for key, indices in buckets.items():
            vecs = np.stack([self.records[i].vec for i in indices])
            gvecs = np.stack([self.records[i].gvec for i in indices])
            self._groups[key] = (vecs, gvecs, indices)

    def candidates(
        self, rows: int, cols: int, quality: Optional[int]
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        key = (rows, cols, quality)
        if quality is not None and key in self._groups:
            return self._groups[key]
        if quality is None:
            vecs, gvecs, indices = [], [], []
            for (r, c, _q), (bv, bg, bi) in self._groups.items():
                if r == rows and c == cols:
                    vecs.append(bv)
                    gvecs.append(bg)
                    indices.extend(bi)
            if indices:
                return np.concatenate(vecs), np.concatenate(gvecs), indices
        return (
            np.zeros((0, FEATURE_LEN * 3), np.float32),
            np.zeros((0, FEATURE_LEN), np.float32),
            [],
        )


class CategoryIcons:
    def __init__(self, templates: Dict[int, np.ndarray]) -> None:
        self.templates = templates

    def match(
        self, gray: np.ndarray, r0: int, c0: int, r1: int, c1: int
    ) -> Optional[int]:
        x0, _, x1, _ = cell_box(r0, c0)
        _, y0, _, y1 = cell_box(r1, c1)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        patch = gray[max(0, cy - 16) : cy + 16, max(0, cx - 16) : cx + 16]
        if patch.shape != (32, 32) or float(patch.std()) < MIN_ICON_STD:
            return None
        norm = cv2.normalize(patch, None, 0, 255, cv2.NORM_MINMAX)
        best_id, best_score = None, 0.0
        for category_id, template in self.templates.items():
            score = float(cv2.matchTemplate(norm, template, cv2.TM_CCOEFF_NORMED)[0, 0])
            if score > best_score:
                best_id, best_score = category_id, score
        return best_id if best_score > MIN_ICON_SCORE else None


def _crop(
    f720: np.ndarray, r0: int, c0: int, r1: int, c1: int, inset: int = SPRITE_INSET
) -> np.ndarray:
    x0, y0, _, _ = cell_box(r0, c0)
    _, _, x1, y1 = cell_box(r1, c1)
    return f720[y0 + inset : y1 - inset, x0 + inset : x1 - inset]


def match_sprite(
    f720: np.ndarray,
    library: SpriteLibrary,
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    quality: Optional[int],
) -> Optional[dict]:
    if not library.records:
        return None
    rows, cols = r1 - r0 + 1, c1 - c0 + 1
    vecs, gvecs, indices = library.candidates(rows, cols, quality)
    if not indices:
        return None
    patch = _crop(f720, r0, c0, r1, c1)
    if patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < MIN_SPRITE_STD:
        return None
    side = min(patch.shape[0], patch.shape[1])
    y0 = (patch.shape[0] - side) // 2
    x0 = (patch.shape[1] - side) // 2
    square = patch[y0 : y0 + side, x0 : x0 + side]
    vec, gvec = _feature(square)

    color_scores = vecs @ vec
    gray_scores = gvecs @ gvec
    order = np.argsort(color_scores)[::-1]
    best_pos = int(order[0])
    second = float(color_scores[order[1]]) if order.size > 1 else 0.0
    record = library.records[indices[best_pos]]
    if (
        float(color_scores[best_pos]) >= MIN_COLOR_SCORE
        and float(gray_scores[best_pos]) >= MIN_GRAY_SCORE
        and (float(color_scores[best_pos]) - second) >= MIN_SCORE_MARGIN
    ):
        return _record_dict(record)

    if rows * cols <= 1:
        return None
    return match_sprite_template(f720, library.records, r0, c0, r1, c1, quality)


def _record_dict(record: SpriteRecord) -> dict:
    return {
        "item_id": record.item_id,
        "category_id": record.category_id,
        "quality": record.quality,
        "rows": record.rows,
        "cols": record.cols,
        "score": 1.0,
    }


def _template_groups(
    records: Sequence[SpriteRecord],
) -> Tuple[
    Dict[Tuple[int, int], List[SpriteRecord]],
    Dict[Tuple[int, int, int], List[SpriteRecord]],
]:
    """Group records by footprint and (footprint, quality), memoised per sequence."""
    cache_key = id(records)
    with _TEMPLATE_INDEX_LOCK:
        cached = _TEMPLATE_INDEX_CACHE.get(cache_key)
        if cached is not None and cached[0] is records and cached[1] == len(records):
            _TEMPLATE_INDEX_CACHE.move_to_end(cache_key)
            return cached[2], cached[3]
    by_footprint: Dict[Tuple[int, int], List[SpriteRecord]] = {}
    by_full: Dict[Tuple[int, int, int], List[SpriteRecord]] = {}
    for record in records:
        by_footprint.setdefault((record.rows, record.cols), []).append(record)
        by_full.setdefault((record.rows, record.cols, record.quality), []).append(
            record
        )
    with _TEMPLATE_INDEX_LOCK:
        _TEMPLATE_INDEX_CACHE[cache_key] = (
            records,
            len(records),
            by_footprint,
            by_full,
        )
        _TEMPLATE_INDEX_CACHE.move_to_end(cache_key)
        while len(_TEMPLATE_INDEX_CACHE) > _TEMPLATE_INDEX_CACHE_MAX:
            _TEMPLATE_INDEX_CACHE.popitem(last=False)
    return by_footprint, by_full


def _scaled_template(record: SpriteRecord, scale: float) -> np.ndarray:
    """Resize a sprite once per (item, scale); cheap linear/area sampling."""
    key = (int(record.item_id), round(float(scale), 2))
    with _SCALED_TEMPLATE_LOCK:
        cached = _SCALED_TEMPLATE_CACHE.get(key)
        if cached is not None:
            _SCALED_TEMPLATE_CACHE.move_to_end(key)
            return cached
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    template = cv2.resize(
        record.img,
        None,
        fx=float(scale),
        fy=float(scale),
        interpolation=interpolation,
    )
    with _SCALED_TEMPLATE_LOCK:
        _SCALED_TEMPLATE_CACHE[key] = template
        _SCALED_TEMPLATE_CACHE.move_to_end(key)
        while len(_SCALED_TEMPLATE_CACHE) > _SCALED_TEMPLATE_CACHE_MAX:
            _SCALED_TEMPLATE_CACHE.popitem(last=False)
    return template


def clear_template_caches() -> None:
    """Drop memoised groupings and resized templates (tests / library reload)."""
    with _TEMPLATE_INDEX_LOCK:
        _TEMPLATE_INDEX_CACHE.clear()
    with _SCALED_TEMPLATE_LOCK:
        _SCALED_TEMPLATE_CACHE.clear()


def match_sprite_template(
    f720: np.ndarray,
    records: Sequence[SpriteRecord],
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    quality: Optional[int],
) -> Optional[dict]:
    rows, cols = r1 - r0 + 1, c1 - c0 + 1
    patch = _crop(f720, r0, c0, r1, c1, inset=0)
    if patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < MIN_TEMPLATE_STD:
        return None
    max_scale = min(patch.shape[0] / 64.0, patch.shape[1] / 64.0)
    if max_scale < MIN_TEMPLATE_SCALE:
        return None
    scales = np.arange(0.5, max_scale + 0.001, TEMPLATE_SCALE_STEP)
    if scales.size == 0:
        return None
    by_footprint, by_full = _template_groups(records)
    if quality is None:
        candidates = by_footprint.get((rows, cols), ())
    else:
        candidates = by_full.get((rows, cols, quality), ())
    best = None
    best_score, second = -1.0, -1.0
    for record in candidates:
        local_best = -1.0
        for scale in scales:
            template = _scaled_template(record, float(scale))
            if template.shape[0] > patch.shape[0] or template.shape[1] > patch.shape[1]:
                continue
            score = float(
                cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED).max()
            )
            local_best = max(local_best, score)
        if local_best > best_score:
            second = best_score
            best_score = local_best
            best = record
        elif local_best > second:
            second = local_best
    if best is None:
        return None
    if best_score < MIN_TEMPLATE_SCORE:
        return None
    if second > 0 and (best_score - second) < MIN_TEMPLATE_MARGIN:
        return None
    result = _record_dict(best)
    result["score"] = best_score
    return result
