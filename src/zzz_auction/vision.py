"""Screen-reading facade: OCR scheduling, board parsing and match tracking.

The implementation is split into single-purpose modules:

* :mod:`board_grid` owns the 12x10 HSV/connected-component board pass.
* :mod:`sprite_matcher` owns the 349-sprite index and vectorised matching.
* :mod:`ocr_parsers` owns text/ROI parsing and the settlement stabiliser.

This module keeps the historical import surface (``BoardVisionParser``,
``MatchStateTracker``, module-level parsers) and only schedules work: viewport
normalisation, OCR transport, dirty-region caching and state transitions.
All recognition remains read-only.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union, cast  # noqa: F401

import cv2
import numpy as np

try:  # Keep module importable in headless environments without RapidOCR.
    from rapidocr_onnxruntime import RapidOCR
except ImportError:  # pragma: no cover - depends on environment
    RapidOCR = None  # type: ignore[assignment]


def _require_rapidocr() -> Any:
    global RapidOCR
    if RapidOCR is None:
        try:
            from rapidocr_onnxruntime import RapidOCR as rapidocr_cls
        except ImportError as exc:
            raise RuntimeError(
                "rapidocr_onnxruntime 未安装，无法初始化 OCR；请安装依赖或仅使用无头测试"
            ) from exc
        RapidOCR = rapidocr_cls
    return RapidOCR


from .behavior import BehaviorAccountant
from .board_grid import (  # noqa: F401 - re-exported compatibility surface
    BoardGridMixin,
    GRID_YS,
    GRID_XS,
    REF_H,
    REF_W,
    _round,
    border_quality,
    border_stats,
    classify_cell,
    classify_debrief_cell as _classify_debrief_cell,
    count_debrief_qualities,
    debrief_quality_gate as _debrief_quality_gate,
    debrief_seam_fraction as _debrief_seam_fraction,
    has_trench,
    is_dashed_block,
    is_dashed_single,
    outline_kind,
    quality_frame,
)
from .characters import (
    CharacterProfile,
    get_character,
    load_characters,
    match_player_crops,
)
from .models import (  # noqa: F401 - legacy re-exports
    AggregateClues,
    BidRanking,
    BoardItem,
    CATEGORY_NAMES,
    ClueOffer,
    DebriefGroundTruth,
    FinalBidState,
    LABEL_TO_QUALITY,
    MatchState,
    NAME_TO_CATEGORY,
    PlayerSlot,
    QUALITY_LABELS,
    StatRow,
)
from .ocr_normalizer import has_chinese, normalize_clue_text
from .ocr_parsers import (  # noqa: F401 - public re-export surface
    DebriefStabilizer,
    _add_raw,
    _parse_int,
    apply_clue_text,
    display_tolerance as _display_tolerance,
    infer_venue_from_offers,
    load_roi_config,
    merge_stat as _merge_stat_impl,
    normalize_ocr_number as _normalize_ocr_number,
    parse_clue_structure,
    parse_debrief_texts,
    parse_final_bid_texts,
    parse_offer_text,
    parse_signed_value,
    parse_category as _parse_category,
    parse_quality as _parse_quality,
    parse_seconds as _parse_seconds,
    parse_shape as _parse_shape,
    parse_signed_value as _parse_signed_value,
    parse_value as _parse_value,
    parse_venue_text,
    _repair_missing_thousands,
)
from .parse_gate import (
    apply_to_state as apply_parse_gate,
    evaluate as evaluate_parse_gate_impl,
)

evaluate_parse_gate = evaluate_parse_gate_impl
from .paths import resource_root
from .sprite_matcher import (
    SpriteLibrary,
    _feature as _sprite_feature,
    _imread_unicode,
    match_sprite as _match_sprite,
    match_sprite_template as _match_sprite_template,
)
from .throttle_log import log_throttled
from .yolo_locator import ViewportTransform, YoloLocator

AVATAR_MIN_SCORE = {"confirm": 0.65, "left": 0.68}
AVATAR_WEAK_SCORE = 0.65


def _log_vision_failure(key: str, exc: BaseException, *, level: str = "WARN") -> None:
    """Log a hot-path vision failure with per-key rate limiting."""
    log_throttled(
        "VISION",
        f"vision.{key}",
        f"{key} 失败: {type(exc).__name__}: {exc}",
        level=level,
    )


DATA_DIR = resource_root() / "data"
DEFAULT_TEMPLATE_DIR = DATA_DIR / "templates"
DEFAULT_SPRITES_DIR = DATA_DIR / "sprites"
DEFAULT_SPRITES_INDEX = DATA_DIR / "sprites_index.json"
DEFAULT_ROI_CONFIG = DATA_DIR / "roi_config.json"

TEMPLATE_FILES: Dict[int, str] = {
    1: "cat_1_tactical.png",
    2: "cat_2_industrial.png",
    3: "cat_3_jewelry.png",
    4: "cat_4_media.png",
    5: "cat_5_collectible.png",
    6: "cat_6_apparel.png",
}

VENUE_WORDS: Dict[str, str] = {
    "大众": "dazhong",
    "新贵": "xingui",
    "富豪": "fuhao",
    "dazhong": "dazhong",
    "xingui": "xingui",
    "fuhao": "fuhao",
}

PHASE_WORDS: Tuple[str, ...] = (
    "线索购买",
    "公共线索",
    "线索拍卖",
    "抢拍阶段",
    "出价阶段",
    "匹配确认",
    "最终拍卖",
    "结算",
)


def _to_720p(frame_bgr: np.ndarray) -> np.ndarray:
    """Resize a 16:9 frame to the canonical 1280x720 coordinate system."""
    height, width = frame_bgr.shape[:2]
    if width == REF_W and height == REF_H:
        return frame_bgr
    interpolation = cv2.INTER_AREA if width > REF_W else cv2.INTER_LINEAR
    return cv2.resize(frame_bgr, (REF_W, REF_H), interpolation=interpolation)


def _crop_scaled(
    frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int
) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    sx, sy = width / REF_W, height / REF_H
    rx0, ry0 = max(0, int(round(x0 * sx))), max(0, int(round(y0 * sy)))
    rx1, ry1 = min(width, int(round(x1 * sx))), min(height, int(round(y1 * sy)))
    return frame_bgr[ry0:ry1, rx0:rx1]


class BoardVisionParser(BoardGridMixin):
    """Facade over viewport normalisation, OCR and the split board modules."""

    def __init__(
        self,
        template_dir: Path = DEFAULT_TEMPLATE_DIR,
        sprites_dir: Path = DEFAULT_SPRITES_DIR,
        sprites_index: Path = DEFAULT_SPRITES_INDEX,
        roi_config: Optional[Path] = DEFAULT_ROI_CONFIG,
    ) -> None:
        self.roi = (
            load_roi_config(roi_config) if roi_config is not None else load_roi_config()
        )
        try:
            self.characters: Dict[str, CharacterProfile] = load_characters()
        except Exception as exc:
            _log_vision_failure("parser.load_characters", exc)
            self.characters = {}
        try:
            threads = max(1, int(os.environ.get("ZZZ_OCR_THREADS", "4")))
        except ValueError as exc:
            _log_vision_failure("parser.ocr_threads_env", exc, level="DEBUG")
            threads = 4
        ocr_cls = _require_rapidocr()
        self.ocr = ocr_cls(intra_op_num_threads=threads, inter_op_num_threads=1)
        self.templates: Dict[int, np.ndarray] = {}
        for category_id, filename in TEMPLATE_FILES.items():
            path = template_dir / filename
            if path.exists():
                template = _imread_unicode(path, cv2.IMREAD_GRAYSCALE)
                if template is not None:
                    self.templates[category_id] = template
        self.sprite_lib = SpriteLibrary(sprites_dir, sprites_index)
        self.sprites: List[dict] = self.sprite_lib.records
        self._last_ref_patch: Optional[np.ndarray] = None
        self._last_ref_vals: Tuple[Optional[int], Optional[int]] = (None, None)
        self._final_static_cache: Dict[str, Tuple[Optional[str], List[int]]] = {}
        self._final_bid_cache: Dict[str, Tuple[np.ndarray, List[Optional[int]]]] = {}
        self._final_badge_cache: Dict[str, Tuple[np.ndarray, List[str]]] = {}
        self._debrief_stabilizer = DebriefStabilizer()
        self._patch_cache: Dict[str, Tuple[np.ndarray, object]] = {}
        self._card_timer_last: Dict[int, float] = {}
        self._card_timer_resets: Dict[int, int] = {}
        self._frame_det_calls = 0
        self._frame_nodet_calls = 0
        self._frame_ocr_ms = 0.0
        self._frame_ocr_started = 0.0
        self._last_frame_stats: Dict[str, float] = {}
        self.locator = YoloLocator()
        self.last_viewport: Optional[ViewportTransform] = None
        self.last_hud_probe: Dict[str, object] = {}
        self._hud_probe_cache: Dict[str, Dict[str, object]] = {}
        self._hud_context_token = 0
        self._vp_cache: Dict[Tuple[int, int], Optional[ViewportTransform]] = {}
        self._vp_ts: Dict[Tuple[int, int], float] = {}
        self._f720_src: Optional[np.ndarray] = None
        self._f720_out: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Viewport normalisation
    # ------------------------------------------------------------------
    def _viewport_for(self, frame_bgr: np.ndarray) -> Optional[ViewportTransform]:
        locator = getattr(self, "locator", None)
        if locator is None or not getattr(locator, "available", False):
            return None
        cache = getattr(self, "_vp_cache", None)
        if cache is None:
            cache = self._vp_cache = {}
            self._vp_ts = {}
        key = (int(frame_bgr.shape[0]), int(frame_bgr.shape[1]))
        now = time.time()
        if key in cache and now - self._vp_ts.get(key, 0.0) < 15.0:
            return cache[key]
        transform = locator.locate(frame_bgr)
        if transform is not None and not transform.meaningful:
            transform = None
        cache[key] = transform
        self._vp_ts[key] = now
        return transform

    def _f720(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return the 720p working frame, cropping the detected viewport."""
        cached_src = getattr(self, "_f720_src", None)
        cached_out = getattr(self, "_f720_out", None)
        if frame_bgr is cached_src and cached_out is not None:
            return cached_out
        out: Optional[np.ndarray] = None
        if frame_bgr.shape[0] == REF_H and frame_bgr.shape[1] == REF_W:
            self.last_viewport = ViewportTransform.identity()
            out = frame_bgr
        else:
            transform = self._viewport_for(frame_bgr)
            self.last_viewport = transform
            if transform is not None:
                out = transform.crop(frame_bgr)
        if out is None:
            out = _to_720p(frame_bgr)
        self._f720_src = frame_bgr
        self._f720_out = out
        return out

    @staticmethod
    def _is_standard_16_9_viewport(
        transform: Optional[ViewportTransform], frame_bgr: np.ndarray
    ) -> bool:
        """True for a plain full-frame 16:9 resize, where the 720p ROIs apply."""
        if transform is None:
            return False
        height, width = frame_bgr.shape[:2]
        if height <= 0 or width <= 0:
            return False
        if abs(width / float(height) - 16.0 / 9.0) > 0.02:
            return False
        if abs(float(transform.sx) - float(transform.sy)) > 0.02:
            return False
        return (
            abs(float(transform.x0)) <= 2.0
            and abs(float(transform.y0)) <= 2.0
            and abs(float(transform.x1) - width) <= 2.0
            and abs(float(transform.y1) - height) <= 2.0
        )

    # A HUD probe may only be reused for a very short window: the header band
    # carries the round digit, the sunk cost and the reference range, all of
    # which can change while the surrounding board looks identical.
    HUD_PROBE_TTL_SEC = 0.35

    @staticmethod
    def _clamp_roi(
        roi: Optional[Tuple[int, int, int, int]], width: int, height: int
    ) -> Optional[Tuple[int, int, int, int]]:
        if roi is None:
            return None
        x0, y0, x1, y1 = roi
        x0 = max(0, min(width, int(x0)))
        x1 = max(0, min(width, int(x1)))
        y0 = max(0, min(height, int(y0)))
        y1 = max(0, min(height, int(y1)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        return (x0, y0, x1, y1)

    @classmethod
    def _roi_pixels(
        cls, crop: np.ndarray, roi: Optional[Tuple[int, int, int, int]]
    ) -> Optional[np.ndarray]:
        if roi is None:
            return None
        height, width = crop.shape[:2]
        clamped = cls._clamp_roi(roi, width, height)
        if clamped is None:
            return None
        x0, y0, x1, y1 = clamped
        return crop[y0:y1, x0:x1].copy()

    @staticmethod
    def _char_roi(
        text: str, box: Iterable[Iterable[float]], index: int
    ) -> Optional[Tuple[int, int, int, int]]:
        """Axis-aligned rect of one character inside an OCR token box."""
        points = list(box)
        if not points or not text:
            return None
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None
        char_w = (x1 - x0) / max(1, len(text))
        pad = max(1.0, char_w * 0.15)
        return (
            int(x0 + index * char_w - pad),
            int(y0),
            int(x0 + (index + 1) * char_w + pad),
            int(y1),
        )

    @staticmethod
    def _token_roi(
        box: Iterable[Iterable[float]],
    ) -> Optional[Tuple[int, int, int, int]]:
        points = list(box)
        if not points:
            return None
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))

    def _hud_rois_match(self, entry: Dict[str, object], crop: np.ndarray) -> bool:
        """True when every cached changing ROI is still pixel-identical."""
        checked = False
        for roi_key, px_key in (("round_roi", "round_px"), ("sunk_roi", "sunk_px")):
            roi = cast(Optional[Tuple[int, int, int, int]], entry.get(roi_key))
            stored = entry.get(px_key)
            if roi is None or not isinstance(stored, np.ndarray):
                continue
            current = self._roi_pixels(crop, roi)
            if current is None or current.shape != stored.shape:
                return False
            if not np.array_equal(current, stored):
                return False
            checked = True
        return checked

    def invalidate_hud_cache(self) -> None:
        """Drop cached HUD probes when a new match context starts."""
        self._hud_probe_cache.clear()
        self.last_hud_probe = {}
        self._hud_context_token = int(getattr(self, "_hud_context_token", 0)) + 1

    def _probe_hud_source(self, frame_bgr: np.ndarray) -> Dict[str, object]:
        """OCR the source-space header band for reflowed phone HUDs."""
        transform = self.last_viewport
        probe: Dict[str, object] = {}
        if transform is None or not transform.meaningful:
            return probe
        if self._is_standard_16_9_viewport(transform, frame_bgr):
            # A full-frame 16:9 resize already maps the HUD into the 720p ROIs.
            self.last_hud_probe = {}
            return probe
        height, width = frame_bgr.shape[:2]
        bx0 = transform.x0 + 177.5 * transform.sx
        by0 = transform.y0 + 157.5 * transform.sy
        bx1 = transform.x0 + 718.5 * transform.sx
        band_x0 = max(0, int(bx0 - 90 * transform.sx))
        band_x1 = min(width, int(bx1 + 900 * transform.sx))
        band_y0 = max(0, int(by0 - 360 * transform.sy))
        band_y1 = min(height, int(by0 + 40 * transform.sy))
        if band_x1 - band_x0 < 40 or band_y1 - band_y0 < 20:
            return probe
        crop = frame_bgr[band_y0:band_y1, band_x0:band_x1]
        longest = max(crop.shape[:2])
        if longest > 1600:
            scale = 1600.0 / longest
            crop = cv2.resize(
                crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        now = time.monotonic()
        # Context (resolution + viewport rect + match generation) keeps a probe
        # from surviving into a different match even on the same monitor.
        context = (
            int(height),
            int(width),
            band_x0,
            band_y0,
            band_x1,
            band_y1,
            int(getattr(self, "_hud_context_token", 0)),
        )
        entry = self._hud_probe_cache.get("band")
        if entry is not None:
            age = now - float(cast(float, entry.get("t", 0.0)))
            if (
                age <= self.HUD_PROBE_TTL_SEC
                and entry.get("context") == context
                and self._hud_rois_match(entry, crop)
            ):
                cached = dict(cast(Dict[str, object], entry.get("probe") or {}))
                self.last_hud_probe = cached
                return cached
            # Expired, foreign-context, or changed-digit entries are discarded.
            self._hud_probe_cache.pop("band", None)

        t0 = time.perf_counter()
        self._frame_det_calls += 1
        ocr_ok = True
        try:
            result, _ = self.ocr(crop)
        except Exception as exc:
            _log_vision_failure("probe_hud_source.ocr", exc)
            result = None
            ocr_ok = False
        self._frame_ocr_ms += (time.perf_counter() - t0) * 1000.0
        lines: List[Tuple[float, float, str]] = []
        tokens: List[Tuple[str, object]] = []
        for box, text, score in result or []:
            if score < 0.5:
                continue
            text = str(text).strip()
            if not text:
                continue
            if has_chinese(text):
                text, _ = normalize_clue_text(text)
            cx = (min(p[0] for p in box) + max(p[0] for p in box)) / 2
            cy = (min(p[1] for p in box) + max(p[1] for p in box)) / 2
            lines.append((cy, cx, text))
            tokens.append((text, box))
        text = " ".join(line for _, _, line in sorted(lines))
        if not text:
            self.last_hud_probe = probe
            return probe
        probe["text"] = text
        match_round = re.search(r"第(\d)回合", text)
        if match_round:
            probe["round_num"] = int(match_round.group(1))
        elif "最终拍卖" in text:
            probe["round_num"] = 5
        for word in PHASE_WORDS:
            if word in text:
                probe["phase"] = word
                if word == "最终拍卖":
                    probe["round_num"] = 5
                break
        ref = re.search(r"(\d[\d,\.]{4,})\s*[~～\-]\s*(\d[\d,\.]{4,})", text)
        if ref:
            low, high = _parse_int(ref.group(1)), _parse_int(ref.group(2))
            if low and high and high > low:
                probe["ref_min"], probe["ref_max"] = low, high
        sunk = re.search(r"本局投入[^\d]{0,8}(\d[\d,\.]{2,})", text)
        if sunk:
            value = _parse_int(sunk.group(1))
            if value is not None:
                probe["sunk_cost"] = value
        self.last_hud_probe = probe
        if not ocr_ok:
            return probe

        round_roi: Optional[Tuple[int, int, int, int]] = None
        sunk_roi: Optional[Tuple[int, int, int, int]] = None
        sunk_value = probe.get("sunk_cost")
        for token_text, box in tokens:
            if round_roi is None and re.search(r"第\d回合", token_text):
                round_roi = self._char_roi(token_text, box, 2)
            elif round_roi is None and "最终拍卖" in token_text:
                round_roi = self._token_roi(box)
            if sunk_roi is None and sunk_value is not None:
                if _parse_int(token_text) == int(sunk_value):
                    sunk_roi = self._token_roi(box)
        # Only cache when every changing field we parsed has a comparable ROI;
        # otherwise the next frame could replay a stale round or sunk cost.
        if probe.get("round_num") is not None and round_roi is None:
            return probe
        if sunk_value is not None and sunk_roi is None:
            return probe
        round_px = self._roi_pixels(crop, round_roi)
        sunk_px = self._roi_pixels(crop, sunk_roi)
        if (round_roi is not None and round_px is None) or (
            sunk_roi is not None and sunk_px is None
        ):
            return probe
        if round_roi is None and sunk_roi is None:
            return probe
        self._hud_probe_cache["band"] = {
            "t": now,
            "context": context,
            "round_roi": round_roi,
            "sunk_roi": sunk_roi,
            "round_px": round_px,
            "sunk_px": sunk_px,
            "probe": dict(probe),
        }
        return probe

    # ------------------------------------------------------------------
    # Frame accounting and dirty-region cache
    # ------------------------------------------------------------------
    def begin_frame(self) -> None:
        self._frame_det_calls = 0
        self._frame_nodet_calls = 0
        self._frame_ocr_ms = 0.0
        self._frame_ocr_started = time.perf_counter()

    def frame_stats(self) -> Dict[str, float]:
        self._last_frame_stats = {
            "det_calls": int(self._frame_det_calls),
            "nodet_calls": int(self._frame_nodet_calls),
            "ocr_ms": round(float(self._frame_ocr_ms), 1),
            "frame_ocr_ms": round(
                (time.perf_counter() - self._frame_ocr_started) * 1000.0, 1
            )
            if self._frame_ocr_started
            else 0.0,
        }
        return dict(self._last_frame_stats)

    def reset_parser_caches(self) -> None:
        self._last_ref_patch = None
        self._last_ref_vals = (None, None)
        self._final_static_cache.clear()
        self._final_bid_cache.clear()
        self._final_badge_cache.clear()
        self._patch_cache.clear()
        self.invalidate_hud_cache()
        self._debrief_stabilizer.reset()
        self._board_cache = None

    def _patch_vector(
        self, frame_bgr: np.ndarray, roi: Tuple[int, int, int, int]
    ) -> np.ndarray:
        f720 = self._f720(frame_bgr)
        x0, y0, x1, y1 = roi
        crop = f720[max(0, y0) : min(REF_H, y1), max(0, x0) : min(REF_W, x1)]
        if crop.size == 0:
            return np.zeros((1, 1), dtype=np.float32)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (48, 24), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )

    def _cached_patch(
        self,
        key: str,
        frame_bgr: np.ndarray,
        roi: Tuple[int, int, int, int],
        tol: float = 1.5,
    ) -> Tuple[bool, object]:
        patch = self._patch_vector(frame_bgr, roi)
        cached = self._patch_cache.get(key)
        if cached is not None:
            old, value = cached
            if old.shape == patch.shape and float(np.abs(patch - old).mean()) < tol:
                return True, value
        self._patch_cache[key] = (patch, None)
        return False, None

    def _store_patch(self, key: str, value: object) -> None:
        cached = self._patch_cache.get(key)
        if cached is not None:
            self._patch_cache[key] = (cached[0], value)

    # ------------------------------------------------------------------
    # OCR transport
    # ------------------------------------------------------------------
    def _ocr_roi(self, frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int):
        f720 = self._f720(frame_bgr)
        crop = f720[max(0, y0) : min(REF_H, y1), max(0, x0) : min(REF_W, x1)]
        t0 = time.perf_counter()
        self._frame_det_calls += 1
        result, _ = self.ocr(crop)
        self._frame_ocr_ms += (time.perf_counter() - t0) * 1000.0
        if not result:
            return []
        entries = []
        for box, text, score in result:
            if score < 0.55:
                continue
            bx = x0 + (min(p[0] for p in box) + max(p[0] for p in box)) * 0.5
            by = y0 + (min(p[1] for p in box) + max(p[1] for p in box)) * 0.5
            text = str(text).strip()
            if has_chinese(text):
                text, _ = normalize_clue_text(text)
            entries.append((bx, by, text, float(score)))
        return entries

    def _ocr_text(self, frame_bgr: np.ndarray, roi: Tuple[int, int, int, int]) -> str:
        entries = self._ocr_roi(frame_bgr, *roi)
        entries.sort(key=lambda entry: (round(entry[1] / 12), entry[0]))
        return " ".join(entry[2] for entry in entries)

    def _ocr_text_nodet(
        self, frame_bgr: np.ndarray, roi: Tuple[int, int, int, int], scale: float = 1.0
    ) -> str:
        f720 = self._f720(frame_bgr)
        x0, y0, x1, y1 = roi
        crop = f720[max(0, y0) : min(REF_H, y1), max(0, x0) : min(REF_W, x1)]
        if crop.size == 0:
            return ""
        if scale and abs(scale - 1.0) > 1e-3:
            crop = cv2.resize(
                crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
        t0 = time.perf_counter()
        self._frame_nodet_calls += 1
        result, _ = self.ocr(crop, use_det=False, use_cls=False, use_rec=True)
        self._frame_ocr_ms += (time.perf_counter() - t0) * 1000.0
        if not result:
            return ""
        return " ".join(
            str(item[0]) for item in result if isinstance(item, (list, tuple)) and item
        ).strip()

    def _ocr_text_cached(
        self,
        key: str,
        frame_bgr: np.ndarray,
        roi: Tuple[int, int, int, int],
        allow_det_fallback: bool = True,
        tol: float = 1.5,
        scale: float = 1.0,
    ) -> str:
        hit, value = self._cached_patch(key, frame_bgr, roi, tol=tol)
        if hit and isinstance(value, str):
            return value
        text = self._ocr_text_nodet(frame_bgr, roi, scale=scale)
        if not text.strip() and allow_det_fallback:
            text = self._ocr_text(frame_bgr, roi)
        self._store_patch(key, text)
        return text

    def _line_bands(
        self,
        gray: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        min_pixels: int = 6,
        min_height: int = 9,
        max_height: int = 42,
        thresh: int = 105,
    ) -> List[Tuple[int, int, int]]:
        sub = gray[max(0, y0) : min(REF_H, y1), max(0, x0) : min(REF_W, x1)]
        if sub.size == 0:
            return []
        mask = (sub > thresh).sum(axis=1) >= min_pixels
        bands: List[Tuple[int, int, int]] = []
        start = None
        for i, on in enumerate(mask):
            if on and start is None:
                start = i
            elif not on and start is not None:
                if min_height <= i - start <= max_height:
                    bands.append((y0 + start, y0 + i, x0))
                start = None
        if start is not None:
            if min_height <= len(mask) - start <= max_height:
                bands.append((y0 + start, y0 + len(mask), x0))
        return bands

    def _ocr_debrief_pnls(
        self, frame_bgr: np.ndarray, roi: Tuple[int, int, int, int]
    ) -> List[str]:
        x0, y0, x1, y1 = roi
        width = max(1, (x1 - x0) // 3)
        labels: List[str] = []
        amounts: List[str] = []
        for index in range(3):
            cx0 = x0 + index * width
            cx1 = x1 if index == 2 else cx0 + width
            label = self._ocr_text_nodet(frame_bgr, (cx0, y0 + 55, cx1, y0 + 80))
            amount = self._ocr_text_nodet(
                frame_bgr, (cx0, y0 + 78, cx1, y0 + 105), scale=1.5
            )
            match = re.search(r"([1-4])\s*P", label.upper())
            labels.append(f"{match.group(1)}P" if match else "")
            amounts.append(amount.strip())
        used = {label for label in labels if label}
        missing = [f"{seat}P" for seat in range(1, 5) if f"{seat}P" not in used]
        for index, label in enumerate(labels):
            if not label and missing:
                labels[index] = missing.pop(0)
        return [
            f"{label} {amount}".strip()
            for label, amount in zip(labels, amounts)
            if label and amount
        ]

    def _ocr_log_entries(
        self, frame_bgr: np.ndarray, roi: Tuple[int, int, int, int], key: str
    ) -> List[Tuple[float, float, str, float]]:
        hit, value = self._cached_patch(key, frame_bgr, roi, tol=1.5)
        if hit and isinstance(value, list):
            return value
        f720 = self._f720(frame_bgr)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)
        x0, y0, x1, y1 = roi
        bands = self._line_bands(gray, x0 + 4, y0 + 2, x1 - 4, y1 - 2)
        band_x0, band_x1 = x0 + 4, x1 - 4
        if not bands and (x1 - x0) > 350:
            # Wide clue_log panels include bright metallic borders/tabs that
            # saturate the 105 threshold; re-scan the inner text area at 145.
            band_x0, band_x1 = x0 + 18, x1 - 18
            bands = self._line_bands(
                gray,
                band_x0,
                min(y1 - 8, y0 + 48),
                band_x1,
                y1 - 8,
                thresh=145,
            )
        entries: List[Tuple[float, float, str, float]] = []
        for by0, by1, _ in bands:
            band = gray[max(0, by0 - 2) : by1 + 2, band_x0:band_x1]
            cols = np.where((band > 160).sum(axis=0) >= 2)[0]
            if cols.size:
                left = max(band_x0, band_x0 + int(cols.min()) - 6)
                right = min(band_x1, band_x0 + int(cols.max()) + 8)
            else:
                left, right = band_x0, band_x1
            text = self._ocr_text_nodet(
                frame_bgr, (left, by0 - 2, right, by1 + 2), scale=0.8
            )
            if text.strip():
                entries.append((float(left), (by0 + by1) * 0.5, text.strip(), 1.0))
        if not entries:
            full_text = self._ocr_text_cached(
                f"{key}.full", frame_bgr, roi, allow_det_fallback=True
            )
            if full_text.strip():
                entries.append((float(x0), float(y0), full_text.strip(), 1.0))
        self._store_patch(key, entries)
        return entries

    # ------------------------------------------------------------------
    # Settlement
    # ------------------------------------------------------------------
    def reset_debrief_stability(self) -> None:
        self._debrief_stabilizer.reset()

    def parse_debrief_ground_truth(
        self, frame_bgr: np.ndarray, expected_total: Optional[int] = None
    ) -> Optional[DebriefGroundTruth]:
        try:
            debrief = self.roi["rois"]["debrief"]
            banner = tuple(debrief["title_banner"])
            title = self._ocr_text_cached(
                "debrief.title",
                frame_bgr,
                (banner[0], banner[1], max(banner[2], 900), banner[1] + 50),
                allow_det_fallback=False,
            )
            winner_name = self._ocr_text_cached(
                "debrief.winner",
                frame_bgr,
                tuple(debrief["winner_name"]),
                allow_det_fallback=False,
            )

            def amount(key: str) -> str:
                roi = tuple(debrief[key])
                value_roi = (roi[0], roi[1] + 27, roi[2], roi[3])
                text = self._ocr_text_cached(
                    f"debrief.{key}",
                    frame_bgr,
                    value_roi,
                    allow_det_fallback=False,
                    scale=1.5,
                )
                if (_parse_value(text) or 0) < 1000:
                    full = self._ocr_text_cached(
                        f"debrief.{key}.full",
                        frame_bgr,
                        roi,
                        allow_det_fallback=True,
                        scale=2.0,
                    )
                    if (_parse_value(full) or 0) > (_parse_value(text) or 0):
                        return full
                return text

            box_text = amount("box_value")
            cost_text = amount("winner_cost")
            profit_text = ""
            if "winner_profit" in debrief:
                p_roi = tuple(debrief["winner_profit"])
                profit_text = self._ocr_text_cached(
                    f"debrief.winner_profit.full.{int(frame_bgr.mean() * 1000)}",
                    frame_bgr,
                    p_roi,
                    allow_det_fallback=True,
                    scale=2.0,
                )
            other_texts = self._ocr_debrief_pnls(
                frame_bgr, tuple(debrief["other_players_pnl"])
            )
            counts = count_debrief_qualities(
                frame_bgr,
                tuple(debrief.get("board_grid", (590, 193, 1003, 537))),
                roi_config=self.roi,
                to_720p=self._f720,
            )
            confidence = ""
            if counts and expected_total is not None and expected_total > 0:
                delta = abs(sum(counts.values()) - int(expected_total))
                confidence = (
                    "low" if delta > max(1, int(expected_total * 0.1)) else "high"
                )
            parsed = parse_debrief_texts(
                title,
                winner_name,
                box_text,
                cost_text,
                profit_text,
                other_texts,
                quality_counts=counts,
                quality_counts_confidence=confidence,
            )
            return self._debrief_stabilizer.update(
                parsed, expected_total=expected_total
            )
        except Exception as exc:
            _log_vision_failure("parser.debrief_ground_truth", exc)
            return None

    # ------------------------------------------------------------------
    # Venue and roster
    # ------------------------------------------------------------------
    def parse_venue(self, frame_bgr: np.ndarray) -> Optional[str]:
        roi = tuple(self.roi["rois"]["match_confirm"]["venue_pill"])
        venue = parse_venue_text(self._ocr_text_cached("venue.pill", frame_bgr, roi))
        if venue:
            return venue
        text = self._ocr_text_cached(
            "venue.header", frame_bgr, tuple(self.roi["rois"]["header"]["full_bar"])
        )
        return parse_venue_text(text)

    def parse_p1_trait_badge(self, frame_bgr: np.ndarray) -> str:
        """OCR the auxiliary 1P character/trait badge under the avatar rail.

        This is a fallback signal only: the badge region is often empty on live
        keyframes, in which case an empty string is returned and normal avatar
        matching remains authoritative.
        """
        roi = (self.roi.get("rois", {}).get("left_players", {}) or {}).get(
            "p1_trait_badge"
        )
        if not roi:
            return ""
        text = self._ocr_text_cached(
            "p1.trait_badge",
            frame_bgr,
            tuple(int(v) for v in roi),
            allow_det_fallback=False,
            scale=2.0,
        )
        return re.sub(r"\s+", " ", str(text or "")).strip()

    @staticmethod
    def _normalize_badge_token(value: object) -> str:
        return re.sub(r"[\s·•\-_/|:：,，.。]+", "", str(value or "")).lower()

    def _resolve_trait_badge_character(
        self,
        text: str,
        allowed_slugs: Optional[Iterable[str]] = None,
    ) -> Optional[CharacterProfile]:
        """Resolve badge text against known character names/skills/factions."""
        cleaned = self._normalize_badge_token(text)
        if len(cleaned) < 2:
            return None
        allowed = set(allowed_slugs) if allowed_slugs is not None else None
        best_score = 0
        best_profile: Optional[CharacterProfile] = None
        ambiguous = False
        for slug, profile in self.characters.items():
            if allowed is not None and slug not in allowed:
                continue
            tokens = (
                profile.name,
                profile.short_name,
                profile.skill_name,
                profile.faction,
                profile.archetype,
            )
            score = 0
            for token in tokens:
                norm = self._normalize_badge_token(token)
                if len(norm) >= 2 and norm in cleaned:
                    score = max(score, len(norm))
            if score <= 0:
                continue
            if score > best_score:
                best_score = score
                best_profile = profile
                ambiguous = False
            elif score == best_score:
                ambiguous = True
        if best_profile is None or ambiguous:
            return None
        return best_profile

    def _fill_slot_from_trait_badge(
        self,
        slot: PlayerSlot,
        badge: str,
        allowed_slugs: Optional[Iterable[str]] = None,
    ) -> Optional[CharacterProfile]:
        """Fill an unresolved seat from badge text without overriding a hit."""
        if slot.character_slug:
            return None
        badge = str(badge or "").strip()
        if not badge:
            return None
        slot.trait_badge = badge
        profile = self._resolve_trait_badge_character(badge, allowed_slugs)
        if profile is None:
            return None
        slot.character_slug = profile.slug
        slot.character_name = profile.name
        slot.threat_level = profile.threat_level
        slot.archetype = profile.archetype
        slot.warnings = [
            warning
            for warning in (slot.warnings or [])
            if warning != "头像置信度不足，角色待确认"
        ]
        slot.warnings.append("1P 特质角标兜底识别")
        if profile.slug == "fioni":
            slot.warnings.append("R2~R4 抢拍威胁极高")
        elif profile.threat_level in {"high", "very_high"}:
            slot.warnings.append(f"威胁等级 {profile.threat_level}")
        return profile

    def match_players(
        self,
        frame_bgr: np.ndarray,
        prefer_left: bool = False,
        allowed_slugs: Optional[Iterable[str]] = None,
        min_score: Optional[float] = None,
    ) -> List[PlayerSlot]:
        f720 = self._f720(frame_bgr)
        source = "left" if prefer_left else "confirm"
        rois = (
            self.roi["rois"]["left_players"]["avatars"]
            if prefer_left
            else self.roi["rois"]["match_confirm"]["player_slots"]
        )
        crops: List[Optional[np.ndarray]] = []
        for x0, y0, x1, y1 in rois:
            crop = f720[y0:y1, x0:x1]
            crops.append(crop if crop.size and float(crop.std()) > 6.0 else None)
        if sum(crop is not None for crop in crops) < 2:
            return []
        players = match_player_crops(
            crops,
            threshold=0.50,
            margin=0.02,
            allowed_slugs=allowed_slugs,
        )
        floor = float(AVATAR_MIN_SCORE[source] if min_score is None else min_score)
        for player in players:
            player.match_source = source
            if player.character_slug and player.avatar_score < floor:
                player.character_slug = None
                player.character_name = None
                player.threat_level = "medium"
                player.archetype = ""
                player.avatar_score = 0.0
                player.warnings = ["头像置信度不足，角色待确认"]
                continue
            if player.character_slug == "fioni":
                player.warnings.append("R2~R4 抢拍威胁极高")
            elif player.threat_level in {"high", "very_high"}:
                player.warnings.append(f"威胁等级 {player.threat_level}")
        if prefer_left:
            seat1 = next((player for player in players if int(player.seat) == 1), None)
            if seat1 is not None and not seat1.character_slug:
                try:
                    badge = self.parse_p1_trait_badge(f720)
                except Exception as exc:
                    _log_vision_failure("match_players.p1_trait_badge", exc)
                    badge = ""
                seat1.trait_badge = badge
                if badge:
                    self._fill_slot_from_trait_badge(
                        seat1, badge, allowed_slugs=allowed_slugs
                    )
        return players

    # ------------------------------------------------------------------
    # Clue cards and final auction
    # ------------------------------------------------------------------
    def parse_round_offers(
        self, frame_bgr: np.ndarray, offer_type: Optional[str] = None
    ) -> List[ClueOffer]:
        phase = self.parse_phase(frame_bgr)
        if phase in ("最终拍卖", "出价阶段", "结算"):
            return []
        cards = self.roi["rois"]["clue_cards"]["cards"]
        offers: List[ClueOffer] = []
        f720 = self._f720(frame_bgr)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)
        hsv720 = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)
        card_texts = [""] * len(cards)
        price_texts = [""] * len(cards)
        current_texts = [""] * len(cards)
        timer_texts = [""] * len(cards)
        for index, roi in enumerate(cards):
            x0, y0, x1, y1 = (int(value) for value in roi)
            # The audit isolates the title/body band from the leader badge and
            # the two price regions; reading one tall block mixes "4P15,6003P"
            # into the text and raises the current bid by one increment.
            text_roi = (x0 + 120, y0 + 4, x1 - 8, y0 + 54)
            hit, cached_text = self._cached_patch(
                f"card.{index}", frame_bgr, text_roi, tol=2.5
            )
            if hit and isinstance(cached_text, str):
                card_texts[index] = cached_text
            else:
                bands = self._line_bands(
                    gray,
                    text_roi[0] + 2,
                    text_roi[1] + 2,
                    x1 - 4,
                    text_roi[3],
                    min_pixels=4,
                    min_height=7,
                    max_height=34,
                )
                lines = []
                for by0, by1, _ in bands:
                    line = self._ocr_text_nodet(
                        frame_bgr, (text_roi[0], by0 - 2, x1 - 2, by1 + 2)
                    )
                    if line.strip():
                        lines.append(line.strip())
                card_texts[index] = " ".join(lines).strip()
                self._store_patch(f"card.{index}", card_texts[index])
            price_texts[index] = self._ocr_text_cached(
                f"card_price.{index}",
                frame_bgr,
                (x0 + 120, y1 - 38, x1 - 8, y1 - 6),
                allow_det_fallback=False,
                scale=2.0,
                tol=2.5,
            )
            current_texts[index] = self._ocr_text_cached(
                f"card_current.{index}",
                frame_bgr,
                (x0 + 150, y0 + 60, x0 + 255, y0 + 92),
                allow_det_fallback=False,
                scale=2.0,
                tol=2.5,
            )
            timer_texts[index] = self._ocr_text_cached(
                f"card_timer.{index}",
                frame_bgr,
                (x0 + 12, y0 + 12, x0 + 104, y0 + 116),
                allow_det_fallback=False,
                scale=2.0,
                tol=2.5,
            )
        for index, text in enumerate(card_texts):
            if not text:
                continue
            detected = offer_type
            if detected is None:
                if "拍卖" in text or "竞拍" in text or "BID" in text.upper():
                    detected = "auction"
                elif phase in ("线索拍卖", "抢拍阶段"):
                    detected = "auction"
                else:
                    detected = "buy"
            roi = tuple(int(value) for value in cards[index])
            next_bid = _parse_value(price_texts[index]) or 0
            current_bid = _parse_value(current_texts[index]) or 0
            timer_sec = _parse_seconds(timer_texts[index] or "")
            if timer_sec is None and (timer_texts[index] or "").strip():
                digit = re.search(r"(\d+)", timer_texts[index])
                if digit:
                    timer_sec = float(digit.group(1))
            offer = parse_offer_text(
                text,
                card_index=index + 1,
                offer_type=detected,
                price=next_bid,
                current_bid=current_bid,
                high_bid=current_bid,
                timer_sec=timer_sec,
            )
            offer.next_bid = int(next_bid)
            offer.current_bid = int(current_bid)
            # Never let the button's next-raise price leak into high_bid.
            offer.high_bid = int(current_bid)
            if offer.quality is None:
                star = self._card_star_from_icon(hsv720, roi)
                if star is not None:
                    offer.quality = star
            if detected == "auction":
                leader = self._leader_seat_from_badge(hsv720, roi)
                if leader is not None:
                    offer.current_bidder_seat = leader
                    offer.leader = f"{leader}P"
                offer.prev_bidder_seats = self._prev_bidder_seats(hsv720, roi)
                if phase in ("线索拍卖", "抢拍阶段") and self._buy_card_purchased(
                    hsv720, roi
                ):
                    # A green check confirms the card is sold.  The winner is
                    # still resolved from the HSV/OCR badge in
                    # ``_fill_leader_seats``; only if both are obscured do we
                    # fall back to 1P there.
                    offer.purchased = True
            if detected == "buy":
                if self._buy_card_purchased(hsv720, roi):
                    offer.purchased = True
                self._apply_buy_text_flags(offer, price_texts[index])
            if timer_sec is not None:
                prev_timer = self._card_timer_last.get(index)
                if prev_timer is not None and timer_sec > prev_timer + 0.9:
                    self._card_timer_resets[index] = (
                        self._card_timer_resets.get(index, 0) + 1
                    )
                self._card_timer_last[index] = timer_sec
                offer.timer_resets = self._card_timer_resets.get(index, 0)
            if offer.price <= 0 and offer.current_bid <= 0:
                candidates: List[int] = []
                for source, price_strip in ((price_texts[index], True), (text, False)):
                    numbers = [
                        _parse_value(match.group(0))
                        for match in re.finditer(
                            r"\d+(?:[.,]\d+)*\s*[KkMm万]?", source or ""
                        )
                    ]
                    if price_strip:
                        numbers = [
                            n * 1000 if n and 1 <= n < 500 else n for n in numbers
                        ]
                    candidates = [
                        int(n) for n in numbers if n and 500 <= n <= 50_000_000
                    ]
                    if candidates:
                        break
                if candidates:
                    if detected == "auction":
                        offer.next_bid = int(max(candidates))
                        offer.price = offer.next_bid
                    else:
                        offer.price = int(candidates[-1])
            offers.append(offer)
        if offers and phase in ("线索拍卖", "抢拍阶段"):
            self._fill_leader_seats(frame_bgr, cards, offers)
        return offers

    @staticmethod
    def _card_star_from_icon(
        hsv_720: np.ndarray, roi: Iterable[float]
    ) -> Optional[int]:
        """Infer the star tier from the coloured icon on a clue card."""
        x0, y0, x1, y1 = (int(value) for value in roi)
        icon = hsv_720[y0 + 22 : y0 + 72, x0 + 28 : x0 + 88]
        if icon.size == 0:
            return None
        saturated = (icon[:, :, 1] > 80) & (icon[:, :, 2] > 70)
        if float(saturated.mean()) >= 0.08:
            hue = float(np.median(icon[:, :, 0][saturated]))
            if hue <= 14 or hue >= 165:
                return 6
            if 15 <= hue <= 36:
                return 5
            if 125 <= hue <= 164:
                return 4
            if 95 <= hue <= 124:
                return 3
            if 45 <= hue <= 92:
                return 2
        if float((icon[:, :, 2] > 110).mean()) >= 0.12:
            return 1
        return None

    @staticmethod
    def _seat_from_hue(hue: float) -> Optional[int]:
        if hue <= 14 or hue >= 165:
            return 1
        if 15 <= hue <= 40:
            return 2
        if 125 <= hue <= 164:
            return 3
        if 95 <= hue <= 124:
            return 4
        return None

    @staticmethod
    def _buy_card_purchased(hsv_720: np.ndarray, roi: Iterable[float]) -> bool:
        """Detect the green checkmark drawn over a sold buy-card."""
        x0, y0, x1, y1 = (int(value) for value in roi)
        # Audit ROI: the check sits at the top-right corner, not the old
        # mid-card strip.  The larger area needs a proportionally higher
        # pixel floor so a green quality edge cannot fake a sale.
        strip = hsv_720[y0 + 12 : y1 - 10, x1 - 65 : x1 - 5]
        if strip.size == 0:
            return False
        mask = (
            (strip[:, :, 0] >= 45)
            & (strip[:, :, 0] <= 85)
            & (strip[:, :, 1] > 120)
            & (strip[:, :, 2] > 100)
        )
        return int(mask.sum()) >= 180

    @staticmethod
    def _apply_buy_text_flags(offer: ClueOffer, price_text: str) -> None:
        """Read the buy-card button strip for sold/locked wording."""
        text = price_text or ""
        if re.search(r"已购|已售|已拍下|已拍得|已获得|SOLD", text, re.IGNORECASE):
            offer.purchased = True
        if re.search(r"已锁定|锁定|不可切换|已被领先", text):
            offer.locked = True

    @classmethod
    def _leader_seat_from_badge(
        cls, hsv_720: np.ndarray, roi: Iterable[float]
    ) -> Optional[int]:
        """Map the coloured leader circle (1P~4P) to a seat via HSV."""
        x0, y0, x1, y1 = (int(value) for value in roi)
        circle = hsv_720[y0 + 58 : y0 + 94, x0 + 118 : x0 + 162]
        if circle.size == 0:
            return None
        mask = (circle[:, :, 1] > 110) & (circle[:, :, 2] > 100)
        if int(mask.sum()) < 60:
            return None
        return cls._seat_from_hue(float(np.median(circle[:, :, 0][mask])))

    @classmethod
    def _prev_bidder_seats(cls, hsv_720: np.ndarray, roi: Iterable[float]) -> List[int]:
        """Read the small overbid badges right of the current price."""
        x0, y0, x1, y1 = (int(value) for value in roi)
        strip = hsv_720[y0 + 62 : y0 + 90, x0 + 248 : x0 + 330]
        if strip.size == 0:
            return []
        seats: List[int] = []
        for seat in range(1, 5):
            hue = strip[:, :, 0]
            if seat == 1:
                color = (hue <= 14) | (hue >= 165)
            elif seat == 2:
                color = (hue >= 15) & (hue <= 40)
            elif seat == 3:
                color = (hue >= 125) & (hue <= 164)
            else:
                color = (hue >= 95) & (hue <= 124)
            mask = color & (strip[:, :, 1] > 110) & (strip[:, :, 2] > 100)
            if int(mask.sum()) >= 8:
                seats.append(seat)
        return seats

    def reset_offer_timer_history(self) -> None:
        """Clear per-card countdown reset counters when a round/match changes."""
        self._card_timer_last.clear()
        self._card_timer_resets.clear()

    def _fill_leader_seats(
        self,
        frame_bgr: np.ndarray,
        cards: Iterable[Iterable[float]],
        offers: List[ClueOffer],
    ) -> None:
        f720 = self._f720(frame_bgr)
        hsv720 = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)
        for offer, roi in zip(offers, cards):
            x0, y0, x1, y1 = (int(value) for value in roi)
            if offer.current_bidder_seat is None and offer.leader:
                match = re.search(r"([1-4])\s*[Pp]", offer.leader)
                if match:
                    offer.current_bidder_seat = int(match.group(1))
            if offer.current_bidder_seat is None:
                seat = self._leader_seat_from_badge(hsv720, (x0, y0, x1, y1))
                if seat is None:
                    badge_text = self._ocr_text_nodet(
                        frame_bgr, (x0 + 150, y0 + 60, x0 + 255, y0 + 92)
                    )
                    match = re.search(r"([1-4])\s*[Pp]", badge_text or "")
                    if match:
                        seat = int(match.group(1))
                if seat is not None:
                    offer.current_bidder_seat = seat
                    offer.leader = f"{seat}P"
                elif offer.purchased:
                    # The 4s settlement overlay can hide the leader badge.
                    # Green check is our own win in that case, so only now
                    # fall back to 1P.
                    offer.current_bidder_seat = 1
                    offer.leader = "1P"
            if offer.current_bidder_seat is None or offer.current_bid > 0:
                continue
            # Isolated price pill: never let the OCR read the seat badge or the
            # button strip's next-raise amount into current_bid.
            bid_text = self._ocr_text_nodet(
                frame_bgr, (x0 + 150, y0 + 60, x0 + 255, y0 + 92)
            )
            value = _parse_value(bid_text)
            if value is not None and 500 <= value <= 50_000_000:
                offer.current_bid = int(value)
                offer.high_bid = int(value)

    @classmethod
    def _classify_rank_badge(
        cls, hsv_720: np.ndarray, roi: Iterable[float]
    ) -> Optional[int]:
        """Classify a final-auction rank badge by its seat colour."""
        x0, y0, x1, y1 = (int(value) for value in roi)
        box = hsv_720[
            max(0, y0) : min(hsv_720.shape[0], y1),
            max(0, x0) : min(hsv_720.shape[1], x1),
        ]
        if box.size == 0:
            return None
        mask = (box[:, :, 1] > 100) & (box[:, :, 2] > 90)
        if int(mask.sum()) < 60:
            return None
        return cls._seat_from_hue(float(np.median(box[:, :, 0][mask])))

    def parse_seat_ready(self, frame_bgr: np.ndarray) -> List[bool]:
        """Detect the green ready checks under the four player cards."""
        rois = (self.roi.get("rois", {}).get("left_players", {}) or {}).get(
            "status_badges"
        ) or [
            [114, 96, 152, 134],
            [114, 210, 152, 248],
            [114, 324, 152, 362],
            [114, 438, 152, 476],
        ]
        f720 = self._f720(frame_bgr)
        hsv = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)
        ready: List[bool] = []
        for roi in rois:
            x0, y0, x1, y1 = (int(value) for value in roi)
            box = hsv[y0:y1, x0:x1]
            if box.size == 0:
                ready.append(False)
                continue
            green = (
                (box[:, :, 0] >= 45)
                & (box[:, :, 0] <= 85)
                & (box[:, :, 1] > 110)
                & (box[:, :, 2] > 100)
            )
            ready.append(int(green.sum()) >= 40)
        return ready

    def parse_balance(self, frame_bgr: np.ndarray) -> Optional[int]:
        """Read the 1P coin balance from the header (coin icon excluded)."""
        roi = tuple(self.roi["rois"]["header"]["balance"])
        text = self._ocr_text_nodet(frame_bgr, roi)
        value = _parse_value(text)
        if value is None:
            return None
        return int(value)

    def parse_snipe_seat(
        self, frame_bgr: np.ndarray, round_num: int, phase: str
    ) -> Optional[int]:
        """Return the seat wearing the persistent yellow snipe crown (R2+).

        The crown stays on the avatar from the public-clue phase and through
        the final auction (including the 4s settlement window), so it is a
        useful fallback when the fullscreen snipe banner covers the header.
        """
        if int(round_num or 0) < 2:
            return None
        if phase not in (
            "线索购买",
            "抢拍阶段",
            "公共线索",
            "最终拍卖",
            "出价阶段",
        ):
            return None
        f720 = self._f720(frame_bgr)
        hsv = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)
        seat_ranges = ((95, 145), (208, 258), (322, 372), (436, 486))
        best_seat: Optional[int] = None
        best_count = 0
        for seat, (y0, y1) in enumerate(seat_ranges, start=1):
            box = hsv[y0:y1, 112:148]
            if box.size == 0:
                continue
            mask = (
                (box[:, :, 0] >= 15)
                & (box[:, :, 0] <= 38)
                & (box[:, :, 1] > 110)
                & (box[:, :, 2] > 140)
            )
            count = int(mask.sum())
            if count > best_count:
                best_count = count
                best_seat = seat
        if best_count >= 220:
            return best_seat
        return None

    def parse_final_bid_state(
        self,
        frame_bgr: np.ndarray,
        phase: Optional[str] = None,
        venue: Optional[str] = None,
        timer_text: Optional[str] = None,
    ) -> Optional[FinalBidState]:
        if phase is None:
            phase = self.parse_phase(frame_bgr)
        if phase not in ("最终拍卖", "出价阶段"):
            return None
        roi = self.roi["rois"]["final_auction"]
        rank_texts = ["1st", "2nd", "3rd", "4th"]
        f720 = self._f720(frame_bgr)
        gray_panel = cv2.cvtColor(f720[160:425, 1020:1200], cv2.COLOR_BGR2GRAY)

        def panel_patch(x0: int, x1: int) -> np.ndarray:
            mask = (gray_panel[:, x0:x1] >= 235).astype(np.float32) * 255.0
            return cv2.resize(mask, (36, 53), interpolation=cv2.INTER_AREA)

        cache_key = venue or ""
        cached_bid = self._final_bid_cache.get(cache_key)
        if (
            cached_bid is not None
            and float(np.abs(panel_patch(0, 128) - cached_bid[0]).mean()) < 3.0
        ):
            bid_texts = list(cached_bid[1])
        else:
            bid_texts: List[Optional[int]] = []
            for box in roi["rank_bid_values"]:
                amount_box = (
                    max(1020, int(box[0])),
                    int(box[1]) + 4,
                    max(1145, int(box[2])),
                    int(box[3]) - 4,
                )
                text = self._ocr_text_nodet(frame_bgr, amount_box)
                value = _parse_value(text)
                if value is None and not re.search(r"\d", text or ""):
                    value = 0
                bid_texts.append(value)
            self._final_bid_cache[cache_key] = (panel_patch(0, 128), bid_texts)
        badge_rois = roi.get("rank_badges") or [
            [1145, 175, 1192, 215],
            [1145, 240, 1192, 280],
            [1145, 305, 1192, 345],
            [1145, 370, 1192, 410],
        ]
        hsv720 = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)
        badge_seats = [
            self._classify_rank_badge(hsv720, tuple(box)) for box in badge_rois
        ]
        # HSV colour is authoritative; OCR the badge text only when colour
        # classification leaves a seat unknown.
        if any(seat is None for seat in badge_seats):
            badge_texts = [
                self._ocr_text_nodet(
                    frame_bgr, (int(box[0]) - 5, int(box[1]), 1200, int(box[3]))
                )
                .replace(" ", "")
                .upper()
                for box in badge_rois
            ]
        else:
            badge_texts = [""] * len(badge_rois)
        my_bid_text = self._ocr_text_nodet(frame_bgr, tuple(roi["my_bid"]))
        remaining_text = self._ocr_text_nodet(frame_bgr, tuple(roi["remaining_bids"]))
        cached = self._final_static_cache.get(cache_key)
        if cached is None:
            min_bid_text = self._ocr_text_nodet(frame_bgr, tuple(roi["min_bid_btn"]))
            step_texts = [
                self._ocr_text_nodet(frame_bgr, tuple(roi["raise_buttons"][key]))
                for key in ("minus", "step1", "step2")
            ]
            step_options: List[int] = []
            for text in step_texts:
                if not re.search(r"[+\-−]", text or ""):
                    continue
                value = _parse_value(text)
                if value and value >= 10_000:
                    step_options.append(-value if re.search(r"[-−]", text) else value)
            cached = (min_bid_text, step_options)
            if min_bid_text or step_options:
                self._final_static_cache[cache_key] = cached
        min_bid_text, step_options = cached
        confirm_text = self._ocr_text_nodet(frame_bgr, tuple(roi["confirm_btn"]))
        if not confirm_text:
            confirm_text = self._ocr_text(frame_bgr, tuple(roi["confirm_btn"]))
        must_raise = True if re.search(r"提高", confirm_text or "") else None
        if timer_text is None:
            timer_text = self._ocr_text_nodet(
                frame_bgr, tuple(self.roi["rois"]["header"]["countdown"])
            )
        has_amounts = any(int(value or 0) > 0 for value in bid_texts)
        if not has_amounts and not my_bid_text:
            return None
        state = parse_final_bid_texts(
            rank_texts=rank_texts,
            bid_texts=bid_texts,
            my_bid_text=my_bid_text,
            remaining_text=remaining_text,
            min_bid_text=min_bid_text,
            step_options=step_options,
            timer_text=timer_text,
        )
        for index, (row, seat) in enumerate(zip(state.rankings, badge_seats)):
            badge = badge_texts[index] if index < len(badge_texts) else ""
            if seat is None:
                match = re.search(r"([1-4])\s*P", badge or "")
                if match:
                    seat = int(match.group(1))
                elif "我" in (badge or ""):
                    seat = 1
            if seat is not None:
                row.player = f"{seat}P"
                row.is_self = seat == 1
                row.player_verified = True
                continue
            if badge and re.fullmatch(r"[1-4]P", badge):
                row.player = badge
                row.is_self = False
                row.player_verified = True
        leader_bid = max((int(r.bid or 0) for r in state.rankings), default=0)
        not_confirmed = bool(re.search(r"确认", confirm_text or ""))
        state.is_leading = bool(
            leader_bid > 0
            and state.rankings
            and state.rankings[0].is_self
            and int(state.rankings[0].bid or 0) > 0
            and not not_confirmed
        )
        state.must_raise = must_raise
        if must_raise:
            state.is_leading = False
        state.phase = "最终拍卖"
        return state

    def parse_sunk_cost(self, frame_bgr: np.ndarray) -> int:
        roi = tuple(self.roi["rois"]["economy"]["sunk_cost"])
        # Digit-only ROIs stay detection-free: a full det pass costs seconds
        # while recognition already reads the value; the HUD probe below is a
        # cache-backed fallback for reflowed phone layouts.
        text = self._ocr_text_nodet(frame_bgr, roi)
        value = _parse_value(text)
        if value:
            return int(value)
        probe = self.last_hud_probe or {}
        if "sunk_cost" not in probe:
            probe = self._probe_hud_source(frame_bgr)
        return int(probe.get("sunk_cost") or 0)

    def parse_early_bid_cost(self, frame_bgr: np.ndarray) -> Optional[int]:
        """Read the current round's early-bid (提前抢拍) button fee.

        The button combines a coloured coin icon with white digits, which can
        confuse OCR on some layouts/rounds (especially a lone ``0``).  A
        connected-component glyph mask isolates the white digits and re-OCRs
        them on a clean canvas.  Returns ``None`` only when no fee glyphs are
        present (e.g. final auction/debrief), while a visible ``0`` returns 0.
        """
        roi = tuple(int(v) for v in self.roi["rois"]["economy"]["early_bid_cost"])
        raw = self._ocr_text_nodet(frame_bgr, roi)
        value = _parse_value(raw)
        if value is not None:
            return int(value)
        f720 = self._f720(frame_bgr)
        x0, y0, x1, y1 = roi
        crop = f720[max(0, y0) : min(REF_H, y1), max(0, x0) : min(REF_W, x1)]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 1] < 90) & (hsv[:, :, 2] > 150)).astype(np.uint8) * 255
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        filtered = np.zeros_like(mask)
        kept = 0
        for idx in range(1, count):
            gx, gy, gw, gh, area = (int(v) for v in stats[idx])
            if 3 <= gw <= 16 and 10 <= gh <= 18 and area >= 30:
                filtered[labels == idx] = 255
                kept += 1
        if kept == 0:
            return None
        canvas = cv2.bitwise_not(filtered)
        canvas = cv2.copyMakeBorder(canvas, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        canvas = cv2.resize(
            canvas, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST
        )
        canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        t0 = time.perf_counter()
        self._frame_det_calls += 1
        try:
            result, _ = self.ocr(canvas_bgr)
        except Exception as exc:
            _log_vision_failure("parser.early_bid_cost_ocr", exc)
            result = None
        self._frame_ocr_ms += (time.perf_counter() - t0) * 1000.0
        if result:
            texts = [
                str(item[1]).strip()
                for item in result
                if isinstance(item, (list, tuple))
                and len(item) >= 3
                and float(item[2]) >= 0.5
            ]
            value = _parse_value(" ".join(texts))
            if value is not None:
                return int(value)
        # The clean glyph image must contain only digits; if recognition still
        # failed, falling back to the parsed raw text would risk confusion.
        return None

    def parse_countdown(self, frame_bgr: np.ndarray) -> Optional[float]:
        roi = tuple(self.roi["rois"]["header"]["countdown"])
        # Countdown is a short digit string; never pay for a det pass here.
        text = self._ocr_text_nodet(frame_bgr, roi)
        seconds = _parse_seconds(text)
        if seconds is not None:
            return seconds
        match = re.search(r"\d+", text)
        return float(match.group(0)) if match else None

    def parse_phase(self, frame_bgr: np.ndarray) -> str:
        text = self._ocr_text_cached(
            "header.phase", frame_bgr, tuple(self.roi["rois"]["header"]["phase_label"])
        )
        for word in PHASE_WORDS:
            if word in text:
                return word
        return ""

    # ------------------------------------------------------------------
    # Structural gates
    # ------------------------------------------------------------------
    @staticmethod
    def _grid_contrast(gray: np.ndarray) -> Tuple[float, float]:
        vertical = []
        for x in GRID_XS[1:-1]:
            xi = int(round(float(x)))
            a = gray[160:608:2, xi].astype(np.int16)
            b = gray[160:608:2, xi + 3].astype(np.int16)
            vertical.append(float(np.mean(np.abs(a - b))))
        horizontal = []
        for y in GRID_YS[1:-1]:
            yi = int(round(float(y)))
            a = gray[yi, 180:716:2].astype(np.int16)
            b = gray[yi + 3, 180:716:2].astype(np.int16)
            horizontal.append(float(np.mean(np.abs(a - b))))
        return float(np.median(vertical)), float(np.median(horizontal))

    def quick_gate(self, frame_bgr: np.ndarray) -> str:
        f720 = self._f720(frame_bgr)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)
        if float(gray.mean()) < 8.0 and float(gray.std()) < 4.0:
            return "blank"
        title_bright = float(np.median(gray[205:260, 530:750])) > 180.0
        slot_bright = sum(
            float(gray[y0:y1, x0:x1].std()) > 8.0
            for x0, y0, x1, y1 in self.roi["rois"]["match_confirm"]["player_slots"]
        )
        if title_bright and slot_bright >= 2:
            return "matching_confirm"
        vertical, horizontal = self._grid_contrast(gray)
        board_med = float(np.median(gray[100:640:4, 200:1180:4]))
        left_edge_dark = float(np.median(gray[165:600, 175:179])) < 25.0
        board_dark = board_med < 55.0 or (left_edge_dark and board_med < 110.0)
        if vertical > 3.0 and horizontal > 3.0 and board_dark:
            return "auction"
        return "non_game"

    def _looks_like_auction_ui(self, frame_bgr: np.ndarray) -> bool:
        f720 = self._f720(frame_bgr)
        value = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)[:, :, 2]
        ref_pill_dark = float(np.median(value[82:142, 310:580])) < 62.0
        left_edge_dark = float(np.median(value[165:600, 175:179])) < 45.0
        top_bar_dark = float(np.median(value[22:58, 480:790])) < 65.0
        return (ref_pill_dark and left_edge_dark) or (ref_pill_dark and top_bar_dark)

    def _looks_like_final_panel(self, frame_bgr: np.ndarray) -> bool:
        f720 = self._f720(frame_bgr)
        gray = cv2.cvtColor(f720[160:425, 1020:1200], cv2.COLOR_BGR2GRAY)
        return float((gray >= 235).mean()) > 0.008

    def _is_debrief_screen(self, frame_bgr: np.ndarray) -> bool:
        roi = tuple(self.roi["rois"]["debrief"]["title_banner"])
        top_roi = (roi[0], roi[1], max(roi[2], 900), roi[1] + 50)
        f720 = self._f720(frame_bgr)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)
        x0, y0, x1, y1 = 555, 95, 875, 125
        if float((gray[y0:y1, x0:x1] > 200).mean()) < 0.02:
            return False
        text = self._ocr_text_cached(
            "debrief.check", frame_bgr, top_roi, allow_det_fallback=False
        )
        upper = text.upper()
        return (
            "BID" in upper
            or "WON" in upper
            or "IOST" in upper
            or "满载而归" in text
            or "失之交臂" in text
            or "结算" in text
        )

    # ------------------------------------------------------------------
    # Reference range
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_ref_range_text(text: str) -> str:
        normalized = str(text or "").replace("，", ",").replace("．", ".")
        normalized = re.sub(r",[ \t]*\n[ \t]*(?=\d{3}(?:\D|$))", ",", normalized)
        normalized = re.sub(r",[ \t]+(?=\d{3}(?:\D|$))", ",", normalized)
        normalized = re.sub(r"(?<=\d)[ \t]*\n[ \t]*(?=\d{3}(?:\D|$))", "", normalized)
        return normalized

    @staticmethod
    def _parse_ref_range_text(text: str) -> Optional[Tuple[int, int]]:
        text = BoardVisionParser._normalize_ref_range_text(text)
        match = re.search(r"(\d[\d,]*)\s*[~～\-—]\s*(\d[\d,]*)", text)
        if not match:
            return None
        low = _parse_int(match.group(1))
        high = _parse_int(match.group(2))
        if low is None or high is None or low > high:
            return None
        return low, high

    @classmethod
    def _choose_ref_range(
        cls, whole_text: str, left_text: str, right_text: str
    ) -> Tuple[Optional[int], Optional[int]]:
        left = cls._normalize_ref_range_text(left_text)
        right = cls._normalize_ref_range_text(right_text)
        low_match = re.search(r"\d[\d,]*", left)
        high_match = re.search(r"\d[\d,]*", right)
        if low_match and high_match:
            low = _parse_int(low_match.group(0))
            high = _parse_int(high_match.group(0))
            if low is not None and high is not None and low <= high:
                return low, high
        pair = cls._parse_ref_range_text(whole_text)
        return pair if pair is not None else (None, None)

    def _read_ref_range(
        self, frame_bgr: np.ndarray
    ) -> Tuple[Optional[int], Optional[int]]:
        left = self._ocr_text_cached(
            "header.ref.min",
            frame_bgr,
            (270, 115, 455, 158),
            allow_det_fallback=False,
            scale=2.0,
        )
        right = self._ocr_text_cached(
            "header.ref.max",
            frame_bgr,
            (455, 115, 705, 158),
            allow_det_fallback=False,
            scale=2.0,
        )
        whole = self._ocr_text_cached(
            "header.ref",
            frame_bgr,
            (270, 115, 705, 158),
            allow_det_fallback=False,
            scale=2.0,
        )
        return self._choose_ref_range(whole, left, right)

    # ------------------------------------------------------------------
    # Screen classification
    # ------------------------------------------------------------------
    def detect_screen_and_header(
        self,
        frame_bgr: np.ndarray,
        check_debrief: bool = False,
        skip_ref: bool = False,
        reuse_phase: bool = False,
        reuse_state: Optional[Tuple[str, int, str]] = None,
    ) -> Tuple[str, int, str, Optional[int], Optional[int]]:
        f720 = self._f720(frame_bgr)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)
        title_bright = float(np.median(gray[205:260, 530:750])) > 180.0
        slot_bright = sum(
            float(gray[y0:y1, x0:x1].std()) > 8.0
            for x0, y0, x1, y1 in self.roi["rois"]["match_confirm"]["player_slots"]
        )
        if not reuse_phase and title_bright and slot_bright >= 2:
            title = self._ocr_text_cached(
                "matching.title",
                frame_bgr,
                tuple(self.roi["rois"]["match_confirm"]["title"]),
                allow_det_fallback=False,
            )
            if any(word in title for word in ("匹配", "确认", "准备", "场馆")):
                return "matching_confirm", 0, "匹配确认", None, None
        gate = self.quick_gate(frame_bgr)
        if gate == "blank":
            return "blank", 0, "", None, None
        if gate == "non_game":
            return "idle", 0, "", None, None
        if gate == "matching_confirm":
            return "idle", 0, "", None, None
        if check_debrief and not reuse_phase and self._is_debrief_screen(frame_bgr):
            return "debrief", 0, "结算", None, None
        standard_viewport = self._is_standard_16_9_viewport(
            self.last_viewport, frame_bgr
        )
        if standard_viewport:
            self.last_hud_probe = {}
        if (
            self.last_viewport is not None
            and self.last_viewport.meaningful
            and not standard_viewport
        ):
            probe = self._probe_hud_source(frame_bgr)
            p_round = int(probe.get("round_num") or 0)
            p_phase = str(probe.get("phase") or "")
            p_ref_min = probe.get("ref_min")
            p_ref_max = probe.get("ref_max")
            if p_ref_min is not None:
                self._last_ref_vals = (p_ref_min, p_ref_max)
            if p_round or p_phase:
                return "board", p_round, p_phase, p_ref_min, p_ref_max
        if reuse_phase:
            if reuse_state is not None:
                return reuse_state[0], reuse_state[1], reuse_state[2], None, None
            return "board", 0, "", None, None
        hx0, hy0, hx1, hy1 = self.roi["rois"]["header"]["full_bar"]
        if float((gray[hy0:hy1, hx0:hx1] > 195).mean()) < 0.002:
            return "transition", 0, "", None, None
        top_text = self._ocr_text_cached(
            "header.full",
            frame_bgr,
            tuple(self.roi["rois"]["header"]["full_bar"]),
            allow_det_fallback=False,
        )
        if not top_text.strip():
            return "transition", 0, "", None, None
        if "盲盒价值" in top_text or "DEBRIEF" in top_text:
            return "debrief", 0, "结算", None, None
        round_num = 0
        match_round = re.search(r"第(\d)回合", top_text)
        if match_round:
            round_num = int(match_round.group(1))
        elif "最终拍卖" in top_text:
            round_num = 5
        phase = ""
        for word in PHASE_WORDS:
            if word in top_text:
                phase = word
                break
        if phase == "最终拍卖":
            round_num = 5
        is_clue_modal = "记录" in top_text and "表格" in top_text
        ref_min = None
        ref_max = None
        if not skip_ref:
            ref_min, ref_max = self._read_ref_range(frame_bgr)
            if ref_min is not None:
                self._last_ref_vals = (ref_min, ref_max)
        if ref_min is None and round_num == 0 and not phase:
            if check_debrief and self._is_debrief_screen(frame_bgr):
                return "debrief", 0, "结算", None, None
            return "transition", 0, "", None, None
        if is_clue_modal:
            tab_text = ""
            hit, cached_tabs = self._cached_patch(
                "clue.tabs", frame_bgr, (700, 105, 1210, 165)
            )
            if hit and isinstance(cached_tabs, str):
                tab_text = cached_tabs
            else:
                tab_text = (
                    self._ocr_text_nodet(frame_bgr, (700, 105, 955, 165))
                    + " "
                    + self._ocr_text_nodet(frame_bgr, (955, 105, 1210, 165))
                ).strip()
                self._store_patch("clue.tabs", tab_text)
            if "总件数" in tab_text or "总占格数" in tab_text or "平均单价" in tab_text:
                return "clue_table", round_num, phase, ref_min, ref_max
            return "clue_log", round_num, phase, ref_min, ref_max
        return "board", round_num, phase, ref_min, ref_max

    # ------------------------------------------------------------------
    # Clue table and log
    # ------------------------------------------------------------------
    @staticmethod
    def _count_size_icon_cells(gray_720: np.ndarray, row_y: float) -> Optional[int]:
        iy = int(round(row_y))
        crop = gray_720[max(0, iy - 20) : min(REF_H, iy + 20), 708:750]
        if crop.size == 0:
            return None
        mask = (crop > 175).astype(np.uint8)
        labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        dots = sum(
            1 for i in range(1, labels) if 5 <= int(stats[i, cv2.CC_STAT_AREA]) <= 65
        )
        if dots in (1, 2, 4, 6, 9, 12):
            return dots
        if dots > 0:
            return min((1, 2, 4, 6, 9, 12), key=lambda value: abs(value - dots))
        return None

    def _ocr_tight_int(
        self, f720: np.ndarray, gray: np.ndarray, row_y: float, x0: int, x1: int
    ) -> Optional[int]:
        iy = int(round(row_y))
        y0, y1 = max(0, iy - 14), min(REF_H, iy + 14)
        sub = gray[y0:y1, x0:x1]
        if sub.size == 0:
            return None
        ys, xs = np.where(sub > 110)
        if len(xs) < 6:
            return None
        pad = 5
        bx0 = max(0, int(xs.min()) - pad)
        bx1 = min(sub.shape[1], int(xs.max()) + pad + 1)
        by0 = max(0, int(ys.min()) - pad)
        by1 = min(sub.shape[0], int(ys.max()) + pad + 1)
        if bx1 - bx0 >= 42:
            return None
        tight = f720[y0 + by0 : y0 + by1, x0 + bx0 : x0 + bx1]
        if tight.size == 0:
            return None
        tight = cv2.resize(tight, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        t0 = time.perf_counter()
        self._frame_nodet_calls += 1
        result, _ = self.ocr(tight, use_det=False, use_cls=False, use_rec=True)
        self._frame_ocr_ms += (time.perf_counter() - t0) * 1000.0
        if not result:
            return None
        text, score = str(result[0][0]).strip(), float(result[0][1])
        if score >= 0.85 and text.isdigit():
            value = int(text)
            if 0 <= value <= 120:
                return value
        return None

    @staticmethod
    def _clue_cell_has_text(
        gray_patch: np.ndarray, hsv_patch: Optional[np.ndarray], first_col: bool = False
    ) -> bool:
        if gray_patch.size == 0:
            return False
        if first_col:
            if hsv_patch is None or hsv_patch.size == 0:
                return False
            sat_frac = float((hsv_patch[:, :, 1] > 120).mean())
            white_px = int((gray_patch > 210).sum())
            return sat_frac < 0.10 and white_px >= 60
        return int((gray_patch > 150).sum()) >= 12

    @staticmethod
    def _quality_from_badge(patch: np.ndarray) -> Optional[int]:
        if patch.size == 0:
            return None
        bright = patch[:, :, 2] > 105
        saturated = (patch[:, :, 1] > 80) & (patch[:, :, 2] > 70)
        if (
            bright.mean() > 0.08
            and float(np.percentile(patch[:, :, 1][bright], 90)) < 55
        ):
            return 1
        if saturated.mean() > 0.05:
            hue_map = patch[:, :, 0]
            hue = float(np.median(hue_map[saturated]))
            if hue <= 14 or hue >= 165:
                # 6★ uses a red *border* around a non-red centre; 5★ is a
                # solid red badge.  Detect the ring without retraining YOLO.
                red = saturated & ((hue_map <= 14) | (hue_map >= 165))
                height, width = red.shape
                if height >= 8 and width >= 8:
                    ring = np.concatenate(
                        [
                            red[:2, :].ravel(),
                            red[-2:, :].ravel(),
                            red[:, :2].ravel(),
                            red[:, -2:].ravel(),
                        ]
                    )
                    inner = red[3:-3, 4:-4]
                    ring_frac = float(ring.mean()) if ring.size else 0.0
                    inner_frac = float(inner.mean()) if inner.size else 0.0
                    if ring_frac >= 0.45 and inner_frac <= ring_frac * 0.55:
                        return 6
                return 5
            if 15 <= hue <= 36:
                return 4
            if 52 <= hue <= 92:
                return 1
            if 95 <= hue <= 124:
                return 2
            if 125 <= hue <= 164:
                return 3
        return None

    def _category_for_table_row(self, gray: np.ndarray, row_y: float) -> Optional[int]:
        iy = int(round(row_y))
        crop = gray[max(0, iy - 22) : min(REF_H, iy + 22), 704:752]
        if crop.shape[0] < 36 or crop.shape[1] < 40:
            return None
        crop_norm = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX)
        best_cid, best_score = None, 0.0
        for category_id, template in self.templates.items():
            for scale in (0.85, 1.0, 1.15, 1.3):
                height = max(12, int(round(template.shape[0] * scale)))
                width = max(12, int(round(template.shape[1] * scale)))
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                resized = cv2.resize(template, (width, height), interpolation=interp)
                if (
                    resized.shape[0] > crop_norm.shape[0]
                    or resized.shape[1] > crop_norm.shape[1]
                ):
                    continue
                score = float(
                    cv2.matchTemplate(crop_norm, resized, cv2.TM_CCOEFF_NORMED).max()
                )
                if score > best_score:
                    best_score = score
                    best_cid = category_id
        return best_cid if best_cid is not None and best_score > 0.62 else None

    def parse_clue_table(self, frame_bgr: np.ndarray, clues: AggregateClues) -> None:
        f720 = self._f720(frame_bgr)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)
        hit, cached_entries = self._cached_patch(
            "clue.table", frame_bgr, (700, 155, 1210, 650), tol=2.0
        )
        entries: List[Tuple[float, float, str, float]]
        if hit and isinstance(cached_entries, list):
            entries = cached_entries
        else:
            entries = []
            bands = self._line_bands(
                gray, 700, 168, 1195, 648, min_pixels=5, min_height=12, max_height=34
            )
            columns = (
                (700, 760),
                (762, 858),
                (860, 972),
                (976, 1092),
                (1098, 1192),
            )
            for by0, by1, _ in bands:
                midpoint = (by0 + by1) * 0.5
                for index, (cx0, cx1) in enumerate(columns):
                    gray_patch = gray[by0 - 2 : by1 + 2, cx0:cx1]
                    hsv_patch = hsv[by0 - 2 : by1 + 2, cx0:cx1] if index == 0 else None
                    if not self._clue_cell_has_text(
                        gray_patch, hsv_patch, first_col=index == 0
                    ):
                        continue
                    text = self._ocr_text_nodet(
                        frame_bgr, (cx0, by0 - 2, cx1, by1 + 2)
                    ).strip()
                    if text:
                        entries.append(((cx0 + cx1) * 0.5, midpoint, text, 1.0))
            self._store_patch("clue.table", entries)
        if not entries:
            return
        rarity_y = type_y = size_y = None
        for _bx, by, text, _score in entries:
            if "稀有度" in text:
                rarity_y = by
            elif "类型" in text:
                type_y = by
            elif "占格" in text and "总" not in text:
                size_y = by
        rows: List[List[Tuple[float, float, str, float]]] = []
        for token in sorted(entries, key=lambda entry: entry[1]):
            if any(marker in token[2] for marker in ("稀有度", "类型", "占格")):
                continue
            for row in rows:
                if abs(row[0][1] - token[1]) < 18:
                    row.append(token)
                    break
            else:
                rows.append([token])
        for row in rows:
            row_y = float(np.mean([token[1] for token in row]))
            stat = StatRow()
            label = None
            has_count = has_cells = False
            for bx, _by, text, _score in row:
                if bx < 760:
                    label = text
                elif bx < 860:
                    has_count = True
                    value = _parse_int(text)
                    if value is not None and "?" not in text and "？" not in text:
                        stat.count = value
                elif bx < 975:
                    value = _parse_value(text)
                    if (
                        value is not None
                        and (value == 0 or value >= 300)
                        and "?" not in text
                        and "？" not in text
                    ):
                        stat.total_value = value
                        stat.total_value_tolerance = _display_tolerance(text, 0)
                elif bx < 1095:
                    value = _parse_value(text)
                    if (
                        value is not None
                        and (value == 0 or value >= 300)
                        and "?" not in text
                        and "？" not in text
                    ):
                        stat.avg_value = float(value)
                        stat.avg_value_tolerance = _display_tolerance(text, 1)
                else:
                    has_cells = True
                    value = _parse_int(text)
                    if value is not None and "?" not in text and "？" not in text:
                        stat.total_cells = value
            if stat.count is None and not has_count:
                stat.count = self._ocr_tight_int(f720, gray, row_y, 765, 835)
            if stat.total_cells is None and not has_cells:
                stat.total_cells = self._ocr_tight_int(f720, gray, row_y, 1115, 1185)
            if stat.total_value == 0 or stat.avg_value == 0:
                if stat.count is None:
                    stat.count = 0
                if stat.total_cells is None:
                    stat.total_cells = 0
            if (
                stat.count is None
                and stat.total_value is None
                and stat.avg_value is None
                and stat.total_cells is None
            ):
                continue
            sections = [
                (y, name)
                for y, name in (
                    (rarity_y, "rarity"),
                    (type_y, "type"),
                    (size_y, "size"),
                )
                if y is not None and row_y > y
            ]
            is_all = label is not None and ("ALL" in label.upper() or "全部" in label)
            if is_all:
                if stat.count is not None and 1 <= stat.count <= 120:
                    if (
                        stat.total_cells is not None
                        and stat.total_cells > stat.count * 12
                    ):
                        clues.raw_texts.append(
                            f"ALL 行件数 {stat.count} 与占格数 {stat.total_cells} 冲突，已忽略"
                        )
                    else:
                        clues.total_items = stat.count
                continue
            if not sections:
                continue
            section = max(sections, key=lambda item: item[0])[1]
            if section == "rarity":
                quality = None
                if label:
                    for char in label.upper():
                        if char in LABEL_TO_QUALITY:
                            quality = LABEL_TO_QUALITY[char]
                            break
                if quality is None:
                    iy = int(round(row_y))
                    quality = self._quality_from_badge(
                        hsv[max(0, iy - 10) : min(REF_H, iy + 10), 715:745]
                    )
                if quality is not None:
                    self._merge_stat(
                        clues.by_quality.setdefault(quality, StatRow()), stat
                    )
            elif section == "type":
                category = self._category_for_table_row(gray, row_y)
                if category is not None:
                    self._merge_stat(
                        clues.by_category.setdefault(category, StatRow()), stat
                    )
            elif section == "size":
                size = self._count_size_icon_cells(gray, row_y)
                if size is not None:
                    self._merge_stat(
                        clues.by_cell_size.setdefault(size, StatRow()), stat
                    )

    def parse_clue_texts(
        self,
        frame_bgr: np.ndarray,
        clues: AggregateClues,
        roi: Tuple[int, int, int, int],
    ) -> None:
        key = f"clue.log.{roi[0]}_{roi[1]}_{roi[2]}_{roi[3]}"
        entries = self._ocr_log_entries(frame_bgr, roi, key)
        if not entries:
            return
        lines = [text for _, _, text, _ in sorted(entries, key=lambda e: (e[1], e[0]))]
        self._apply_clue_text("".join(lines).replace(" ", ""), clues)

    def apply_clue_text(self, full_text: str, clues: AggregateClues) -> None:
        """Public entry: re-apply clue text after a purchase or auction win."""
        self._apply_clue_text(full_text, clues)

    def _apply_clue_text(self, full_text: str, clues: AggregateClues) -> None:
        apply_clue_text(full_text, clues)

    @staticmethod
    def _merge_stat(target: StatRow, source: StatRow) -> None:
        _merge_stat_impl(target, source)

    @staticmethod
    def _add_raw(clues: AggregateClues, text: str) -> None:
        clues.raw_texts.append(text) if text not in clues.raw_texts else None

    # ------------------------------------------------------------------
    # Sprite/category compatibility wrappers
    # ------------------------------------------------------------------
    def _load_sprites(self, sprites_dir: Path, sprites_index: Path) -> None:
        self.sprite_lib = SpriteLibrary(sprites_dir, sprites_index)
        self.sprites = self.sprite_lib.records

    def _match_full_sprite(
        self,
        f720: np.ndarray,
        r0: int,
        c0: int,
        r1: int,
        c1: int,
        quality: Optional[int],
    ) -> Optional[dict]:
        if not self.sprites:
            return None
        return _match_sprite(f720, self.sprite_lib, r0, c0, r1, c1, quality)

    def _match_full_sprite_template(
        self,
        f720: np.ndarray,
        r0: int,
        c0: int,
        r1: int,
        c1: int,
        quality: Optional[int],
        rows: int,
        cols: int,
    ) -> Optional[dict]:
        """Scale-tolerant fallback used by multi-cell thumbnails."""
        if not self.sprites:
            return None
        return _match_sprite_template(f720, self.sprites, r0, c0, r1, c1, quality)

    def _match_category_icon(
        self, gray_720: np.ndarray, r0: int, c0: int, r1: int, c1: int
    ) -> Optional[int]:
        cx = int(round((GRID_XS[c0] + GRID_XS[c1 + 1]) / 2))
        cy = int(round((GRID_YS[r0] + GRID_YS[r1 + 1]) / 2))
        patch = gray_720[cy - 16 : cy + 16, cx - 16 : cx + 16]
        if patch.shape != (32, 32) or float(patch.std()) < 12.0:
            return None
        normalized = cv2.normalize(patch, None, 0, 255, cv2.NORM_MINMAX)
        best_cid, best_score = None, 0.0
        for category_id, template in self.templates.items():
            score = float(
                cv2.matchTemplate(normalized, template, cv2.TM_CCOEFF_NORMED).max()
            )
            if score > best_score:
                best_score, best_cid = score, category_id
        return best_cid if best_score > 0.65 else None


def parse_debrief_ground_truth(
    frame_bgr: np.ndarray,
    parser: Optional[BoardVisionParser] = None,
    expected_total: Optional[int] = None,
) -> Optional[DebriefGroundTruth]:
    """Standalone settlement parser for offline scripts."""
    active = parser or BoardVisionParser()
    return active.parse_debrief_ground_truth(frame_bgr, expected_total=expected_total)


class MatchStateTracker:
    """Maintains incremental match state across low-FPS captures."""

    def __init__(self, parser: BoardVisionParser) -> None:
        self.parser = parser
        self.state = MatchState()
        self._last_revealed_count = 0
        self._last_thumb: Optional[np.ndarray] = None
        self._last_right_thumb: Optional[np.ndarray] = None
        self._last_status_thumb: Optional[np.ndarray] = None
        self._last_board_thumb: Optional[np.ndarray] = None
        self.last_changed: bool = True
        self._pending_players: Optional[List[PlayerSlot]] = None
        self._roster_slugs: Tuple[str, ...] = ()
        self._venue_confirmed: bool = False
        self.last_final_parse_ms: float = 0.0
        self._idle_since: Optional[float] = None
        self._seat_ready_since: List[Optional[float]] = [None, None, None, None]
        self._clue_applied: set = set()
        self._final_bid_valid: Dict[int, int] = {}
        self._final_bid_pending: Dict[int, Tuple[int, int]] = {}
        self.accountant = BehaviorAccountant()

    def _reset_final_bid_filter(self) -> None:
        self._final_bid_valid = {}
        self._final_bid_pending = {}

    @staticmethod
    def _final_bid_seat(row: Any) -> int:
        if bool(getattr(row, "is_self", False)):
            return 1
        player = str(getattr(row, "player", "") or "").strip()
        match = re.match(r"^([1-4])\s*[Pp]$", player)
        if match:
            return int(match.group(1))
        match = re.match(r"^([1-4])", player)
        return int(match.group(1)) if match else 0

    @staticmethod
    def _final_bid_venue_bounds(venue: str) -> Tuple[int, int]:
        bounds = {
            "dazhong": (300_000, 50_000),
            "xingui": (4_000_000, 250_000),
            "fuhao": (8_000_000, 500_000),
        }
        return bounds.get(str(venue or "").strip().lower(), (8_000_000, 500_000))

    def _stabilize_final_bid_state(self, final_state: FinalBidState) -> FinalBidState:
        """Cross-frame monotonic + bid-step debounce for verified final bids."""
        cap, step_small = self._final_bid_venue_bounds(self.state.venue)
        ev = max(
            float(self.state.clues.ref_min or 0.0),
            float(self.state.clues.ref_max or 0.0),
        )
        upper_bound = max(cap * 3, int(ev * 3))
        saw_self_row = False
        for row in final_state.rankings or []:
            if not bool(getattr(row, "player_verified", False)):
                continue
            seat = self._final_bid_seat(row)
            if seat <= 0:
                continue
            bid = int(row.bid or 0)
            if bid <= 0:
                continue
            last = self._final_bid_valid.get(seat)
            suspicious = bid > upper_bound
            if not suspicious and last is not None:
                if bid < last:
                    suspicious = True
                elif bid > last and step_small > 0 and (bid - last) % step_small != 0:
                    suspicious = True
            if suspicious:
                pending = self._final_bid_pending.get(seat)
                if pending is not None and pending[0] == bid:
                    count = pending[1] + 1
                else:
                    count = 1
                if count >= 2:
                    self._final_bid_valid[seat] = bid
                    self._final_bid_pending.pop(seat, None)
                    accepted = bid
                else:
                    self._final_bid_pending[seat] = (bid, count)
                    accepted = last if last is not None else 0
            else:
                self._final_bid_valid[seat] = bid
                self._final_bid_pending.pop(seat, None)
                accepted = bid
            row.bid = accepted
            if seat == 1:
                saw_self_row = True
                final_state.my_bid = accepted
        if final_state.rankings and final_state.rank_bid_values:
            if len(final_state.rank_bid_values) == len(final_state.rankings):
                final_state.rank_bid_values = [
                    int(row.bid or 0) for row in final_state.rankings
                ]
        elif saw_self_row and final_state.my_bid is not None:
            final_state.my_bid = int(final_state.my_bid or 0)
        return final_state

    def reset(self) -> None:
        self.state = MatchState()
        self._last_revealed_count = 0
        self._last_thumb = None
        self._last_right_thumb = None
        self._last_status_thumb = None
        self._last_board_thumb = None
        self.last_changed = True
        self._pending_players = None
        self._roster_slugs = ()
        self._last_board_thumb = None
        self._venue_confirmed = False
        self.last_final_parse_ms = 0.0
        self._idle_since = None
        self._seat_ready_since = [None, None, None, None]
        self._clue_applied = set()
        self._reset_final_bid_filter()
        self.accountant.reset()
        self.parser.reset_parser_caches()

    def begin_new_match(self, keep_pending: bool = False) -> None:
        self.state.players = []
        if not keep_pending:
            self._pending_players = None
        self._roster_slugs = ()
        self._last_board_thumb = None
        self._reset_final_bid_filter()

    def set_manual_player(
        self, seat: int, *, slug: str, name: str, threat_level: str, archetype: str
    ) -> PlayerSlot:
        slots = {player.seat: player for player in self.state.players}
        if not slots:
            slots = {i: PlayerSlot(seat=i, is_self=(i == 1)) for i in range(1, 5)}
        slot = slots.get(seat) or PlayerSlot(seat=seat, is_self=(seat == 1))
        slot.character_slug = slug
        slot.character_name = name
        slot.threat_level = threat_level
        slot.archetype = archetype
        slot.avatar_score = 1.0
        slot.manual_locked = True
        slot.warnings = []
        slot.status_text = "手动锁定"
        slots[seat] = slot
        self.state.players = [slots[i] for i in sorted(slots)]
        self._roster_slugs = tuple(
            dict.fromkeys(
                player.character_slug
                for player in self.state.players
                if player.character_slug
            )
        )
        self._pending_players = None
        return slot

    @staticmethod
    def _roster_key(players: List[PlayerSlot]) -> Tuple[str, ...]:
        key = []
        for player in players:
            if player.character_slug:
                key.append(player.character_slug)
            elif player.top_candidates:
                key.append(f"?{player.top_candidates[0].slug}")
            else:
                key.append("")
        return tuple(key)

    @staticmethod
    def _promote_weak_seats(players: List[PlayerSlot]) -> List[PlayerSlot]:
        for player in players:
            if player.character_slug or not player.top_candidates:
                continue
            top = player.top_candidates[0]
            if top.score < AVATAR_WEAK_SCORE:
                continue
            try:
                profile = get_character(top.slug)
            except KeyError as exc:
                _log_vision_failure("tracker.promote_weak_seat", exc, level="DEBUG")
                continue
            player.character_slug = profile.slug
            player.character_name = profile.name
            player.threat_level = profile.threat_level
            player.archetype = profile.archetype
            player.avatar_score = round(float(top.score), 4)
            player.warnings = ["双帧一致后按弱置信接受"]
            if profile.slug == "fioni":
                player.warnings.append("R2~R4 抢拍威胁极高")
            elif profile.threat_level in {"high", "very_high"}:
                player.warnings.append(f"威胁等级 {profile.threat_level}")
        return players

    def _merge_roster(self, candidates: List[PlayerSlot], source: str = "left") -> None:
        if not candidates:
            self._pending_players = None
            return
        pending = self._pending_players
        if pending is None or self._roster_key(pending) != self._roster_key(candidates):
            self._pending_players = candidates
            return
        self._pending_players = None
        self._promote_weak_seats(candidates)
        existing = {player.seat: player for player in self.state.players}
        merged: List[PlayerSlot] = []
        for candidate in candidates:
            current = existing.get(candidate.seat)
            if current is not None and current.character_slug:
                if candidate.character_slug == current.character_slug:
                    if candidate.avatar_score > current.avatar_score:
                        current.avatar_score = candidate.avatar_score
                    current.match_source = (
                        current.match_source or candidate.match_source
                    )
                merged.append(current)
            else:
                merged.append(candidate)
        seen = {player.seat for player in merged}
        for seat, current in existing.items():
            if seat not in seen:
                merged.append(current)
        merged.sort(key=lambda player: player.seat)
        self.state.players = merged
        self._roster_slugs = tuple(
            dict.fromkeys(
                player.character_slug for player in merged if player.character_slug
            )
        )

    def _board_roi_changed(self, frame_bgr: np.ndarray) -> bool:
        if frame_bgr.shape[0] == REF_H and frame_bgr.shape[1] == REF_W:
            f720 = frame_bgr
        else:
            f720 = self.parser._f720(frame_bgr)
        board_roi = f720[95:610, 155:765]
        if board_roi.size == 0:
            return True
        gray = cv2.cvtColor(board_roi, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (96, 80), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        if self._last_board_thumb is None:
            self._last_board_thumb = thumb
            return True
        diff = cv2.absdiff(thumb, self._last_board_thumb)
        if float(np.mean(diff)) >= 1.8 or float(np.percentile(diff, 95)) >= 8.0:
            self._last_board_thumb = thumb
            return True
        return False

    def _frame_changed(self, frame_bgr: np.ndarray) -> bool:
        if frame_bgr.shape[0] == REF_H and frame_bgr.shape[1] == REF_W:
            f720 = frame_bgr
        else:
            f720 = self.parser._f720(frame_bgr)
        roi = f720[75:640, 50:1200].copy()
        thumb = cv2.resize(roi, (64, 36), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        # The right rail carries the clue cards, bid badges and the economy
        # strip; small price/badge updates rarely move the 64x36 whole-board
        # thumb past its threshold, so track it separately.
        track_right = (self.state.phase or "") in (
            "线索购买",
            "线索拍卖",
            "抢拍阶段",
            "",
        )
        right_thumb: Optional[np.ndarray] = None
        if track_right:
            right_roi = f720[95:585, 770:1190]
            if right_roi.size:
                right_thumb = cv2.resize(
                    right_roi, (48, 48), interpolation=cv2.INTER_AREA
                ).astype(np.float32)
        status_roi = f720[95:500, 110:152]
        status_thumb: Optional[np.ndarray] = None
        if status_roi.size:
            status_thumb = cv2.resize(
                status_roi, (16, 48), interpolation=cv2.INTER_AREA
            ).astype(np.float32)

        if self._last_thumb is None:
            self._store_thumbs(thumb, right_thumb, status_thumb)
            return True

        diff_map = np.abs(thumb - self._last_thumb)
        diff = float(diff_map.mean())
        changed_area = float((diff_map > 8.0).mean())
        main_changed = diff >= 1.2 and changed_area >= 0.02

        right_changed = False
        if right_thumb is not None:
            if self._last_right_thumb is None:
                right_changed = True
            else:
                sub_map = np.abs(right_thumb - self._last_right_thumb)
                sub_diff = float(sub_map.mean())
                sub_changed_area = float((sub_map > 8.0).mean())
                right_changed = sub_diff >= 1.0 or sub_changed_area >= 0.008

        status_changed = False
        if status_thumb is not None:
            if self._last_status_thumb is None:
                status_changed = True
            else:
                status_changed = (
                    float(np.abs(status_thumb - self._last_status_thumb).mean()) >= 2.0
                )

        if not (main_changed or right_changed or status_changed):
            return False
        self._store_thumbs(thumb, right_thumb, status_thumb)
        return True

    def _store_thumbs(
        self,
        thumb: Optional[np.ndarray],
        right_thumb: Optional[np.ndarray],
        status_thumb: Optional[np.ndarray],
    ) -> None:
        self._last_thumb = thumb
        self._last_right_thumb = right_thumb
        self._last_status_thumb = status_thumb

    def _refresh_player_head(self, frame_bgr: np.ndarray, now: float) -> None:
        """Read the 1P seat checks and account balance from the header."""
        try:
            self.state.seat_ready = self.parser.parse_seat_ready(frame_bgr)
            for index, ready in enumerate(self.state.seat_ready):
                if ready and self._seat_ready_since[index] is None:
                    self._seat_ready_since[index] = now
                elif not ready:
                    self._seat_ready_since[index] = None
            self.state.seat_ready_elapsed_sec = [
                (now - since) if since is not None else None
                for since in self._seat_ready_since
            ]
        except Exception as exc:
            _log_vision_failure("tracker.seat_ready", exc)
        try:
            balance = self.parser.parse_balance(frame_bgr)
            if balance is not None:
                self.state.player_balance = balance
        except Exception as exc:
            _log_vision_failure("tracker.balance", exc)
        try:
            seat1 = next((p for p in self.state.players if int(p.seat) == 1), None)
            if seat1 is not None and seat1.character_slug:
                self.state.p1_trait_badge = seat1.trait_badge
            elif seat1 is not None:
                badge = self.parser.parse_p1_trait_badge(frame_bgr)
                self.state.p1_trait_badge = badge
                seat1.trait_badge = badge
                if badge:
                    self.parser._fill_slot_from_trait_badge(
                        seat1, badge, allowed_slugs=self._roster_slugs or None
                    )
        except Exception as exc:
            _log_vision_failure("tracker.p1_trait_badge", exc)

    def _apply_purchased_clues(self, offers: Iterable[ClueOffer]) -> None:
        """Re-apply card text once a buy/auction card is actually ours."""
        for offer in offers:
            if not offer.purchased:
                continue
            # A sold auction card is not necessarily ours: the green check can
            # sit on an opponent's win.  Never import their clue text.
            if offer.offer_type == "auction" and offer.current_bidder_seat not in (
                None,
                1,
            ):
                continue
            key = (
                int(self.state.round_num or 0),
                str(offer.offer_type),
                int(offer.card_index),
            )
            if key in self._clue_applied:
                continue
            text = (offer.text or "").strip()
            if not text:
                continue
            applied = getattr(self.parser, "apply_clue_text", None)
            if callable(applied):
                applied(text, self.state.clues)
                self._clue_applied.add(key)

    def _sync_behavior(
        self,
        phase: str,
        offers: Optional[List[ClueOffer]] = None,
        snipe_seat: Optional[int] = None,
    ) -> None:
        seat_chars: List[Optional[str]] = [None, None, None, None]
        for player in self.state.players:
            if 1 <= int(player.seat) <= 4:
                seat_chars[int(player.seat) - 1] = player.character_slug
        kwargs: Dict[str, object] = {
            "round_num": int(self.state.round_num or 0),
            "phase": phase or self.state.phase or "",
            "offers": offers or [],
            "sunk_cost": int(self.state.sunk_cost or 0),
            "seat_characters": seat_chars,
        }
        extra = {
            "snipe_seat": snipe_seat,
            "final_bid_state": self.state.final_bid_state,
            "venue": self.state.venue or "",
        }
        try:
            params = inspect.signature(self.accountant.observe).parameters
        except (TypeError, ValueError) as exc:
            _log_vision_failure("tracker.observe_signature", exc, level="DEBUG")
            params = {}
        accepts_extra = any(
            param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        for name, value in extra.items():
            if accepts_extra or name in params:
                kwargs[name] = value
        self.accountant.observe(**kwargs)  # type: ignore[arg-type]
        self.state.events = list(self.accountant.events)
        self.state.behavior = self.accountant.behavior_rows()

    def update_final(self, frame_bgr: np.ndarray) -> Optional[MatchState]:
        if not self.parser._looks_like_final_panel(frame_bgr):
            return None
        screen_type, round_num, phase, ref_min, ref_max = (
            self.parser.detect_screen_and_header(
                frame_bgr,
                check_debrief=self.state.in_auction,
                skip_ref=True,
                reuse_phase=True,
                reuse_state=(
                    self.state.screen_type or "board",
                    self.state.round_num,
                    self.state.phase,
                ),
            )
        )
        if screen_type in (
            "idle",
            "debrief",
            "matching_confirm",
            "transition",
            "blank",
        ):
            return None
        if not (phase in ("最终拍卖", "出价阶段") or round_num >= 5):
            return None
        now = time.time()
        self.last_changed = True
        self.state.screen_type = screen_type
        self.state.in_auction = True
        if round_num > 0:
            if round_num != self.state.round_num:
                self._reset_final_bid_filter()
            self.state.round_num = round_num
        if phase:
            self.state.phase = phase
        if ref_min is not None:
            self.state.clues.ref_min = ref_min
        if ref_max is not None:
            self.state.clues.ref_max = ref_max
        countdown = None
        try:
            countdown = self.parser.parse_countdown(frame_bgr)
            if countdown is not None:
                self.state.countdown_sec = countdown
        except Exception as exc:
            _log_vision_failure("tracker.final_countdown", exc)
        try:
            t0 = time.perf_counter()
            final_state = self.parser.parse_final_bid_state(
                frame_bgr,
                phase=phase,
                venue=self.state.venue,
                timer_text=f"{countdown:g}" if countdown is not None else None,
            )
            self.last_final_parse_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if final_state is not None:
                self.state.final_bid_state = self._stabilize_final_bid_state(
                    final_state
                )
        except Exception as exc:
            _log_vision_failure("tracker.final_bid_state", exc)
        try:
            sunk = self.parser.parse_sunk_cost(frame_bgr)
            if int(sunk or 0) > self.state.sunk_cost:
                self.state.sunk_cost = int(sunk)
        except Exception as exc:
            _log_vision_failure("tracker.final_sunk_cost", exc)
        try:
            self._refresh_player_head(frame_bgr, now)
        except Exception as exc:
            _log_vision_failure("tracker.final_refresh_head", exc)
        try:
            snipe_seat = None
            if int(self.state.round_num or 0) >= 2 and (self.state.phase or "") in (
                "线索购买",
                "抢拍阶段",
                "公共线索",
                "最终拍卖",
                "出价阶段",
            ):
                snipe_seat = self.parser.parse_snipe_seat(
                    frame_bgr, int(self.state.round_num or 0), self.state.phase or ""
                )
        except Exception as exc:
            _log_vision_failure("tracker.final_snipe_seat", exc)
            snipe_seat = None
        try:
            self._sync_behavior(self.state.phase or "", [], snipe_seat=snipe_seat)
        except Exception as exc:
            _log_vision_failure("tracker.final_sync_behavior", exc)
        self.state.last_updated = now
        return self.state

    def update(self, frame_bgr: np.ndarray) -> MatchState:
        if self.state.in_auction and (
            self.state.phase in ("最终拍卖", "出价阶段") or self.state.round_num >= 5
        ):
            fast_state = self.update_final(frame_bgr)
            if fast_state is not None:
                return fast_state
        now = time.time()
        changed = self._frame_changed(frame_bgr)
        if self.state.in_auction and not changed:
            self.last_changed = False
            self.state.last_updated = now
            return self.state
        self.last_changed = True
        screen_type, round_num, phase, ref_min, ref_max = (
            self.parser.detect_screen_and_header(frame_bgr, check_debrief=True)
        )
        if screen_type in ("transition", "blank"):
            self._idle_since = None
            self.last_changed = False
            self.state.last_updated = now
            return self.state
        if screen_type == "idle":
            if self._idle_since is None:
                self._idle_since = now
            if now - self._idle_since >= 5.0 and (
                self.state.in_auction
                or self.state.board_items
                or self.state.players
                or self.state.debrief is not None
            ):
                venue = self.state.venue
                confirmed = self._venue_confirmed
                self.reset()
                if confirmed:
                    self.state.venue = venue
            self.state.screen_type = "idle"
            self.state.in_auction = False
            self.last_final_parse_ms = 0.0
            self.state.last_updated = now
            return self.state
        self._idle_since = None
        if screen_type == "debrief":
            entering = self.state.screen_type != "debrief"
            self.state.screen_type = "debrief"
            self.state.in_auction = False
            self.last_final_parse_ms = 0.0
            self.state.final_bid_state = None
            self.state.round_offers = []
            self.state.early_bid_cost = None
            self.state.countdown_sec = None
            self.state.phase = "结算"
            self._venue_confirmed = False
            if entering:
                self.state.debrief = None
                self._reset_final_bid_filter()
                self.parser.reset_debrief_stability()
            try:
                current = self.state.debrief
                if (
                    current is None
                    or not current.is_complete
                    or not current.quality_counts
                ):
                    gt = self.parser.parse_debrief_ground_truth(
                        frame_bgr, expected_total=self.state.clues.total_items
                    )
                    if gt is not None:
                        self.state.debrief = gt
            except Exception as exc:
                _log_vision_failure("tracker.debrief_ground_truth", exc)
            self.state.last_updated = now
            return self.state
        if screen_type == "matching_confirm":
            entering = self.state.screen_type != "matching_confirm"
            self.state.screen_type = "matching_confirm"
            self.state.in_auction = False
            self.last_final_parse_ms = 0.0
            self.state.round_num = 0
            self.state.phase = ""
            self.state.board_items = []
            self.state.round_offers = []
            self.state.final_bid_state = None
            self.state.sunk_cost = 0
            self.state.early_bid_cost = None
            self.state.p1_trait_badge = ""
            self.state.countdown_sec = None
            self.state.clues = AggregateClues()
            self.state.debrief = None
            self._last_revealed_count = 0
            if entering:
                self.state.players = []
                self._roster_slugs = ()
                self._last_board_thumb = None
                self._pending_players = None
                self._reset_final_bid_filter()
                invalidate = getattr(self.parser, "invalidate_hud_cache", None)
                if callable(invalidate):
                    invalidate()
            venue = self.parser.parse_venue(frame_bgr)
            if venue:
                self.state.venue = venue
            self._venue_confirmed = bool(venue)
            if not any(player.manual_locked for player in self.state.players):
                try:
                    candidates = self.parser.match_players(frame_bgr)
                except Exception as exc:
                    _log_vision_failure("tracker.confirm_match_players", exc)
                    candidates = []
                self._merge_roster(candidates, source="confirm")
            self.state.last_updated = now
            return self.state
        prev_round = self.state.round_num
        if self.state.screen_type == "debrief" or (
            round_num == 1 and self.state.round_num >= 2
        ):
            self.reset()
        self.state.in_auction = True
        self.state.screen_type = screen_type
        if round_num > 0:
            self.state.round_num = round_num
        if phase:
            self.state.phase = phase
        if ref_min is not None:
            self.state.clues.ref_min = ref_min
        if ref_max is not None:
            self.state.clues.ref_max = ref_max
        if round_num > 0 and round_num != prev_round:
            self.state.round_offers = []
            self.state.final_bid_state = None
            self.state.early_bid_cost = None
            self._last_revealed_count = 0
            self._last_board_thumb = None
            self.parser.reset_offer_timer_history()
            self._clue_applied.clear()
            self._reset_final_bid_filter()
        if phase and phase not in ("最终拍卖", "出价阶段") and round_num < 5:
            self.state.final_bid_state = None
        try:
            countdown = self.parser.parse_countdown(frame_bgr)
            if countdown is not None:
                self.state.countdown_sec = countdown
        except Exception as exc:
            _log_vision_failure("tracker.countdown", exc)
        if phase in ("线索购买", "线索拍卖"):
            offer_type = "auction" if phase == "线索拍卖" else "buy"
            try:
                offers = self.parser.parse_round_offers(frame_bgr, offer_type)
                if offers:
                    self.state.round_offers = offers
                    self._apply_purchased_clues(offers)
                    if not self._venue_confirmed:
                        inferred = infer_venue_from_offers(offers, self.parser.roi)
                        if inferred:
                            self.state.venue = inferred
            except Exception as exc:
                _log_vision_failure("tracker.round_offers", exc)
        if phase in ("最终拍卖", "出价阶段") or round_num >= 5:
            try:
                t0 = time.perf_counter()
                final_state = self.parser.parse_final_bid_state(
                    frame_bgr,
                    phase=phase,
                    venue=self.state.venue,
                    timer_text=f"{countdown:g}" if countdown is not None else None,
                )
                self.last_final_parse_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if final_state is not None:
                    self.state.final_bid_state = self._stabilize_final_bid_state(
                        final_state
                    )
            except Exception as exc:
                _log_vision_failure("tracker.final_bid_state", exc)
        if screen_type == "board" and self.parser.is_board_complete(frame_bgr):
            board_changed = self._board_roi_changed(frame_bgr)
            if (not self.state.board_items) or board_changed:
                board_items = self.parser.parse_board(frame_bgr)
                if len(board_items) >= max(0, self._last_revealed_count - 2):
                    self.state.parse_confidence = "high"
                    self.state.parse_warnings = []
                    self.state.dropped_blobs = 0
                    self.state.dropped_blob_details = []
                    self.state.suspect_items = 0
                    self.state.board_items = board_items
                    self._last_revealed_count = len(board_items)
                    apply_parse_gate(
                        self.state,
                        evaluate_parse_gate_impl(board_items, self.state.clues),
                    )
            try:
                sunk = self.parser.parse_sunk_cost(frame_bgr)
                if sunk > 0:
                    self.state.sunk_cost = sunk
            except Exception as exc:
                _log_vision_failure("tracker.sunk_cost", exc)
            try:
                self.state.early_bid_cost = self.parser.parse_early_bid_cost(frame_bgr)
            except Exception as exc:
                _log_vision_failure("tracker.early_bid_cost", exc)
            if (round_num == 1 or not self.state.players) and not any(
                player.manual_locked for player in self.state.players
            ):
                try:
                    candidates = self.parser.match_players(
                        frame_bgr,
                        prefer_left=True,
                        allowed_slugs=self._roster_slugs or None,
                    )
                except Exception as exc:
                    _log_vision_failure("tracker.left_match_players", exc)
                    candidates = []
                self._merge_roster(candidates, source="left")
        if screen_type == "clue_table":
            self.parser.parse_clue_table(frame_bgr, self.state.clues)
        elif screen_type == "clue_log":
            self.parser.parse_clue_texts(
                frame_bgr, self.state.clues, (710, 100, 1210, 620)
            )
        elif screen_type == "board" and phase in ("公共线索", "抢拍阶段"):
            self.parser.parse_clue_texts(
                frame_bgr, self.state.clues, (870, 150, 1180, 320)
            )
        try:
            self._refresh_player_head(frame_bgr, now)
        except Exception as exc:
            _log_vision_failure("tracker.refresh_player_head", exc)
        try:
            tracked = (
                self.state.round_offers
                if phase in ("线索购买", "线索拍卖", "抢拍阶段")
                else []
            )
            snipe_seat: Optional[int] = None
            if int(self.state.round_num or 0) >= 2 and phase in (
                "线索购买",
                "抢拍阶段",
                "公共线索",
                "最终拍卖",
                "出价阶段",
            ):
                try:
                    snipe_seat = self.parser.parse_snipe_seat(
                        frame_bgr, int(self.state.round_num or 0), phase or ""
                    )
                except Exception as exc:
                    _log_vision_failure("tracker.snipe_seat", exc)
                    snipe_seat = None
            self._sync_behavior(phase or "", tracked, snipe_seat=snipe_seat)
        except Exception as exc:
            _log_vision_failure("tracker.sync_behavior", exc)
        self.state.last_updated = now
        return self.state
