"""Jev System 1: CPU-only ONNX inference wrapper for the distilled student model.

The model is intentionally tiny (``payload`` shape ``state_vec[1,1,64]`` and
``query_vecs[1,3,16]``).  It runs on the ONNX Runtime CPU execution provider
with two intra-op threads, so the desktop advisor never reserves VRAM and the
cold path stays far below the 30 ms HUD budget.

Everything here degrades gracefully: a missing model, a broken ONNX runtime
install or a failed session simply leaves ``available`` false and ``infer()``
returns ``None`` so the caller can fall back to System 2.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from zzz_auction.jev_features import encode_snapshot, encode_snapshot_v6

MODEL_RELATIVE_PATH = Path("data") / "models" / "jev_student_int8.onnx"
MODEL_ENV_OVERRIDE = "ZZZ_JEV_MODEL_PATH"
BUCKET_COUNT = 10
MAX_CACHE_ENTRIES = 128
LATENCY_BUDGET_MS = 30.0

# A decision is "五五开" when a per-card positive-net probability or the top
# score bucket lands in this band.  System 1 must not be trusted there.
AMBIGUOUS_LOW = 0.45
AMBIGUOUS_HIGH = 0.55
AMBIGUITY_SCORE_MARGIN = 0.03


def _as_dict(obj: Any) -> Mapping[str, Any]:
    if isinstance(obj, Mapping):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return {}


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _stable_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return repr(value)


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    shifted = values - float(np.max(values))
    exp = np.exp(shifted)
    total = float(np.sum(exp))
    if not np.isfinite(total) or total <= 0.0:
        return np.zeros(values.size, dtype=np.float64)
    return exp / total


def _clip_prob(value: Any) -> float:
    return max(0.0, min(1.0, _as_float(value)))


def resolve_model_path(model_path: Optional[Path] = None) -> Path:
    """Resolve the Jev model for source runs and PyInstaller builds.

    Search order deliberately mirrors :func:`zzz_auction.paths.resource_root`:
    the executable directory first (``--onedir`` puts the copied ``data/``
    beside the exe), then ``sys._MEIPASS`` (``--onefile`` extraction), then the
    repository root in an editable run.
    """
    if model_path is not None:
        return Path(model_path).expanduser()
    env_path = os.environ.get(MODEL_ENV_OVERRIDE)
    if env_path:
        return Path(env_path).expanduser()

    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / MODEL_RELATIVE_PATH)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / MODEL_RELATIVE_PATH)
    candidates.append(Path(__file__).resolve().parents[2] / MODEL_RELATIVE_PATH)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]


@dataclass(frozen=True)
class JevPrediction:
    """Parsed System 1 output (all probabilities are plain Python floats)."""

    score_probs: Tuple[float, ...]
    choice_probs: Tuple[float, ...]
    score_expected: float
    choice_expected: float
    card_positive_prob: Tuple[float, ...]
    card_opponent_snipe_prob: Tuple[float, ...]
    card_expected_positive_net: Tuple[float, ...]
    confidence: float
    is_ambiguous: bool
    latency_ms: float
    cached: bool
    ref_min: float
    ref_max: float
    head_confidences: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _valuation_interval(snapshot: Mapping[str, Any]) -> Tuple[float, float]:
    ref_min = _as_float(snapshot.get("ref_min"))
    ref_max = _as_float(snapshot.get("ref_max"))
    if ref_max > ref_min and ref_max > 0.0:
        return ref_min, ref_max

    # The runtime packet normally carries the clue-table interval, but a test
    # or a degraded frame may not.  Derive a harmless fallback from observable
    # prices so parsing never divides by zero.
    board = _as_dict(snapshot.get("board_summary") or {})
    known = _as_float(board.get("known_value"))
    prices: list[float] = []
    for raw_offer in snapshot.get("clue_offers") or []:
        offer = _as_dict(raw_offer)
        prices.append(_as_float(offer.get("current_bid")))
        prices.append(_as_float(offer.get("price")))
    fallback_max = max([known, *prices, 1_000_000.0])
    return 0.0, max(1.0, fallback_max * 2.0)


def _bucket_centers(ref_min: float, ref_max: float) -> np.ndarray:
    span = max(1.0, ref_max - ref_min)
    indices = np.arange(BUCKET_COUNT, dtype=np.float64)
    return ref_min + (indices + 0.5) * span / BUCKET_COUNT


def _expected_amount(probs: np.ndarray, centers: np.ndarray) -> float:
    if probs.size != centers.size:
        return 0.0
    return float(np.sum(probs * centers))


def _head_confidence(probs: Sequence[float]) -> float:
    if len(probs) == 0:
        return 0.0
    ordered = sorted((max(0.0, float(p)) for p in probs), reverse=True)
    top = ordered[0]
    margin = top - ordered[1] if len(ordered) > 1 else top
    return max(0.0, min(1.0, top + max(0.0, margin)))


def _card_confidence(values: Sequence[float]) -> float:
    if len(values) == 0:
        return 0.0
    return sum(max(float(v), 1.0 - float(v)) for v in values) / len(values)


def _state_signature(
    snapshot: Mapping[str, Any],
    protocol_version: str = "v3",
) -> Tuple[Any, ...]:
    """Round/phase/cost/known-value/offers/events fingerprint for the cache."""
    board = _as_dict(snapshot.get("board_summary") or {})
    base: Tuple[Any, ...] = (
        protocol_version,
        int(_as_float(snapshot.get("round_num"))),
        str(snapshot.get("phase") or ""),
        int(_as_float(snapshot.get("sunk_cost"))),
        int(_as_float(board.get("known_value"))),
        int(_as_float(snapshot.get("ref_min"))),
        int(_as_float(snapshot.get("ref_max"))),
        _stable_json(list(snapshot.get("clue_offers") or [])),
        _stable_json(list(snapshot.get("recent_events") or [])),
    )
    if protocol_version != "v3":
        return base + (
            _stable_json(snapshot.get("opponent_posteriors") or {}),
            _stable_json(snapshot.get("s2_quantiles") or {}),
            _stable_json(snapshot.get("board_grid") or []),
        )
    return base


class JevInferenceEngine:
    """Lazily loaded, cached System 1 ONNX session."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        intra_op_threads: int = 2,
    ) -> None:
        self.model_path = resolve_model_path(model_path)
        self.intra_op_threads = max(1, int(intra_op_threads))
        self._session: Any = None
        self._error: Optional[str] = None
        self._protocol: str = "v3"
        self._input_names: Tuple[str, ...] = ("state_vec", "query_vecs")
        self._cache: "OrderedDict[Tuple[Any, ...], JevPrediction]" = OrderedDict()
        self._lock = threading.Lock()
        self._load()

    # ---------------------------------------------------------------- loading
    def _load(self) -> None:
        if not self.model_path.is_file():
            self._error = f"model not found: {self.model_path}"
            return
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = self.intra_op_threads
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            if "CPUExecutionProvider" not in session.get_providers():
                raise RuntimeError(
                    "CPUExecutionProvider unavailable: "
                    + ", ".join(session.get_providers())
                )
            self._session = session
            self._protocol, self._input_names = self._detect_signature(session)
            # Warm the kernels so the first HUD frame is not the slow one.
            session.run(None, self._build_feed({}, warmup=True))
        except Exception as exc:  # noqa: BLE001 - degradation must be total
            self._session = None
            self._error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _detect_signature(session: Any) -> Tuple[str, Tuple[str, ...]]:
        inputs = list(session.get_inputs() or [])
        names = tuple(str(inp.name) for inp in inputs)
        if len(inputs) == 1:
            return "v6_lgbm", names
        shapes = {str(inp.name): list(inp.shape or []) for inp in inputs}
        st_shape = shapes.get("state_vec") or []
        st_dim = st_shape[-1] if st_shape else 64
        if "board_grid" in shapes or st_dim == 96:
            return "v6_dual", names
        return "v3", names

    def _build_feed(
        self,
        packet: Any,
        *,
        warmup: bool = False,
    ) -> Dict[str, np.ndarray]:
        if self._protocol == "v3":
            if warmup:
                return {
                    "state_vec": np.zeros((1, 1, 64), dtype=np.float32),
                    "query_vecs": np.zeros((1, 3, 16), dtype=np.float32),
                }
            state_vec, query_vecs = encode_snapshot(packet)
            return {
                "state_vec": np.asarray(state_vec, dtype=np.float32),
                "query_vecs": np.asarray(query_vecs, dtype=np.float32),
            }

        enc = encode_snapshot_v6({} if warmup else packet)
        if self._protocol == "v6_lgbm":
            inp_name = self._input_names[0] if self._input_names else "float_input"
            return {inp_name: enc["flat_vec"]}

        feed: Dict[str, np.ndarray] = {}
        for name in self._input_names:
            if name in enc:
                feed[name] = enc[name]
        if not feed:
            feed["state_vec"] = enc["state_vec"]
            feed["query_vecs"] = enc["query_vecs"]
        return feed

    @property
    def protocol(self) -> str:
        return self._protocol

    @property
    def available(self) -> bool:
        return self._session is not None

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def providers(self) -> Tuple[str, ...]:
        if self._session is None:
            return ()
        return tuple(self._session.get_providers())

    # -------------------------------------------------------------- inference
    def infer(self, packet: Any) -> Optional[JevPrediction]:
        if self._session is None:
            return None
        snapshot = _as_dict(packet)
        signature = _state_signature(snapshot, self._protocol)

        with self._lock:
            cached = self._cache.get(signature)
            if cached is not None:
                self._cache.move_to_end(signature)
                return replace(cached, cached=True, latency_ms=0.0)

            started = time.perf_counter()
            try:
                feed = self._build_feed(packet, warmup=False)
                raw = self._session.run(None, feed)
                latency_ms = (time.perf_counter() - started) * 1000.0
                prediction = self._parse_outputs(raw, snapshot, latency_ms)
            except Exception as exc:  # noqa: BLE001 - never crash the HUD
                self._error = f"inference failed: {type(exc).__name__}: {exc}"
                return None

            self._cache[signature] = prediction
            while len(self._cache) > MAX_CACHE_ENTRIES:
                self._cache.popitem(last=False)
            return prediction

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def _parse_outputs(
        self,
        raw: Sequence[np.ndarray],
        snapshot: Mapping[str, Any],
        latency_ms: float,
    ) -> JevPrediction:
        outputs = [np.asarray(item, dtype=np.float64) for item in raw]
        while len(outputs) < 3:
            outputs.append(np.zeros(10, dtype=np.float64))

        noul = outputs[0].reshape(-1, 2)
        score_probs = _softmax(outputs[1])
        choice_probs = _softmax(outputs[2])
        ref_min, ref_max = _valuation_interval(snapshot)
        centers = _bucket_centers(ref_min, ref_max)

        score_expected = _expected_amount(score_probs, centers)
        choice_expected = _expected_amount(choice_probs, centers)

        card_positive = [_clip_prob(row[0]) for row in noul[:3]]
        card_snipe = [_clip_prob(row[1]) if row.size > 1 else 0.0 for row in noul[:3]]
        while len(card_positive) < 3:
            card_positive.append(0.0)
            card_snipe.append(0.0)

        offers = [_as_dict(item) for item in snapshot.get("clue_offers") or []]
        expected_positive_net: list[float] = []
        for index in range(3):
            offer = offers[index] if index < len(offers) else {}
            bid = _as_float(offer.get("current_bid"))
            if bid <= 0.0:
                bid = _as_float(offer.get("price"))
            gain = max(0.0, score_expected - bid)
            expected_positive_net.append(round(card_positive[index] * gain, 2))

        head_confidences = {
            "score": round(_head_confidence(score_probs), 4),
            "choice": round(_head_confidence(choice_probs), 4),
            "cards": round(_card_confidence(card_positive), 4),
        }
        confidence = max(head_confidences.values())

        ordered_scores = sorted((float(p) for p in score_probs), reverse=True)
        score_margin = (
            ordered_scores[0] - ordered_scores[1] if len(ordered_scores) > 1 else 1.0
        )
        ordered_cards = sorted((float(p) for p in card_positive), reverse=True)
        top_card = ordered_cards[0] if ordered_cards else 0.5
        card_margin = (
            ordered_cards[0] - ordered_cards[1] if len(ordered_cards) > 1 else 0.0
        )
        card_ambiguous = bool(
            AMBIGUOUS_LOW <= top_card <= AMBIGUOUS_HIGH and card_margin < 0.08
        )
        is_ambiguous = bool(card_ambiguous or score_margin < AMBIGUITY_SCORE_MARGIN)

        return JevPrediction(
            score_probs=tuple(round(float(p), 6) for p in score_probs),
            choice_probs=tuple(round(float(p), 6) for p in choice_probs),
            score_expected=round(score_expected, 2),
            choice_expected=round(choice_expected, 2),
            card_positive_prob=tuple(round(float(p), 6) for p in card_positive),
            card_opponent_snipe_prob=tuple(round(float(p), 6) for p in card_snipe),
            card_expected_positive_net=tuple(expected_positive_net),
            confidence=round(float(confidence), 4),
            is_ambiguous=is_ambiguous,
            latency_ms=round(float(latency_ms), 3),
            cached=False,
            ref_min=round(float(ref_min), 2),
            ref_max=round(float(ref_max), 2),
            head_confidences=head_confidences,
        )


_ENGINE_LOCK = threading.Lock()
_ENGINE: Optional[JevInferenceEngine] = None


def get_engine(force_reload: bool = False) -> Optional[JevInferenceEngine]:
    """Return the process-wide engine, or ``None`` when loading failed."""
    global _ENGINE
    with _ENGINE_LOCK:
        if force_reload or _ENGINE is None:
            _ENGINE = JevInferenceEngine()
        return _ENGINE


def reset_engine() -> None:
    """Drop the singleton (used by tests and after replacing the model file)."""
    global _ENGINE
    with _ENGINE_LOCK:
        _ENGINE = None


def predict_snapshot(packet: Any) -> Optional[JevPrediction]:
    """System 1 convenience entry point; returns ``None`` on any failure."""
    engine = get_engine()
    if engine is None:
        return None
    return engine.infer(packet)
