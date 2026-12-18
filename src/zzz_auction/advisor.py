from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .characters import (
    CharacterConstraints,
    CharacterProfile,
    derive_constraints,
    get_character,
    load_characters,
    self_character,
)
from .models import (
    CATEGORY_NAMES,
    QUALITY_LABELS,
    BoardItem,
    ClueOffer,
    FinalBidState,
    ItemEstimate,
    MatchState,
    PredictionResult,
)
from .policy import (
    LARGE_OUTLINE_SHAPE_SET,
    OUTLINE_RISK_MIN_SCORE,
    THREAT_RANK,
    OutlineRiskSummary,
    SnipeDecision,
    SystemRoute,
    VenueEconomics,
    _leader_bid,
    _my_rank,
    clue_lock_opportunity_cost,
    clue_max_wtp,
    clue_pool_information_factor,
    expected_dividend,
    infer_opponent_info,
    load_venue_economics,
    plan_final_bid,
    resolve_system_route,
    should_snipe,
    summarize_outline_risk,
)
from .ppg_policy import (
    predict_auction_shadow,
    predict_buy_shadow,
    predict_final_bid_shadow,
    predict_snipe_shadow,
)

VENUE_LABELS = {"dazhong": "大众场", "xingui": "新贵场", "fuhao": "富豪场"}
SNIPE_DECISION_LABELS = {
    "rush": "建议抢拍",
    "wait": "观望抢拍",
    "avoid": "放弃抢拍",
}
SNIPE_DECISION_REASONS = {
    "rush": "期望收益高于抢拍成本，可主动截断本轮线索拍卖。",
    "wait": "收益与成本接近，先观察对手是否先发起抢拍。",
    "avoid": "抢拍成本高于当前期望收益，保留资金进入最终拍卖。",
}


def snipe_decision_label(decision: SnipeDecision) -> Dict[str, str]:
    """Turn the precise snipe EV model into one of three readable verdicts.

    The underlying ``should_snipe`` economics stay untouched; this only adds a
    presentation layer so the console/HUD can show 建议/观望/放弃 at a glance.
    """
    cost = max(float(decision.cost or 0.0), 1.0)
    expected = float(decision.expected_value or 0.0)
    if decision.should_snipe and decision.success_probability >= 0.5:
        key = "rush"
    elif decision.should_snipe or expected > -0.15 * cost:
        key = "wait"
    else:
        key = "avoid"
    tone = {"rush": "good", "wait": "warn", "avoid": "bad"}[key]
    return {
        "decision": key,
        "label": SNIPE_DECISION_LABELS[key],
        "reason_short": SNIPE_DECISION_REASONS[key],
        "tone": tone,
    }


def _profile_for_state(state: MatchState) -> Optional[CharacterProfile]:
    try:
        return self_character(state)
    except Exception:
        return None


def _constraints_for_state(state: MatchState) -> CharacterConstraints:
    profile = _profile_for_state(state)
    if profile is None:
        return CharacterConstraints()
    return derive_constraints(profile, max(1, state.round_num), state.clues.raw_texts)


OUTLINE_CLUE_DEDUP_FACTOR = 0.55


def _outline_text_without_stat_rows(text: str) -> str:
    """Drop StatRow phrases before checking for a true outline reveal.

    “总占格/占格恰好为?格” is a by-cell-size statistical clue, not a board
    outline reveal, and must never trigger the outline EIG boost.
    """
    cleaned = str(text or "")
    for token in ("总占格", "占格恰好"):
        cleaned = cleaned.replace(token, "")
    return cleaned


def _is_outline_reveal(offer: ClueOffer) -> bool:
    raw = str(offer.text or "").strip()
    cleaned = _outline_text_without_stat_rows(raw)
    if any(keyword in cleaned for keyword in ("轮廓", "外形", "形状")):
        return True
    # A shape-only card type with no stat text is also a shape reveal.
    if not raw and offer.shape is not None:
        return True
    return False


def _offer_category_id(offer: ClueOffer) -> Optional[int]:
    if offer.category_id:
        return int(offer.category_id)
    text = str(offer.text or "")
    for category_id, name in CATEGORY_NAMES.items():
        if name and (name in text or name[:2] in text):
            return int(category_id)
    return None


def _estimate_for_item(
    prediction: PredictionResult, item: BoardItem
) -> Optional[ItemEstimate]:
    for estimate in prediction.item_estimates or []:
        if (
            int(estimate.r0),
            int(estimate.c0),
            int(estimate.r1),
            int(estimate.c1),
            bool(estimate.has_outline),
        ) == (
            int(item.r0),
            int(item.c0),
            int(item.r1),
            int(item.c1),
            bool(item.has_outline),
        ):
            return estimate
    return None


def _outline_board_metrics(
    state: MatchState, prediction: PredictionResult
) -> Dict[str, float]:
    dashed_count = 0
    dashed_high_star_ambiguous = 0
    grey_big_count = 0
    grey_big_value_spread = 0.0
    for item in state.board_items or []:
        estimate = _estimate_for_item(prediction, item)
        if not bool(item.has_outline):
            dashed_count += 1
            quality = int(item.quality or (estimate.quality if estimate else 0) or 0)
            high_star = quality in (4, 5)
            if high_star and estimate is not None:
                shapes = list(getattr(estimate, "allowed_shapes", []) or [])
                has_large_shape = any(
                    (int(shape[0]), int(shape[1])) in LARGE_OUTLINE_SHAPE_SET
                    for shape in shapes
                    if isinstance(shape, (tuple, list)) and len(shape) >= 2
                )
                if has_large_shape or int(estimate.candidate_count or 0) >= 2:
                    dashed_high_star_ambiguous += 1
        elif item.quality is None and item.cells >= 4:
            grey_big_count += 1
            if estimate is not None:
                grey_big_value_spread += max(
                    0.0, float(estimate.max_value) - float(estimate.min_value)
                )
    return {
        "dashed_count": float(dashed_count),
        "dashed_high_star_ambiguous": float(dashed_high_star_ambiguous),
        "grey_big_count": float(grey_big_count),
        "grey_big_value_spread": grey_big_value_spread,
        "unknown_cells": max(0.0, float(prediction.unknown_cells or 0.0)),
    }


def _outline_dedup_notes(
    state: MatchState,
    offer: ClueOffer,
    constraints: CharacterConstraints,
) -> List[str]:
    profile = _profile_for_state(state)
    slug = profile.slug if profile else None
    if slug is None:
        return []
    notes: List[str] = []
    quality = int(offer.quality) if offer.quality else None
    category_id = _offer_category_id(offer)
    round_num = max(1, int(state.round_num))

    if slug == "nicole" and round_num >= 3:
        notes.append("妮可临近/已到 R4，轮廓透视已覆盖盘面；重复轮廓线索边际价值下降")
    if slug == "miyabi" and quality is not None:
        revealed_until = min(3, round_num)
        if quality <= revealed_until:
            notes.append(
                f"星见雅 R{round_num} 已排空并揭示 "
                f"{QUALITY_LABELS.get(quality, '?')} 品质轮廓，重复线索边际价值下降"
            )
    if slug in {"nangongyu", "ellen", "yeshunguang"} and category_id is not None:
        category_name = CATEGORY_NAMES.get(category_id, str(category_id))
        character_name = (
            profile.name
            if profile and profile.name
            else {"nangongyu": "南宫羽", "ellen": "艾莲", "yeshunguang": "叶瞬光"}.get(
                slug, slug
            )
        )
        if category_id in constraints.exhausted_categories:
            notes.append(
                f"{character_name} 已揭示{category_name}轮廓，重复轮廓线索边际价值下降"
            )
        elif slug == "nangongyu" and category_id in (
            constraints.grey_allowed_categories or set()
        ):
            notes.append(
                f"南宫羽灰框已揭示{category_name}轮廓，重复轮廓线索边际价值下降"
            )
    return notes


def _outline_clue_eig(
    state: MatchState,
    prediction: PredictionResult,
    offer: ClueOffer,
    constraints: CharacterConstraints,
) -> tuple[float, List[str]]:
    if not _is_outline_reveal(offer):
        return 0.0, []
    metrics = _outline_board_metrics(state, prediction)
    unknown_cells = metrics["unknown_cells"]
    density = min(1.0, unknown_cells / 60.0)
    high_factor = min(1.0, metrics["dashed_high_star_ambiguous"] / 2.0)
    grey_factor = min(1.0, metrics["grey_big_count"] / 2.0)
    eig = (
        240_000.0 * density
        + 50_000.0 * metrics["dashed_count"]
        + 90_000.0 * metrics["dashed_high_star_ambiguous"]
        + 100_000.0 * metrics["grey_big_count"]
        + 30_000.0 * high_factor
        + 30_000.0 * grey_factor
        + min(180_000.0, metrics["grey_big_value_spread"] * 0.04)
    )
    notes: List[str] = []
    if (
        metrics["dashed_count"]
        or metrics["dashed_high_star_ambiguous"]
        or metrics["grey_big_count"]
        or unknown_cells >= 12
    ):
        notes.append(
            f"轮廓揭示：未显露约 {unknown_cells:.0f} 格，"
            f"虚线 {metrics['dashed_count']:.0f}，"
            f"高星多格歧义 {metrics['dashed_high_star_ambiguous']:.0f}，"
            f"未定大灰框 {metrics['grey_big_count']:.0f}"
        )
    else:
        notes.append("轮廓揭示：盘面已基本显形，边际信息有限")
    dedup_notes = _outline_dedup_notes(state, offer, constraints)
    if dedup_notes:
        eig *= OUTLINE_CLUE_DEDUP_FACTOR
        notes.extend(dedup_notes)
    if eig > 0:
        notes.insert(0, f"轮廓类线索 EIG +{eig:,.0f}")
    return eig, notes


def _structured_clue_eig(
    state: MatchState,
    prediction: PredictionResult,
    offer: ClueOffer,
    constraints: CharacterConstraints,
) -> tuple[float, List[str]]:
    """Value a clue from its parsed scope/dims against the current board gaps.

    ``_outline_clue_eig`` already prices pure outline reveals; this layer prices
    the quality / category / cell-size dimensions and applies the "already
    exhausted by my own character skill" discount.
    """
    dims = [d for d in (getattr(offer, "reveal_dims", []) or []) if d]
    if not dims:
        text = str(offer.text or "")
        if "完整信息" in text or "详细信息" in text:
            dims = ["full"]
        else:
            if "轮廓" in text:
                dims.append("outline")
            if any(w in text for w in ("品质", "星级", "稀有度")):
                dims.append("quality")
            if any(w in text for w in ("品类", "类别", "类型")):
                dims.append("category")
            if any(w in text for w in ("尺寸", "大小", "格数", "占地", "形状")):
                dims.append("cell_size")
            if any(
                w in text for w in ("总价值", "总价", "合计价值", "价值合计", "总金额")
            ):
                dims.append("total_value")
            if any(w in text for w in ("平均", "均价", "AVG")):
                dims.append("avg_value")
            if any(w in text for w in ("总占格", "占格总数", "总格数", "占格数总计")):
                if "cell_size" in dims:
                    dims.remove("cell_size")
                dims.append("total_cells")
            if any(w in text for w in ("总件数", "件数", "数量", "个数", "藏品数")):
                dims.append("count")
    if not dims:
        return 0.0, []

    metrics = _outline_board_metrics(state, prediction)
    unknown_cells = metrics["unknown_cells"]
    scope = getattr(offer, "target_scope", "unknown") or "unknown"
    count = int(getattr(offer, "reveal_count", 0) or 0)
    total_items = max(1, int(state.clues.total_items or 0))

    base = {
        "quality": 55_000.0,
        "category": 70_000.0,
        "outline": 110_000.0,
        "cell_size": 85_000.0,
        "count": 45_000.0,
        "total_value": 75_000.0,
        "avg_value": 60_000.0,
        "total_cells": 70_000.0,
        "full": 190_000.0,
    }
    value = 0.0
    notes: List[str] = []
    outline_already = _is_outline_reveal(offer)
    for dim in dims:
        if dim == "outline" and outline_already:
            continue  # already priced by _outline_clue_eig
        value += base.get(dim, 0.0)

    if scope == "specific_quality" and offer.target_value:
        label = str(offer.target_value).upper().rstrip("★☆")
        quality_id = next(
            (qid for qid, qlabel in QUALITY_LABELS.items() if qlabel == label), None
        )
        if quality_id is None and label.isdigit():
            quality_id = int(label)
        if quality_id is not None:
            if quality_id in constraints.exhausted_qualities:
                value *= 0.15
                notes.append(
                    f"{_quality_label(quality_id)} 品质已被角色技能排空，线索边际价值极低"
                )
            elif quality_id >= 4:
                value *= 1.15
    elif scope == "specific_category" and offer.target_value:
        try:
            category_id = int(offer.target_value)
        except (TypeError, ValueError):
            category_id = _offer_category_id(offer) or 0
        if category_id and category_id in constraints.exhausted_categories:
            value *= 0.15
            notes.append(
                f"{CATEGORY_NAMES.get(category_id, category_id)} 品类已被角色技能揭示，重复线索价值低"
            )
        elif category_id:
            value *= 1.10
    elif scope == "highest_quality":
        value *= 1.0 + 0.30 * min(1.0, metrics["dashed_high_star_ambiguous"] / 2.0)
        notes.append("最高品质线索：直接压缩盘面高星不确定性")
    elif scope == "specific_size":
        area = offer.target_value
        if isinstance(area, str):
            try:
                area = int(area)
            except ValueError:
                area = None
        if area and str(area) in (state.clues.by_cell_size or {}):
            value *= 0.5
            notes.append(f"{area} 格藏品已部分显形，尺寸线索折价")
        else:
            value *= 1.10
    elif scope == "random":
        value *= 0.85

    if count > 0:
        if count >= 99:
            coverage = 1.0
        else:
            coverage = min(1.0, count / max(1.0, total_items * 0.5))
        value *= 0.55 + 0.45 * coverage
        if count >= 3:
            notes.append(f"一次揭示 {count} 件，覆盖率提升")
    if not value:
        return 0.0, notes
    density = min(1.0, unknown_cells / 60.0)
    value *= 0.65 + 0.35 * density
    value = min(420_000.0, value)
    notes.insert(0, f"结构化线索 EIG +{value:,.0f}")
    return value, notes


def _quality_label(quality: Optional[int]) -> str:
    if quality is None:
        return "?"
    return QUALITY_LABELS.get(int(quality), f"{int(quality)}★")


def _clue_novelty(
    state: MatchState,
    prediction: PredictionResult,
    offer: ClueOffer,
    constraints: CharacterConstraints,
) -> tuple[float, List[str]]:
    """Discount information that is already exhausted/redundant downstream.

    Star tier is deliberately *not* used here: a 6★ clue about an already
    revealed quality/category must not outrank a lower-star clue that actually
    reduces the remaining valuation spread.
    """
    novelty = 1.0
    notes: List[str] = []
    quality = int(offer.quality or 0)
    exhausted_qualities = set(constraints.exhausted_qualities or set()) | set(
        state.clues.exhausted_qualities or []
    )
    if quality and quality in exhausted_qualities:
        novelty *= 0.15
        notes.append(f"{_quality_label(quality)} 品质已排空，线索信息冗余")

    category_id = _offer_category_id(offer)
    exhausted_categories = set(constraints.exhausted_categories or set()) | set(
        state.clues.exhausted_categories or []
    )
    if category_id and category_id in exhausted_categories:
        novelty *= 0.20
        notes.append(
            f"{CATEGORY_NAMES.get(category_id, category_id)} 品类已揭示，线索信息冗余"
        )
    elif category_id and category_id in (constraints.grey_allowed_categories or set()):
        novelty *= 0.55
        notes.append("该品类已被灰框角色技能覆盖，增量信息有限")

    unknown_cells = max(0.0, float(prediction.unknown_cells or 0.0))
    if unknown_cells <= 4.0:
        novelty *= 0.35
        notes.append("盘面已基本显形，线索可带来的下游增量有限")

    scope = getattr(offer, "target_scope", "unknown") or "unknown"
    if scope == "highest_quality" and int(state.clues.highest_quality or 0) >= 5:
        top = (state.clues.by_quality or {}).get(5)
        if top is not None and int(getattr(top, "count", 0) or 0) > 0:
            novelty *= 0.45
            notes.append("最高品质已由统计线索覆盖，重复最高品质线索价值下降")
    return max(0.0, novelty), notes


def _clue_outcome_ev(
    state: MatchState,
    prediction: PredictionResult,
    offer: ClueOffer,
    constraints: CharacterConstraints,
    outline_eig: float,
    structured_eig: float,
    pool_factor: float,
) -> tuple[float, float, List[str]]:
    """Value a clue strictly by its downstream outcome ΔEV.

    Three outcome channels, all scaled by the early-purchase pool factor and
    discounted when the revealed dimension is already exhausted/redundant:

    1. unknown big-item risk mitigation (``outline_eig + structured_eig``);
    2. expected reduction of the ``[p25, p75]`` / ``[ref_min, ref_max]`` spread;
    3. final-bid overpay avoidance (upside + interquartile spread).

    No quality-star or surface-variance bonus is added here.
    """
    info = max(0.0, float(outline_eig) + float(structured_eig))
    novelty, notes = _clue_novelty(state, prediction, offer, constraints)

    p25 = float(prediction.p25 or 0.0)
    p75 = float(prediction.p75 or 0.0)
    spread = max(0.0, p75 - p25)
    if spread <= 0.0:
        spread = max(
            0.0, float(state.clues.ref_max or 0.0) - float(state.clues.ref_min or 0.0)
        )
    info_ratio = min(1.0, info / max(1.0, spread))
    spread_gain = spread * 0.12 * info_ratio * pool_factor * novelty

    risk_gain = info * pool_factor * novelty

    expected_total = float(prediction.expected_total or 0.0)
    p90 = float(prediction.p90 or 0.0)
    upside = max(0.0, p90 - expected_total)
    overpay_gain = (
        (upside * 0.06 + spread * 0.02)
        * min(1.0, info / 150_000.0)
        * pool_factor
        * novelty
    )

    ev = risk_gain + spread_gain + overpay_gain
    if ev > 0:
        notes.insert(
            0,
            (
                f"下游 ΔEV +{ev:,.0f}（未知大件风险 {risk_gain:,.0f}，"
                f"估值区间收窄 {spread_gain:,.0f}，终拍防溢价 {overpay_gain:,.0f}）"
            ),
        )
    return ev, novelty, notes


def _outline_risk_payload(risk: OutlineRiskSummary) -> Dict[str, Any]:
    return {
        "risk_score": round(float(risk.risk_score), 3),
        "dashed_count": risk.dashed_count,
        "dashed_size_variance": round(float(risk.dashed_size_variance), 3),
        "dashed_high_star_ambiguous": risk.dashed_high_star_ambiguous,
        "grey_big_count": risk.grey_big_count,
        "grey_big_value_spread": round(float(risk.grey_big_value_spread), 1),
        "unknown_cells": round(float(risk.unknown_cells), 1),
        "big12_potential": risk.big12_potential,
        "big9_potential": risk.big9_potential,
        "notes": list(risk.notes),
    }


def _outline_risk_alerts(risk: OutlineRiskSummary) -> List[str]:
    if (
        risk.grey_big_count
        or risk.dashed_high_star_ambiguous
        or risk.risk_score >= OUTLINE_RISK_MIN_SCORE
    ):
        return list(risk.notes)
    return []


def _append_unique(target: List[str], items: Iterable[str]) -> None:
    for item in items:
        if item and item not in target:
            target.append(item)


def _s2_quantiles_from_prediction(
    prediction: Optional[PredictionResult],
) -> Optional[Dict[str, float]]:
    if prediction is None:
        return None
    return {
        "expected": float(prediction.expected_total),
        "median": float(prediction.median_total),
        "p10": float(prediction.p10),
        "p25": float(prediction.p25),
        "p75": float(prediction.p75),
        "p90": float(prediction.p90),
        "known_expected": float(prediction.known_expected),
        "unknown_cells": float(prediction.unknown_cells),
    }


def _system1_context(
    state: MatchState,
    prediction: Optional[PredictionResult] = None,
):
    """Run S1 once per frame; any failure silently means S2.

    Imported lazily so tests and deployments without the ONNX runtime (or
    without the model) still import the advisor normally.
    """
    try:
        from .jev_inference import predict_snapshot
        from .policy import infer_dynamic_opponent_posteriors

        packet = state.to_jev_packet(
            opponent_posteriors=infer_dynamic_opponent_posteriors(state),
            s2_quantiles=_s2_quantiles_from_prediction(prediction),
        )
        result = predict_snapshot(packet)
        route = resolve_system_route(packet, result, state.parse_confidence)
        return packet, result, route
    except Exception:
        return {}, None, SystemRoute("S2", "Jev 推理异常，回退 System 2")


def _final_bid_s1_signal(
    plan_action: str,
    route: SystemRoute,
    jev_result: Any,
) -> Optional[Dict[str, Any]]:
    if not route.uses_system1 or jev_result is None:
        return None
    raw_probs = getattr(jev_result, "card_positive_prob", ())
    if len(raw_probs) < 3:
        return None
    probs = [round(float(p), 4) for p in raw_probs[:3]]
    best_idx = max(range(3), key=lambda i: probs[i])
    ordered = sorted(probs, reverse=True)
    margin = ordered[0] - ordered[1]
    action_name = ("pass", "raise_1", "raise_2")[best_idx]
    warning = bool(plan_action == "raise" and best_idx == 0 and margin >= 0.12)
    note = ""
    if warning:
        note = (
            f"[S1博弈预警] 追高溢价风险高(吃分红 {probs[0]:.0%} vs 加价 "
            f"{max(probs[1], probs[2]):.0%})，建议谨慎止损"
        )
    elif margin >= 0.12 and plan_action in ("hold", "abandon") and best_idx == 0:
        note = f"[S1博弈确认] 建议保持/吃分红({probs[0]:.0%})"
    elif margin >= 0.12 and plan_action == "raise" and best_idx in (1, 2):
        note = f"[S1博弈确认] 支持加{best_idx}档({probs[best_idx]:.0%})"
    return {
        "action": action_name,
        "probs": probs,
        "margin": round(margin, 4),
        "warning": warning,
        "note": note,
    }


def _route_fields(route: SystemRoute, jev_result: object = None) -> Dict[str, Any]:
    fields: Dict[str, Any] = route.as_dict()
    fields["system1"] = (
        jev_result.to_dict()
        if route.uses_system1 and hasattr(jev_result, "to_dict")
        else None
    )
    return fields


def advise_clue_buy(
    state: MatchState,
    prediction: PredictionResult,
    offers: Optional[Sequence[ClueOffer]] = None,
    constraints: Optional[CharacterConstraints] = None,
    economics: Optional[VenueEconomics] = None,
) -> Dict[str, Any]:
    """Pick the best personal clue to buy during the 28s buy phase."""
    econ = economics or load_venue_economics(state.venue)
    cons = constraints or _constraints_for_state(state)
    _, jev_result, route = _system1_context(state, prediction)
    cards = [
        o
        for o in (offers if offers is not None else state.round_offers)
        if o.offer_type == "buy"
    ]
    if not cards:
        return {
            "action": "wait",
            "card_index": None,
            "reason": "当前没有可购买的个人线索卡",
            "offers": [],
            "expected_gain": 0.0,
            "ppg_shadow": None,
            **_route_fields(route, jev_result),
        }

    try:
        ppg_buy_shadow = predict_buy_shadow(
            state,
            prediction,
            econ,
            offers=cards,
            is_free=bool(getattr(cons, "free_clues_total", 0)),
        )
    except Exception:
        ppg_buy_shadow = None

    scored: List[Dict[str, Any]] = []
    for offer in cards:
        eligible = True
        notes: List[str] = []
        if (
            cons.personal_clue_min_stars
            and (offer.quality or 0) < cons.personal_clue_min_stars
        ):
            eligible = False
            notes.append(f"挽昼只买{cons.personal_clue_min_stars}★+线索")
        if (
            cons.grey_allowed_categories
            and offer.category_id in cons.grey_allowed_categories
        ):
            notes.append("该品类已被南宫羽灰框揭示，线索边际价值下降")
        price = int(offer.price or econ.clue_buy_cost)
        pool_factor = clue_pool_information_factor(state.round_num)
        outline_eig, outline_notes = _outline_clue_eig(state, prediction, offer, cons)
        structured_eig, structured_notes = _structured_clue_eig(
            state, prediction, offer, cons
        )
        expected_gain, novelty, outcome_notes = _clue_outcome_ev(
            state,
            prediction,
            offer,
            cons,
            outline_eig,
            structured_eig,
            pool_factor,
        )
        notes.extend(outcome_notes)
        notes.extend(outline_notes)
        notes.extend(structured_notes)
        if pool_factor > 1.0:
            notes.append(f"4 回合线索池互斥，早买信息可用轮次系数 ×{pool_factor:.2f}")
        free_clue_value = 0.0
        if cons.free_clues_total:
            # Free clues lower the effective cash cost; keep ``expected_gain``
            # purely outcome-ΔEV and apply the discount to the net comparison.
            free_clue_value = price * 0.6
            notes.append(f"佩洛伊斯免费线索余量 {cons.free_clues_total}")
        net = expected_gain + free_clue_value - price
        scored.append(
            {
                "card_index": offer.card_index,
                "offer": offer,
                "eligible": eligible,
                "expected_gain": expected_gain,
                "outline_eig": outline_eig,
                "outline_reveal": bool(outline_notes),
                "price": price,
                "net": net if eligible else -math.inf,
                "structured_eig": structured_eig,
                "novelty": novelty,
                "notes": notes,
            }
        )

    scored.sort(
        key=lambda row: (row["eligible"], row["net"], -int(row["card_index"])),
        reverse=True,
    )
    best = scored[0]
    if not best["eligible"]:
        return {
            "action": "skip",
            "card_index": None,
            "reason": "所有线索均被角色硬约束过滤（如挽昼 4★+）",
            "offers": [_public_offer(row) for row in scored],
            "expected_gain": 0.0,
            "ppg_shadow": ppg_buy_shadow,
            **_route_fields(route, jev_result),
        }

    q = best["offer"].quality
    qlabel = _quality_label(q)
    reason = (
        f"{qlabel}级线索，条件期望增益约 {best['expected_gain']:,.0f}，"
        f"价格 {best['price']:,}，净增益 {best['net']:,.0f}"
    )
    if best["notes"]:
        reason += "；" + "；".join(best["notes"])
    return {
        "action": "buy",
        "card_index": best["card_index"],
        "reason": reason,
        "expected_gain": round(best["expected_gain"], 1),
        "net_gain": round(best["net"], 1),
        "offers": [_public_offer(row) for row in scored],
        "ppg_shadow": ppg_buy_shadow,
        **_route_fields(route, jev_result),
    }


def _public_offer(row: Dict[str, Any]) -> Dict[str, Any]:
    offer: ClueOffer = row["offer"]
    return {
        "card_index": offer.card_index,
        "quality": offer.quality,
        "quality_label": _quality_label(offer.quality),
        "category_id": offer.category_id,
        "category_name": CATEGORY_NAMES.get(offer.category_id or 0, ""),
        "shape": offer.shape,
        "price": row["price"],
        "eligible": row["eligible"],
        "expected_gain": round(row["expected_gain"], 1),
        "net_gain": None if not math.isfinite(row["net"]) else round(row["net"], 1),
        "outline_reveal": bool(row.get("outline_reveal")),
        "outline_eig": round(float(row.get("outline_eig", 0.0)), 1),
        "structured_eig": round(float(row.get("structured_eig", 0.0)), 1),
        "information_novelty": round(float(row.get("novelty", 1.0)), 3),
        "target_scope": getattr(offer, "target_scope", "unknown"),
        "target_value": getattr(offer, "target_value", None),
        "reveal_count": int(getattr(offer, "reveal_count", 0) or 0),
        "reveal_dims": list(getattr(offer, "reveal_dims", []) or []),
        "current_bidder_seat": getattr(offer, "current_bidder_seat", None),
        "raw_text": str(getattr(offer, "raw_text", "") or offer.text or ""),
        "notes": row["notes"],
    }


def advise_clue_auction(
    state: MatchState,
    prediction: PredictionResult,
    offer: Optional[ClueOffer] = None,
    constraints: Optional[CharacterConstraints] = None,
    economics: Optional[VenueEconomics] = None,
    rounds_left: Optional[int] = None,
) -> Dict[str, Any]:
    """Advise on the 20s clue auction (three BID cards, locked lead)."""
    econ = economics or load_venue_economics(state.venue)
    cons = constraints or _constraints_for_state(state)
    _, jev_result, route = _system1_context(state, prediction)
    cards = [o for o in state.round_offers if o.offer_type == "auction"]
    target = offer or (cards[0] if cards else None)
    if target is None:
        return {
            "action": "wait",
            "card_index": None,
            "max_wtp": 0,
            "reason": "当前没有拍卖线索卡",
            "ppg_shadow": None,
            **_route_fields(route, jev_result),
        }

    try:
        ppg_auction_shadow = predict_auction_shadow(
            state,
            prediction,
            econ,
            offers=cards or [target],
        )
    except Exception:
        ppg_auction_shadow = None

    current_high = int(target.current_bid or target.high_bid or 0)
    next_bid_raw = int(target.next_bid or target.price or 0)
    bid_cost = (
        next_bid_raw
        if (next_bid_raw > current_high or current_high <= 0)
        else current_high
    )
    pool_factor = clue_pool_information_factor(state.round_num)
    outline_eig, outline_notes = _outline_clue_eig(state, prediction, target, cons)
    structured_eig, structured_notes = _structured_clue_eig(
        state, prediction, target, cons
    )
    outcome_ev, novelty, outcome_notes = _clue_outcome_ev(
        state,
        prediction,
        target,
        cons,
        outline_eig,
        structured_eig,
        pool_factor,
    )
    uplift = outcome_ev
    if cons.auction_win_bonus_full_items:
        uplift += float(cons.auction_win_bonus_full_items) * 85_000.0
    left = (
        rounds_left if rounds_left is not None else max(1, 5 - max(1, state.round_num))
    )
    aggression = (
        1.15 if any(p.character_slug == "fioni" for p in state.players) else 1.0
    )
    wtp = clue_max_wtp(
        prediction, bid_cost, uplift, left, aggression, character_bonus=0.0
    )
    opportunity = clue_lock_opportunity_cost(bid_cost, uplift, left, aggression)
    action = "bid" if bid_cost <= wtp else "pass"
    if current_high > 0 and bid_cost > current_high:
        reason = (
            f"下一手需出 {bid_cost:,}（当前最高 {current_high:,}），"
            f"Max WTP {wtp:,.0f}；"
            f"锁仓机会成本约 {opportunity:,.0f}，剩余 {left} 轮"
        )
    else:
        reason = (
            f"当前最高价 {current_high:,}，Max WTP {wtp:,.0f}；"
            f"锁仓机会成本约 {opportunity:,.0f}，剩余 {left} 轮"
        )
    if cons.auction_win_bonus_full_items:
        reason += (
            f"；赛维里安每次拍得额外 {cons.auction_win_bonus_full_items} 件完整物品"
        )
    if outcome_notes:
        reason += "；" + "；".join(outcome_notes)
    if outline_notes:
        reason += "；" + "；".join(outline_notes)
    if structured_notes:
        reason += "；" + "；".join(structured_notes)
    suppressed = getattr(target, "current_bidder_seat", None) == 1
    if suppressed:
        action = "hold"
        reason = "1P 已在该卡领先，重复加价只会抬高本方成本；保持领先等待对手动作"
        if target.locked:
            reason += "（该卡锁定期间不可切换）"
        if outline_notes or structured_notes:
            reason += "；" + "；".join(outline_notes + structured_notes)
    elif target.locked:
        action = "locked"
        reason = "该卡已被对手领先锁定，本窗口不能切换；避免追高，等待下一张"
        if outline_notes:
            reason += "；" + "；".join(outline_notes)
        if structured_notes:
            reason += "；" + "；".join(structured_notes)
    s1_snipe_prob: Optional[float] = None
    if (
        route.uses_system1
        and jev_result is not None
        and getattr(jev_result, "card_opponent_snipe_prob", None)
    ):
        snipe_probs = tuple(jev_result.card_opponent_snipe_prob)
        idx = max(0, min(len(snipe_probs) - 1, int(target.card_index or 1) - 1))
        s1_snipe_prob = round(float(snipe_probs[idx]), 4)
        if s1_snipe_prob >= 0.55:
            reason += f"；[S1截胡预警] 对手强抢风险 {s1_snipe_prob:.0%}"
    return {
        "action": action,
        "card_index": target.card_index,
        "current_bid": current_high or bid_cost,
        "next_bid": bid_cost,
        "max_wtp": round(wtp, 1),
        "opportunity_cost": round(opportunity, 1),
        "expected_uplift": round(uplift, 1),
        "downstream_ev": round(outcome_ev, 1),
        "information_novelty": round(novelty, 3),
        "outline_reveal": bool(outline_notes),
        "outline_eig": round(outline_eig, 1),
        "outline_notes": outline_notes,
        "structured_eig": round(structured_eig, 1),
        "structured_notes": structured_notes,
        "target_scope": getattr(target, "target_scope", "unknown"),
        "target_value": getattr(target, "target_value", None),
        "reveal_count": int(getattr(target, "reveal_count", 0) or 0),
        "reveal_dims": list(getattr(target, "reveal_dims", []) or []),
        "current_bidder_seat": getattr(target, "current_bidder_seat", None),
        "suppressed": bool(suppressed),
        "reason": reason,
        "locked": target.locked,
        "system1_snipe_prob": s1_snipe_prob,
        "ppg_shadow": ppg_auction_shadow,
        **_route_fields(route, jev_result),
    }


def advise_final_bid(
    state: MatchState,
    prediction: PredictionResult,
    final_state: Optional[FinalBidState] = None,
    economics: Optional[VenueEconomics] = None,
    outline_risk: Optional[OutlineRiskSummary] = None,
) -> Dict[str, Any]:
    """Final auction advice: raise / hold / abandon, with 5-bid quota."""
    econ = economics or load_venue_economics(state.venue)
    if final_state is not None and state.final_bid_state is not final_state:
        state = state.model_copy(update={"final_bid_state": final_state})
    _, jev_result, route = _system1_context(state, prediction)
    risk = outline_risk or summarize_outline_risk(state, prediction)
    plan = plan_final_bid(prediction, state, econ, outline_risk=risk)
    panel = state.final_bid_state or FinalBidState()
    s1_signal = _final_bid_s1_signal(plan.action, route, jev_result)
    try:
        ppg_shadow = predict_final_bid_shadow(state, prediction, econ)
    except Exception:
        ppg_shadow = None
    reason = plan.reason + (
        f"；{s1_signal['note']}" if s1_signal and s1_signal["note"] else ""
    )
    return {
        "action": plan.action,
        "instruction": plan.instruction,
        "target_bid": plan.target_bid,
        "increment": plan.increment,
        "remaining_bids": plan.remaining_bids,
        "max_bids": plan.max_bids,
        "expected_value": round(plan.expected_value, 1),
        "expected_dividend": round(plan.expected_dividend, 1),
        "incremental_value": round(plan.incremental_value, 1),
        "all_in_cost": plan.all_in_cost,
        "reason": reason,
        "press_path": list(plan.press_path),
        "sunk_cost": state.sunk_cost,
        "leader_bid": _leader_bid(panel),
        "my_rank": _my_rank(panel),
        "is_leading": bool(panel.is_leading),
        "must_raise": panel.must_raise,
        "outline_risk": _outline_risk_payload(risk),
        "system1_signal": s1_signal,
        "ppg_shadow": ppg_shadow,
        **_route_fields(route, jev_result),
    }


def _phase_banner(state: MatchState, economics: VenueEconomics) -> str:
    venue = VENUE_LABELS.get(state.venue) or state.venue or "场馆未识别"
    if state.round_num >= 5:
        round_text = "最终拍卖"
    elif state.round_num >= 1:
        round_text = f"R{state.round_num}"
    else:
        round_text = "R?"
    phase = state.phase or "等待识别"
    pieces = [f"{venue}", f"{round_text}", phase]
    if state.countdown_sec is not None:
        pieces.append(f"{state.countdown_sec:.0f}s")
    if state.sunk_cost:
        pieces.append(f"已投入 {state.sunk_cost:,}")
    snipe_phase = "抢拍阶段" in phase
    if snipe_phase:
        pieces.append("抢拍已触发 · 即将进入最终拍卖")
    elif state.round_num >= 2 and state.round_num <= 4:
        pieces.append("抢拍窗口：全局仅 1 次")
    return "｜".join(pieces)


def build_advice(
    state: MatchState,
    prediction: Optional[PredictionResult],
    economics: Optional[VenueEconomics] = None,
) -> Dict[str, Any]:
    """Build the complete HUD advice block (offline, no network)."""
    econ = economics or load_venue_economics(state.venue)
    settlement = state.screen_type == "debrief" or state.phase == "结算"
    profile = _profile_for_state(state)
    cons = _constraints_for_state(state)
    buy_offers = [o for o in state.round_offers if o.offer_type == "buy"]
    auction_offers = [o for o in state.round_offers if o.offer_type == "auction"]
    prediction = prediction or PredictionResult(
        expected_total=0,
        median_total=0,
        p10=0,
        p25=0,
        p75=0,
        p90=0,
        known_expected=0,
        known_min=0,
        known_max=0,
        unknown_expected=0,
        estimated_total_cells=0,
        revealed_cells=0,
        unknown_cells=0,
        recommended_bid_safe=0,
        recommended_bid_fair=0,
        simulations=0,
        effective_sample_size=0,
    )
    _, jev_result, route = _system1_context(state, prediction)

    outline_risk = summarize_outline_risk(state, prediction)
    clue_buy = (
        advise_clue_buy(state, prediction, buy_offers, cons, econ)
        if buy_offers
        else {
            "action": "wait",
            "card_index": None,
            "reason": "未识别到个人线索购买卡",
            "offers": [],
            "ppg_shadow": None,
        }
    )
    if auction_offers:
        auction_rows = [
            advise_clue_auction(state, prediction, offer, cons, econ)
            for offer in auction_offers
        ]
        unlocked = [row for row in auction_rows if row.get("action") not in ("locked",)]
        held = [row for row in auction_rows if row.get("suppressed")]
        bid_rows = [row for row in unlocked if row.get("action") == "bid"]
        if held:
            # A leading badge on my own card locks the others: holding is the
            # only legal play, so never advertise a different card as "best".
            clue_auction = max(held, key=lambda row: float(row.get("max_wtp", 0.0)))
        elif bid_rows:
            clue_auction = max(
                bid_rows,
                key=lambda row: (
                    float(row.get("max_wtp", 0.0))
                    - float(row.get("next_bid") or row.get("current_bid") or 0.0),
                    float(row.get("expected_uplift", 0.0))
                    - float(row.get("next_bid") or row.get("current_bid") or 0.0),
                    -int(row.get("card_index") or 0),
                ),
            )
        elif unlocked:
            clue_auction = max(
                unlocked,
                key=lambda row: (
                    float(row.get("max_wtp", 0.0))
                    - float(row.get("next_bid") or row.get("current_bid") or 0.0),
                    -int(row.get("card_index") or 0),
                ),
            )
        else:
            clue_auction = auction_rows[0]
        clue_auction = dict(clue_auction)
        clue_auction["candidates"] = [dict(row) for row in auction_rows]
    else:
        clue_auction = {
            "action": "wait",
            "card_index": None,
            "max_wtp": 0,
            "reason": "未识别到拍卖线索卡",
            "ppg_shadow": None,
        }
    final = (
        advise_final_bid(
            state, prediction, state.final_bid_state, econ, outline_risk=outline_risk
        )
        if state.final_bid_state is not None
        else {
            "action": "wait",
            "instruction": "等待最终拍卖识别",
            "remaining_bids": 5,
            "max_bids": 5,
        }
    )
    if settlement:
        # The match is over: never tell the player to raise/hold during the
        # settlement animation that already cleared the bid panel.
        settlement_note = "结算中，核对盲盒价值与分红"
        final = {
            "action": "wait",
            "instruction": settlement_note,
            "remaining_bids": int(final.get("remaining_bids", 5) or 5),
            "max_bids": int(final.get("max_bids", 5) or 5),
        }
        clue_buy = {
            "action": "wait",
            "card_index": None,
            "reason": settlement_note,
            "offers": [],
            "ppg_shadow": None,
        }
        clue_auction = {
            "action": "wait",
            "card_index": None,
            "max_wtp": 0,
            "reason": settlement_note,
            "ppg_shadow": None,
        }

    intel = infer_opponent_info(state.players, max(1, state.round_num))
    players = []
    for row in intel:
        profile_row = None
        if row.character_slug:
            try:
                profile_row = get_character(row.character_slug)
            except KeyError:
                profile_row = None
        players.append(
            {
                "seat": row.seat,
                "character_slug": row.character_slug,
                "character_name": row.character_name
                or (profile_row.short_name if profile_row else None),
                "threat_level": row.threat_level,
                "archetype": row.archetype
                or (profile_row.archetype if profile_row else ""),
                "snipe_risk": row.snipe_risk,
                "warnings": row.warnings,
                "avatar_url": f"/api/character-avatar/{row.character_slug}"
                if row.character_slug
                else None,
            }
        )

    has_self_flag = any(p.is_self for p in state.players)
    opponent_slots = [
        p for p in state.players if (not p.is_self if has_self_flag else p.seat != 1)
    ]
    opponent_intel = [
        row
        for row, p in zip(intel, state.players)
        if (not p.is_self if has_self_flag else p.seat != 1)
    ]

    snipe = None
    snipe_phase = "抢拍阶段" in str(state.phase or "")
    if not settlement and (2 <= state.round_num <= 4 or snipe_phase):
        snipe_candidates = ["medium"]
        for row in opponent_intel:
            if row.snipe_risk in THREAT_RANK:
                snipe_candidates.append(row.snipe_risk)
        if state.round_num == 3 and any(
            p.character_slug == "lemier" for p in opponent_slots
        ):
            snipe_candidates.append("high")
        snipe_threat_level = max(
            snipe_candidates, key=lambda lvl: THREAT_RANK.get(lvl, 1)
        )
        # Snipe is a single global opportunity: any seat's snipe_rush / sniped
        # record burns it, and the 抢拍阶段 overlay means the snipe has already
        # happened and we are heading straight into the final auction.
        already_sniped = (
            snipe_phase
            or any(
                str(getattr(event, "event_type", "")) == "snipe_rush"
                for event in state.events or []
            )
            or any(
                int(round_num)
                in {int(value) for value in (getattr(row, "sniped_rounds", []) or [])}
                for row in state.behavior or []
                for round_num in [state.round_num]
            )
        )
        expected_total = round(float(prediction.expected_total), 0)
        recommended_cap = round(float(prediction.recommended_bid_fair), 0)
        if already_sniped:
            triggered_note = "抢拍已触发 · 即将进入最终拍卖"
            snipe = {
                "triggered": True,
                "should_snipe": False,
                "decision": "triggered",
                "label": "抢拍已触发",
                "tone": "warn",
                "cost": int(state.early_bid_cost or 0),
                "early_bid_cost": state.early_bid_cost,
                "success_probability": 0.0,
                "expected_value": 0.0,
                "reason": triggered_note,
                "reason_short": triggered_note,
                "expected_total": expected_total,
                "recommended_bid_fair": recommended_cap,
            }
        else:
            decision = should_snipe(
                state.round_num,
                econ,
                prediction.p50 * 0.25,
                snipe_threat_level,
                already_sniped=already_sniped,
                outline_risk=outline_risk,
                observed_cost=state.early_bid_cost,
            )
            snipe = {
                "triggered": False,
                "should_snipe": decision.should_snipe,
                "cost": decision.cost,
                "early_bid_cost": state.early_bid_cost,
                "success_probability": round(decision.success_probability, 2),
                "expected_value": round(decision.expected_value, 2),
                "reason": decision.reason,
                "expected_total": expected_total,
                "recommended_bid_fair": recommended_cap,
                **snipe_decision_label(decision),
            }
        try:
            snipe_ppg_shadow = predict_snipe_shadow(state, prediction, econ)
        except Exception:
            snipe_ppg_shadow = None
        snipe["ppg_shadow"] = snipe_ppg_shadow

    blockers: List[str] = []
    if profile and cons.notes:
        blockers.extend(cons.notes)
    if state.round_num >= 4 and any(
        p.character_slug == "lemier" for p in opponent_slots
    ):
        blockers.append("蕾米埃尔 R4 全品质公开，我方信息差被追平")
    if state.round_num == 3 and any(
        p.character_slug == "lemier" for p in opponent_slots
    ):
        blockers.append(
            "蕾米埃尔下轮 R4 全品质公开：若当前优势明确，可评估本轮抢拍截断"
        )
    if (
        any(p.character_slug == "fioni" for p in opponent_slots)
        and 2 <= state.round_num <= 4
    ):
        blockers.append("菲欧妮在场：警惕 R2~R4 抢拍截断")
    if (
        any(p.character_slug == "kafka" for p in opponent_slots)
        and 2 <= state.round_num <= 4
    ):
        blockers.append("卡芙卡在场：R1 已锁 Z 级数量，警惕 R2~R4 快攻抢拍或抬价做局")
    _append_unique(blockers, _outline_risk_alerts(outline_risk))

    return {
        "venue": {
            "key": state.venue,
            "name": VENUE_LABELS.get(state.venue, state.venue),
            "entry_fee": econ.entry_fee,
            "clue_cost": econ.clue_buy_cost,
            "sunk_cost": state.sunk_cost,
            "final_min_bid": econ.final_min_bid,
        },
        "round": state.round_num,
        "phase": state.phase,
        "countdown_sec": state.countdown_sec,
        "players": players,
        "phase_banner": _phase_banner(state, econ),
        "alerts": blockers,
        "clue_buy": clue_buy,
        "clue_auction": clue_auction,
        "final_bid": final,
        "snipe": snipe,
        "outline_risk": _outline_risk_payload(outline_risk),
        "constraints": {
            "exhausted_qualities": sorted(cons.exhausted_qualities),
            "exhausted_categories": sorted(cons.exhausted_categories),
            "notes": cons.notes,
        },
        "self_character": {
            "slug": profile.slug,
            "name": profile.short_name if profile else None,
        }
        if profile
        else None,
        **_route_fields(route, jev_result),
    }


def build_final_advice(
    state: MatchState,
    prediction: PredictionResult,
    economics: Optional[VenueEconomics] = None,
) -> Dict[str, Any]:
    """Fast final-auction advice: no clue/board/constraint work.

    The final countdown can reset to 5s at any moment, so this path only
    refreshes the bid plan and the public player alerts.  It is intentionally
    a subset with the same keys the HUD reads during the final phase.
    """
    econ = economics or load_venue_economics(state.venue)
    _, jev_result, route = _system1_context(state, prediction)
    outline_risk = summarize_outline_risk(state, prediction)
    final = advise_final_bid(
        state, prediction, state.final_bid_state, econ, outline_risk=outline_risk
    )
    intel = infer_opponent_info(state.players, max(5, int(state.round_num or 5)))
    players = []
    for row in intel:
        profile_row = None
        if row.character_slug:
            try:
                profile_row = get_character(row.character_slug)
            except KeyError:
                profile_row = None
        players.append(
            {
                "seat": row.seat,
                "character_slug": row.character_slug,
                "character_name": row.character_name
                or (profile_row.short_name if profile_row else None),
                "threat_level": row.threat_level,
                "archetype": row.archetype
                or (profile_row.archetype if profile_row else ""),
                "snipe_risk": row.snipe_risk,
                "warnings": row.warnings,
                "avatar_url": f"/api/character-avatar/{row.character_slug}"
                if row.character_slug
                else None,
            }
        )
    profile = _profile_for_state(state)
    alerts: List[str] = []
    for row in intel:
        _append_unique(alerts, row.warnings)
    _append_unique(alerts, _outline_risk_alerts(outline_risk))
    return {
        "venue": {
            "key": state.venue,
            "name": VENUE_LABELS.get(state.venue, state.venue),
            "entry_fee": econ.entry_fee,
            "clue_cost": econ.clue_buy_cost,
            "sunk_cost": state.sunk_cost,
            "final_min_bid": econ.final_min_bid,
        },
        "round": state.round_num,
        "phase": state.phase,
        "countdown_sec": state.countdown_sec,
        "players": players,
        "phase_banner": _phase_banner(state, econ),
        "alerts": alerts,
        "clue_buy": {"action": "wait", "reason": "最终拍卖阶段"},
        "clue_auction": {"action": "wait", "reason": "最终拍卖阶段"},
        "final_bid": final,
        "snipe": None,
        "outline_risk": _outline_risk_payload(outline_risk),
        "constraints": {
            "exhausted_qualities": [],
            "exhausted_categories": [],
            "notes": [],
        },
        "self_character": {
            "slug": profile.slug,
            "name": profile.short_name if profile else None,
        }
        if profile
        else None,
        **_route_fields(route, jev_result),
    }


def maybe_commentary(
    advice: Dict[str, Any],
    callback: Optional[Callable[[str], Any]],
    env_key: str = "ZZZ_ADVISOR_COMMENTARY",
) -> Optional[threading.Thread]:
    """Optional async commentary. Disabled unless env flag is truthy.

    Default is OFF so unit tests and offline use never perform network calls.
    """
    if callback is None:
        return None
    flag = str(os.environ.get(env_key, "")).strip().lower()
    if flag not in {"1", "true", "on", "yes"}:
        return None
    text = (
        f"{advice.get('phase_banner', '')}。"
        f"建议：{advice.get('clue_buy', {}).get('reason', '')}"
    )

    def _run() -> None:
        try:
            callback(text)
        except Exception:
            pass

    thread = threading.Thread(target=_run, name="zzz-advisor-commentary", daemon=True)
    thread.start()
    return thread


def build_settlement_record(
    state: MatchState,
    prediction: Optional[PredictionResult],
    advice: Optional[Dict[str, Any]],
    trajectory: Sequence[dict],
    match_id: str,
    run_id: str = "",
    fallback: bool = False,
) -> dict:
    """Build the versioned playtest settlement row (without file I/O)."""
    ground_truth = state.debrief.model_dump() if state.debrief is not None else None
    expected_total = (
        float(prediction.expected_total) if prediction is not None else None
    )
    box_value = int(ground_truth.get("box_value", 0)) if ground_truth else 0
    diff = (
        expected_total - box_value
        if expected_total is not None and box_value > 0
        else None
    )
    quality_delta = None
    if ground_truth and ground_truth.get("quality_counts") and state.clues.total_items:
        quality_delta = sum(
            int(v) for v in ground_truth["quality_counts"].values()
        ) - int(state.clues.total_items)
    return {
        "schema_version": 1,
        "run_id": run_id or os.environ.get("ZZZ_PLAYTEST_RUN_ID", ""),
        "match_id": match_id,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "venue": state.venue,
        "players": [player.model_dump() for player in state.players],
        "trajectory": list(trajectory),
        "final_prediction": prediction.model_dump() if prediction is not None else None,
        "final_advice": advice,
        "ground_truth": ground_truth,
        "error_metrics": {
            "pred_vs_truth_diff": diff,
            "pred_vs_truth_abs": abs(diff) if diff is not None else None,
            "pred_vs_truth_pct": (diff / box_value * 100.0)
            if diff is not None
            else None,
            "quality_count_delta": quality_delta,
            "fallback": bool(fallback),
        },
    }


def record_settlement(
    path: Optional[Path], row: Dict[str, Any], *, upsert: bool = False
) -> bool:
    """Append one JSONL settlement record (or replace matching match_id if upsert=True).

    No-op unless an explicit path or ZZZ_SETTLEMENT_LOG is configured.
    """
    target: Optional[Path] = Path(path) if path is not None else None
    if target is None:
        env_path = str(os.environ.get("ZZZ_SETTLEMENT_LOG", "")).strip()
        target = Path(env_path) if env_path else None
    if target is None:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    record = dict(row)
    record.setdefault("recorded_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
    serialized = json.dumps(record, ensure_ascii=False)
    match_id = record.get("match_id")
    if upsert and match_id and target.exists():
        lines = target.read_text(encoding="utf-8").splitlines()
        replaced = False
        for idx in range(len(lines) - 1, -1, -1):
            line = lines[idx].strip()
            if not line:
                continue
            try:
                existing = json.loads(line)
            except Exception:
                continue
            if isinstance(existing, dict) and existing.get("match_id") == match_id:
                lines[idx] = serialized
                replaced = True
                break
        if replaced:
            target.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return True
    with target.open("a", encoding="utf-8") as handle:
        handle.write(serialized + "\n")
    return True
