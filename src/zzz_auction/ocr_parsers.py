"""Pure text parsers for auction UI captures.

Everything in this module is pixel-free: OCR strings go in, typed model
objects come out.  Keeping the text layer separate makes every settlement or
clue rule unit-testable and lets the vision facade stay a dispatcher.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union, cast

from .models import (
    AggregateClues,
    BidRanking,
    CATEGORY_NAMES,
    ClueOffer,
    DebriefGroundTruth,
    FinalBidState,
    LABEL_TO_QUALITY,
    NAME_TO_CATEGORY,
    QUALITY_LABELS,
    StatRow,
)
from .paths import resource_root

DATA_DIR = resource_root() / "data"
DEFAULT_ROI_CONFIG = DATA_DIR / "roi_config.json"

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

_DEBRIEF_SEAT = re.compile(r"([1-4])\s*P", re.IGNORECASE)
_DEBRIEF_AMOUNT = re.compile(
    r"(亏损|负|[+\-−－])?\s*(\d[\d,\.]*\s*(?:[kKmM万])?)", re.IGNORECASE
)


def load_roi_config(path: Optional[Path] = None) -> dict:
    config_path = Path(path) if path is not None else DEFAULT_ROI_CONFIG
    return json.loads(config_path.read_text(encoding="utf-8"))


def parse_venue_text(text: str) -> Optional[str]:
    compact = re.sub(r"\s+", "", str(text or ""))
    for word, venue in VENUE_WORDS.items():
        if word.lower() in compact.lower():
            return venue
    return None


def _parse_int(s: str) -> Optional[int]:
    digits = re.sub(r"[^\d]", "", str(s or ""))
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def normalize_ocr_number(digits: str, unit: str) -> float:
    text = str(digits or "").replace("，", ",").replace("．", ".").replace("。", ".")
    text = re.sub(r"(?<=\d)[.,](?=[.,]\d)", "", text)
    has_unit = bool(unit)
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        return float(text.replace(",", ""))
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", text):
        return float(text.replace(".", "").replace(",", "."))
    if has_unit and re.fullmatch(r"\d+[.,]\d{1,2}", text):
        return float(text.replace(",", "."))
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", text):
        return float(re.sub(r"[.,]", "", text))
    if not has_unit and re.fullmatch(r"\d+[.,]\d{1,2}", text):
        return float(text.replace(",", "."))
    return float(re.sub(r"[.,]", "", text))


def parse_value(s: str) -> Optional[int]:
    text = str(s or "").strip().replace("，", ",").replace("．", ".").replace("。", ".")
    values: List[float] = []
    for digits, raw_unit in re.findall(r"(\d+(?:[.,]\d+)*)\s*([kKmM万]?)", text):
        unit = (raw_unit or "").upper()
        number = normalize_ocr_number(digits, unit)
        if unit == "K":
            number *= 1_000.0
        elif unit == "M":
            number *= 1_000_000.0
        elif unit == "万":
            number *= 10_000.0
        values.append(number)
    return int(round(max(values))) if values else None


def display_tolerance(text: str, default: float) -> float:
    match = re.search(r"(\d+)(?:\.(\d+))?\s*([kKmM万])", text.replace(",", ""))
    if not match:
        return default
    scale = {"K": 1000, "M": 1000000, "万": 10000}[match.group(3).upper()]
    return scale / 10 ** len(match.group(2) or "")


def parse_signed_value(text: str) -> Optional[int]:
    text = str(text or "").strip()
    if not text:
        return None
    negative = any(token in text for token in ("-", "−", "－", "负", "亏损"))
    value = parse_value(text)
    if value is None:
        return None
    return -abs(value) if negative else value


def parse_seconds(text: str) -> Optional[float]:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:s|S|秒)", str(text or ""))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def parse_shape(text: str) -> Optional[Tuple[int, int]]:
    match = re.search(
        r"(\d{1,2})\s*[×xX*]\s*(\d{1,2})", str(text or "").replace(" ", "")
    )
    if not match:
        return None
    width, height = int(match.group(1)), int(match.group(2))
    if not (1 <= width <= 12 and 1 <= height <= 10):
        return None
    return height, width


def parse_quality(text: str) -> Optional[int]:
    upper = str(text or "").upper()
    match = re.search(r"([CBASZ])\s*级", upper)
    if match:
        return LABEL_TO_QUALITY.get(match.group(1))
    match = re.search(r"([1-6])\s*(?:星|★|☆)", str(text or ""))
    return int(match.group(1)) if match else None


def parse_category(text: str) -> Optional[int]:
    for category_id, name in CATEGORY_NAMES.items():
        if name in text:
            return category_id
        if name[:2] and name[:2] in text:
            return category_id
    return None


def parse_clue_structure(text: str) -> Dict[str, object]:
    raw = str(text or "")
    quality = parse_quality(raw)
    category = parse_category(raw)
    shape = parse_shape(raw)
    scope = "unknown"
    target_value: Optional[Union[str, int]] = None
    if quality is not None:
        scope = "specific_quality"
        target_value = QUALITY_LABELS.get(quality, str(quality))
    elif category is not None:
        scope = "specific_category"
        target_value = int(category)
    elif shape is not None:
        scope = "specific_size"
        target_value = int(shape[0] * shape[1])
    elif re.search(
        r"(?:最高|最好).{0,4}(?:品质|品级|等级)|(?:品质|品级|等级).{0,4}(?:最高|最好)",
        raw,
    ):
        scope = "highest_quality"
    elif "随机" in raw:
        scope = "random"

    count = 0
    count_match = re.search(r"(\d{1,2})\s*(?:件|个|条|格|项|张|名)", raw)
    if count_match:
        count = int(count_match.group(1))
    else:
        for word, value in (
            ("一", 1),
            ("二", 2),
            ("两", 2),
            ("三", 3),
            ("四", 4),
            ("五", 5),
            ("六", 6),
        ):
            if re.search(rf"{word}\s*(?:件|个|条|格|项|张)", raw):
                count = value
                break
    if (
        count == 0
        and "全部" in raw
        and scope
        in {
            "specific_category",
            "specific_quality",
        }
    ):
        count = 99

    dims: List[str] = []
    if any(word in raw for word in ("完整信息", "详细信息", "全部信息")):
        dims = ["full"]
    else:
        if "轮廓" in raw:
            dims.append("outline")
        if re.search(r"品质|星级|稀有度", raw):
            dims.append("quality")
        if re.search(r"品类|类别|类型", raw):
            dims.append("category")
        total_cells = bool(re.search(r"总占格|占格总数|总格数|占格数总计|总占地", raw))
        if total_cells:
            dims.append("total_cells")
        elif re.search(r"尺寸|大小|格数|占地|形状", raw):
            dims.append("cell_size")
        if re.search(r"总件数|件数|数量|个数|藏品数", raw):
            dims.append("count")
        if re.search(r"总价值|总价|合计价值|价值合计|总金额", raw):
            dims.append("total_value")
        if re.search(r"平均|均价|AVG", raw, re.IGNORECASE):
            dims.append("avg_value")
        if count > 0 and (
            "total_value" in dims or "avg_value" in dims or "total_cells" in dims
        ):
            dims.append("count")
        if not dims and scope in ("highest_quality", "random", "specific_quality"):
            dims = ["quality"]

    # Preserve a stable dimension order and drop duplicates.
    dims = list(dict.fromkeys(dims))

    seat: Optional[int] = None
    for pattern in (
        r"([1-4])\s*[Pp]\s*(?:领先|出价|竞拍|暂时)",
        r"(?:领先者|领先|出价人|竞拍者|当前)\s*[:：]?\s*([1-4])\s*[Pp]",
    ):
        match = re.search(pattern, raw)
        if match:
            seat = int(match.group(1))
            break
    if seat is None and re.search(r"我(?:方)?(?:暂时)?领先", raw):
        seat = 1

    return {
        "target_scope": scope,
        "target_value": target_value,
        "reveal_count": count,
        "reveal_dims": dims,
        "current_bidder_seat": seat,
        "purchased": bool(
            re.search(r"已购|已售|已拍下|已拍得|已获得|已结束|SOLD", raw, re.IGNORECASE)
        ),
    }


def parse_offer_text(
    text: str,
    card_index: int = 1,
    offer_type: str = "buy",
    price: Optional[int] = None,
    current_bid: Optional[int] = None,
    high_bid: Optional[int] = None,
    leader: Optional[str] = None,
    locked: Optional[bool] = None,
    timer_sec: Optional[float] = None,
) -> ClueOffer:
    raw = str(text or "")
    compact = re.sub(r"\s+", "", raw)
    detected_type = offer_type
    if any(word in raw for word in ("拍卖", "竞拍", "BID", "Bid")):
        detected_type = "auction"
    elif "BID" in compact.upper():
        detected_type = "auction"
    elif any(word in raw for word in ("购买", "BUY", "Buy")):
        detected_type = "buy"

    if price is None:
        match = re.search(
            r"(?:价格|一口价|售价|购买价)[:：]?\s*([\d,.]+[KkMm万]?)", raw
        )
        if match:
            price = parse_value(match.group(1))
    if current_bid is None:
        for pattern in (
            r"(?:当前最高价|当前价|最高价|领先价|出价)[:：]?\s*([\d,.]+[KkMm万]?)",
            r"([\d,.]+[KkMm万]?)\s*(?:最高|领先)",
        ):
            match = re.search(pattern, raw)
            if match:
                current_bid = parse_value(match.group(1))
                break
    if leader is None:
        match = re.search(r"(?:领先者|领先|由)\s*[:：]?\s*(\dP|我)", raw)
        if match:
            leader = match.group(1)
    if locked is None:
        locked = any(word in raw for word in ("已锁定", "锁定", "不可切换", "已被领先"))
    if timer_sec is None:
        timer_sec = parse_seconds(raw)

    structure = parse_clue_structure(raw)
    seat = structure.get("current_bidder_seat")
    if leader is None and seat:
        leader = f"{seat}P"
    price_value = int(price or 0)
    bid_value = int(current_bid or 0)
    return ClueOffer(
        card_index=int(card_index),
        offer_type=detected_type,
        quality=parse_quality(raw),
        category_id=parse_category(raw),
        shape=parse_shape(raw),
        price=price_value,
        current_bid=bid_value,
        high_bid=max(bid_value, int(high_bid or 0), price_value),
        leader=leader,
        current_bidder_seat=cast(Optional[int], seat),
        locked=bool(locked),
        timer_sec=timer_sec,
        target_scope=cast(str, structure["target_scope"]),
        target_value=cast(Optional[Union[str, int]], structure["target_value"]),
        reveal_count=cast(int, structure["reveal_count"]),
        reveal_dims=list(cast(List[str], structure["reveal_dims"])),
        purchased=bool(structure["purchased"]),
        text=raw,
        raw_text=raw,
    )


def infer_venue_from_offers(
    offers: List[ClueOffer], roi_config: Optional[dict] = None
) -> Optional[str]:
    roi = roi_config or load_roi_config()
    cost_to_venue: Dict[int, str] = {}
    for key, venue in (roi.get("venues") or {}).items():
        cost = venue.get("clue_buy_cost")
        if cost:
            cost_to_venue[int(cost)] = key
    prices = {int(o.price) for o in offers if o.price and int(o.price) > 0}
    matches = {cost_to_venue[p] for p in prices if p in cost_to_venue}
    return next(iter(matches)) if len(matches) == 1 else None


def parse_final_bid_texts(
    rank_texts: List[str],
    bid_texts: Optional[List[Optional[int]]] = None,
    my_bid_text: Optional[str] = None,
    remaining_text: Optional[str] = None,
    min_bid_text: Optional[str] = None,
    step_options: Optional[List[int]] = None,
    timer_text: Optional[str] = None,
) -> FinalBidState:
    ranks: List[BidRanking] = []
    bids = list(bid_texts or [])
    for index, text in enumerate(rank_texts):
        raw = str(text or "")
        rank_match = re.search(
            r"(?:(\d)\s*(?:st|nd|rd|th)|第\s*(\d)|(\d)\s*名)", raw, re.IGNORECASE
        )
        rank = 0
        if rank_match:
            rank = int(next(group for group in rank_match.groups() if group))
        elif index < 4:
            rank = index + 1
        players = re.findall(r"(\dP|我|你)", raw)
        if "我" in players:
            player = "我"
        elif players:
            player = players[-1]
        else:
            player = ""
        bid = bids[index] if index < len(bids) and bids[index] is not None else None
        if bid is None:
            values = re.findall(r"[\d][\d,]{2,}", raw)
            if values:
                bid = _parse_int(values[-1])
        ranks.append(
            BidRanking(
                rank=rank or index + 1,
                player=player,
                bid=int(bid or 0),
                is_self=player == "我",
                player_verified=bool(player),
            )
        )

    my_bid = parse_value(my_bid_text) if my_bid_text else None
    remaining = 5
    if remaining_text:
        match = re.search(r"(\d+)\s*/\s*(\d+)", remaining_text)
        if match:
            remaining = int(match.group(1))
        else:
            match = re.search(r"(\d+)", remaining_text)
            if match:
                remaining = int(match.group(1))
    remaining = max(0, min(5, remaining))

    min_bid = parse_value(min_bid_text) if min_bid_text else None
    max_bid = max((row.bid for row in ranks), default=0)
    leading = next((row for row in ranks if row.is_self and row.rank == 1), None)
    timer_sec = parse_seconds(timer_text or "")
    if timer_sec is None and timer_text:
        match = re.search(r"\d+(?:\.\d+)?", timer_text)
        if match:
            timer_sec = float(match.group(0))
    return FinalBidState(
        rankings=ranks,
        rank_bid_values=[row.bid for row in ranks],
        my_bid=my_bid,
        remaining_bids=remaining,
        max_bids=5,
        min_bid=min_bid,
        step_options=list(step_options or []),
        is_leading=leading is not None
        or (my_bid is not None and my_bid >= max_bid > 0),
        timer_sec=timer_sec,
    )


def _repair_missing_thousands(value: int, peer_value: int) -> int:
    if value <= 0 or value >= 1000 or peer_value < 100_000:
        return value
    candidate = value * 1000
    if 0.4 * peer_value <= candidate <= 1.6 * peer_value:
        return candidate
    return value


def parse_debrief_texts(
    title_text: str,
    winner_name: str,
    box_value_text: str,
    winner_cost_text: str,
    winner_profit_text: str,
    other_pnl_texts: Iterable[str],
    quality_counts: Optional[Dict[int, int]] = None,
    quality_counts_confidence: str = "",
) -> Optional[DebriefGroundTruth]:
    raw_title = str(title_text or "")
    compact_title = re.sub(r"\s+", "", raw_title).upper()
    won = "BIDWON" in compact_title or "满载而归" in raw_title
    lost = (
        "BIDLOST" in compact_title
        or "BIDIOST" in compact_title
        or "失之交臂" in raw_title
        or "焉知非福" in raw_title
    )
    if not won and not lost:
        return None
    outcome = "won" if won else "lost"

    box_value = parse_value(box_value_text) or 0
    winner_cost = parse_value(winner_cost_text) or 0
    winner_cost = _repair_missing_thousands(winner_cost, box_value)
    box_value = _repair_missing_thousands(box_value, winner_cost)
    winner_profit = parse_signed_value(winner_profit_text)
    if (
        winner_profit is not None
        and winner_cost > 0
        and (int(winner_cost) + int(winner_profit)) > 0
    ):
        implied_box = int(winner_cost) + int(winner_profit)
        if box_value <= 0 or box_value < implied_box * 0.25:
            box_value = implied_box
    if winner_profit is None:
        winner_profit = 0
    if box_value > 0 and winner_cost > 0:
        winner_profit = int(box_value) - int(winner_cost)

    if isinstance(other_pnl_texts, str):
        other_pnl_texts = [other_pnl_texts]
    raw = " ".join(str(text or "") for text in other_pnl_texts)
    seats: List[int] = []
    for match in _DEBRIEF_SEAT.finditer(raw):
        seat = int(match.group(1))
        if seat not in seats:
            seats.append(seat)
    amounts = list(_DEBRIEF_AMOUNT.finditer(_DEBRIEF_SEAT.sub(" ", raw)))
    pnls: Dict[str, int] = {}
    if len(seats) == 3 and len(amounts) >= 3:
        for seat, amount_match in zip(seats, amounts[:3]):
            marker = (amount_match.group(1) or "").strip()
            value = parse_value(amount_match.group(2))
            if value is None:
                continue
            if marker in ("亏损", "负", "-", "−", "－"):
                signed = -abs(value)
            elif marker == "+":
                signed = abs(value)
            elif winner_profit > 0:
                signed = -abs(value)
            else:
                signed = abs(value)
            pnls[f"{seat}P"] = signed
    if len(pnls) == 3:
        winner_seat = ({1, 2, 3, 4} - {int(seat[0]) for seat in pnls}).pop()
        pnls[f"{winner_seat}P"] = winner_profit

    counts: Dict[int, int] = {}
    for raw_quality, raw_count in (quality_counts or {}).items():
        try:
            quality, count = int(raw_quality), int(raw_count)
        except (TypeError, ValueError):
            continue
        if 1 <= quality <= 5 and count > 0:
            counts[quality] = count

    return DebriefGroundTruth(
        outcome=outcome,  # type: ignore[arg-type]
        winner_name=str(winner_name or "").strip(),
        box_value=int(box_value),
        winner_cost=int(winner_cost),
        winner_profit=int(winner_profit),
        player_pnls=pnls,
        quality_counts=counts,
        quality_counts_confidence=(
            quality_counts_confidence
            if quality_counts_confidence in ("high", "low")
            else ""
        ),
    )


class DebriefStabilizer:
    """Latch a settlement whose rolling totals have stopped moving."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._last_box = 0
        self._last_cost = 0
        self._stable_count = 0
        self._latched: Optional[DebriefGroundTruth] = None
        self._counts_max: Dict[int, int] = {}

    def update(
        self,
        gt: Optional[DebriefGroundTruth],
        expected_total: Optional[int] = None,
    ) -> Optional[DebriefGroundTruth]:
        if gt is None:
            return self._latched
        for quality, count in gt.quality_counts.items():
            quality, count = int(quality), int(count)
            if count > self._counts_max.get(quality, 0):
                self._counts_max[quality] = count
        counts = dict(sorted(self._counts_max.items()))
        confidence = ""
        if counts and expected_total is not None and int(expected_total) > 0:
            total = int(expected_total)
            delta = abs(sum(counts.values()) - total)
            confidence = "low" if delta > max(1, int(total * 0.1)) else "high"
        gt = gt.model_copy(
            update={"quality_counts": counts, "quality_counts_confidence": confidence}
        )
        if self._latched is not None:
            can_upgrade = (
                gt.box_value > 0
                and gt.winner_cost > 0
                and gt.winner_profit == gt.box_value - gt.winner_cost
                and (len(gt.player_pnls), gt.box_value)
                > (len(self._latched.player_pnls), self._latched.box_value)
            )
            if not can_upgrade:
                self._latched = self._latched.model_copy(
                    update={
                        "quality_counts": counts,
                        "quality_counts_confidence": confidence,
                    }
                )
                return self._latched
            self._latched = None
        if (
            gt.box_value > 0
            and gt.winner_cost > 0
            and gt.box_value == self._last_box
            and gt.winner_cost == self._last_cost
        ):
            self._stable_count += 1
        else:
            self._stable_count = 1 if gt.box_value > 0 else 0
        self._last_box = gt.box_value
        self._last_cost = gt.winner_cost
        complete = bool(
            gt.winner_profit == gt.box_value - gt.winner_cost
            and gt.box_value > 0
            and gt.winner_cost > 0
            and (len(gt.player_pnls) >= 2 or self._stable_count >= 3)
        )
        gt.is_complete = complete
        if complete:
            self._latched = gt.model_copy(deep=True)
            self._latched.is_complete = True
            return self._latched
        return gt


def apply_clue_text(full_text: str, clues: AggregateClues) -> None:
    """Apply clue-log sentence regexes to already OCR'd text."""
    full_text = full_text.replace("，", ",").replace("．", ".").replace("乙级", "Z级")

    for match in re.finditer(r"所有([CBASZ])级藏品的总占格数为(\d+)格", full_text):
        quality = LABEL_TO_QUALITY[match.group(1)]
        clues.by_quality.setdefault(quality, StatRow()).total_cells = int(
            match.group(2)
        )
        _add_raw(clues, match.group(0))

    for match in re.finditer(
        r"所有([CBASZ])级藏品的总(?:件数|数量)为(\d+)件?", full_text
    ):
        quality = LABEL_TO_QUALITY[match.group(1)]
        clues.by_quality.setdefault(quality, StatRow()).count = int(match.group(2))
        _add_raw(clues, match.group(0))

    for match in re.finditer(
        r"所有([CBASZ])级藏品的总价值为([\d,\.]+)\s*([KkMm万]?)", full_text
    ):
        quality = LABEL_TO_QUALITY[match.group(1)]
        value = parse_value(match.group(2) + (match.group(3) or ""))
        if value is not None:
            row = clues.by_quality.setdefault(quality, StatRow())
            row.total_value = value
            row.total_value_tolerance = 0
            _add_raw(clues, match.group(0))

    for match in re.finditer(
        r"所有([CBASZ])级藏品的平均单[价件价值]*为([\d,\.]+)\s*([KkMm万]?)",
        full_text,
    ):
        quality = LABEL_TO_QUALITY[match.group(1)]
        value = parse_value(match.group(2) + (match.group(3) or ""))
        if value is not None:
            row = clues.by_quality.setdefault(quality, StatRow())
            row.avg_value = float(value)
            row.avg_value_tolerance = 1
            _add_raw(clues, match.group(0))

    cat_pattern = "|".join(NAME_TO_CATEGORY.keys())
    for match in re.finditer(
        rf"({cat_pattern})(?:类)?藏品的平均单[价件价值]*为([\d,\.]+)\s*([KkMm万]?)",
        full_text,
    ):
        category = NAME_TO_CATEGORY[match.group(1)]
        value = parse_value(match.group(2) + (match.group(3) or ""))
        if value is not None and value >= 300:
            row = clues.by_category.setdefault(category, StatRow())
            row.avg_value = float(value)
            row.avg_value_tolerance = 1
            _add_raw(clues, match.group(0))

    for match in re.finditer(rf"({cat_pattern})(?:类)?藏品的总件数为(\d+)件?", full_text):
        category = NAME_TO_CATEGORY[match.group(1)]
        clues.by_category.setdefault(category, StatRow()).count = int(match.group(2))
        _add_raw(clues, match.group(0))

    for match in re.finditer(rf"({cat_pattern})(?:类)?藏品的总占格数为(\d+)", full_text):
        category = NAME_TO_CATEGORY[match.group(1)]
        clues.by_category.setdefault(category, StatRow()).total_cells = int(
            match.group(2)
        )
        _add_raw(clues, match.group(0))

    for match in re.finditer(
        rf"({cat_pattern})(?:类)?藏品的总价值为([\d,\.]+)\s*([KkMm万]?)", full_text
    ):
        category = NAME_TO_CATEGORY[match.group(1)]
        value = parse_value(match.group(2) + (match.group(3) or ""))
        if value is not None:
            row = clues.by_category.setdefault(category, StatRow())
            row.total_value = value
            row.total_value_tolerance = 0
            _add_raw(clues, match.group(0))

    for match in re.finditer(
        r"占格恰好为(\d+)格的藏品.*?平均单[价件价值]*为([\d,\.]+)\s*([KkMm万]?)",
        full_text,
    ):
        size = int(match.group(1))
        value = parse_value(match.group(2) + (match.group(3) or ""))
        if value is not None:
            row = clues.by_cell_size.setdefault(size, StatRow())
            row.avg_value = float(value)
            row.avg_value_tolerance = 1
            _add_raw(clues, match.group(0))

    for match in re.finditer(r"(?:盲盒内|所有)藏品的总件数为(\d+)", full_text):
        clues.total_items = int(match.group(1))
        _add_raw(clues, match.group(0))

    for match in re.finditer(
        r"(?:最高品质|最高稀有度)(?:藏品)?(?:为|是)([CBASZ])级?", full_text
    ):
        quality = LABEL_TO_QUALITY[match.group(1)]
        clues.highest_quality = (
            min(clues.highest_quality, quality) if clues.highest_quality else quality
        )
        _add_raw(clues, match.group(0))

    for match in re.finditer(r"(?:不含|没有|不存在)([CBASZ])级", full_text):
        quality = LABEL_TO_QUALITY[match.group(1)]
        row = clues.by_quality.setdefault(quality, StatRow())
        row.count = 0
        row.total_cells = 0
        _add_raw(clues, match.group(0))

    for match in re.finditer(r"(?:已揭示|显示)(?:所有|全部)([CBASZ])级藏品", full_text):
        quality = LABEL_TO_QUALITY[match.group(1)]
        if quality not in clues.exhausted_qualities:
            clues.exhausted_qualities.append(quality)
        _add_raw(clues, match.group(0))

    for match in re.finditer(
        rf"(?:已揭示|显示)(?:所有|全部)?({cat_pattern})(?:品类下|类)?(?:所有|全部)藏品",
        full_text,
    ):
        category = NAME_TO_CATEGORY[match.group(1)]
        if category not in clues.exhausted_categories:
            clues.exhausted_categories.append(category)
        _add_raw(clues, match.group(0))


def merge_stat(target: StatRow, source: StatRow) -> None:
    if source.count is not None:
        target.count = source.count
    if source.total_value is not None:
        target.total_value = source.total_value
        target.total_value_tolerance = source.total_value_tolerance
    if source.avg_value is not None:
        target.avg_value = source.avg_value
        target.avg_value_tolerance = source.avg_value_tolerance
    if source.total_cells is not None:
        target.total_cells = source.total_cells


def _add_raw(clues: AggregateClues, text: str) -> None:
    if text not in clues.raw_texts:
        clues.raw_texts.append(text)
