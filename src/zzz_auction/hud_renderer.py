"""Off-screen Pillow RGBA renderer for the 3-row tactical floating HUD."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

BASE_WIDTH = 356
BASE_HEIGHT = 124

_Q_LABELS = {1: "C", 2: "B", 3: "A", 4: "S", 5: "Z"}
_ACTION_LABELS = {
    "raise": "加价",
    "hold": "保持领先",
    "abandon": "放弃加价",
    "buy": "买线索",
    "skip": "不买",
    "bid": "拍线索",
    "pass": "不拍",
    "locked": "锁仓",
}

_FONT_CACHE: Dict[Tuple[bool, int], ImageFont.ImageFont] = {}


def _load_font(bold: bool, size: int) -> ImageFont.ImageFont:
    key = (bold, max(8, int(size)))
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached

    candidates = (
        [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
        ]
    )
    font: Optional[ImageFont.ImageFont] = None
    for path in candidates:
        if Path(path).exists():
            try:
                font = ImageFont.truetype(path, key[1])
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def wan(n: Any) -> str:
    if n is None:
        return "--"
    try:
        val = float(n)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(val):
        return "--"
    sign = "-" if val < 0 else ""
    a = abs(val)
    if a >= 100_000_000:
        return f"{sign}{a / 100_000_000:.2f}亿"
    if a >= 10_000:
        return f"{sign}{a / 10_000:.1f}万"
    return f"{int(round(val)):,}"


def wan_short(n: Any) -> str:
    if n is None:
        return "--"
    try:
        val = float(n)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(val):
        return "--"
    sign = "-" if val < 0 else ""
    a = abs(val)
    if a >= 100_000_000:
        return f"{sign}{a / 100_000_000:.1f}亿"
    if a >= 10_000:
        return f"{sign}{int(round(a / 10_000))}万"
    return str(int(round(val)))


def _is_debrief(st: Dict[str, Any]) -> bool:
    return bool(
        st
        and st.get("debrief")
        and (st.get("screen_type") == "debrief" or st.get("phase") == "结算")
    )


def _fit_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int
) -> str:
    if max_w <= 6 or not text:
        return ""
    if draw.textlength(text, font=font) <= max_w:
        return text
    ell = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + ell, font=font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo] + ell) if lo > 0 else ""


def _with_early_bid_cost_hint(
    tail: str,
    snipe: Dict[str, Any],
    st: Dict[str, Any],
) -> str:
    """Append the observed early-bid cost during the R2~R4 snipe window."""
    phase = str(st.get("phase") or "")
    round_num = st.get("round_num")
    try:
        round_num = int(round_num) if round_num is not None else 0
    except (TypeError, ValueError):
        round_num = 0
    if "抢拍阶段" in phase or not (2 <= round_num <= 4):
        return tail
    if snipe.get("triggered") or str(snipe.get("decision") or "") == "triggered":
        return tail
    cost = snipe.get("early_bid_cost")
    if cost is None:
        cost = st.get("early_bid_cost")
    if cost is None:
        return tail
    hint = f"提前竞拍成本 {wan_short(cost)}"
    return f"{tail} · {hint}" if tail else hint


def _ppg_shadow_tag(ppg: Any) -> str:
    """Format the compact early-stage PPG shadow tag (telemetry only)."""
    if not isinstance(ppg, dict):
        return ""
    action = str(ppg.get("action") or "")
    if not action:
        return ""
    kind = str(ppg.get("kind") or "")
    if not kind:
        if action in ("buy", "skip"):
            kind = "buy"
        elif action in ("bid", "pass"):
            kind = "auction"
        elif action in ("snipe", "wait"):
            kind = "snipe"
    card_index = ppg.get("card_index")
    if kind == "buy":
        label = (
            f"买#{card_index}" if action == "buy" and card_index is not None else "跳过"
        )
    elif kind == "auction":
        label = (
            f"拍#{card_index}" if action == "bid" and card_index is not None else "让拍"
        )
    elif kind == "snipe":
        label = "抢拍" if action == "snipe" else "观望"
    else:
        label = str(ppg.get("label") or action)
    conf = ppg.get("confidence")
    try:
        conf_text = f" ({float(conf):.0%})" if conf is not None else ""
    except (TypeError, ValueError):
        conf_text = ""
    return f"PPG影子: {label}{conf_text}"


def _append_ppg_shadow(tail: str, ppg: Any) -> str:
    tag = _ppg_shadow_tag(ppg)
    if not tag:
        return tail
    return f"{tail} · {tag}" if tail else tag


def _build_action(
    st: Dict[str, Any],
    advice: Optional[Dict[str, Any]],
    cap: Optional[Dict[str, Any]] = None,
    pred: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, str, str]:
    """Return ``(tone, tag, text, tail)`` where tone is good|bad|warn|idle."""
    cap = cap or {}
    if _is_debrief(st):
        db = st["debrief"]
        tag = "落槌" if db.get("outcome") == "won" else "结算"
        head = "BID WON" if db.get("outcome") == "won" else "BID LOST"
        winner = db.get("winner_name") or "获拍者"
        cost = db.get("winner_cost")
        text = f"{head} · {winner}" + (f" 以 {wan_short(cost)} 竞得" if cost else "")
        tail = "已写入结算记录" if db.get("is_complete") else "结算识别中"
        return ("idle", tag, text, tail)

    # Surface the capture state before stale/empty advice: an idle HUD with no
    # frames is indistinguishable from a broken predictor otherwise.
    last_error = cap.get("last_error")
    if last_error:
        return ("warn", "捕获异常", str(last_error), "")
    if "running" in cap and not cap.get("running"):
        return ("warn", "未捕获", "请点击控制盒「开始持续捕获」", "")
    if not st.get("in_auction"):
        return ("idle", "监控中", "等待进入拍卖界面", "")

    if not advice:
        return ("idle", "观望", "当前阶段无操作建议", "")

    snipe = advice.get("snipe") or {}
    phase = str(st.get("phase") or "")
    # 抢拍阶段 means the rush has already happened (the button is greyed out and
    # the game is heading straight into the final auction). Never show a snipe
    # recommendation ("watch whether an opponent snipes first") on that screen.
    snipe_triggered = (
        bool(snipe.get("triggered"))
        or str(snipe.get("decision") or "") == "triggered"
        or "抢拍阶段" in phase
    )
    if snipe_triggered:
        pred_data = pred if isinstance(pred, dict) else {}
        ev = pred_data.get("expected_total")
        if ev is None:
            ev = snipe.get("expected_total")
        bid_cap = pred_data.get("recommended_bid_fair")
        if bid_cap is None:
            bid_cap = snipe.get("recommended_bid_fair")
        tail_parts: List[str] = []
        if ev is not None:
            tail_parts.append(f"E[V] {wan(ev)}")
        if bid_cap is not None:
            tail_parts.append(f"建议上限 {wan(bid_cap)}")
        tail = " · ".join(tail_parts) if tail_parts else "守住估值上限 · 谨慎出价"
        tail = _append_ppg_shadow(tail, snipe.get("ppg_shadow"))
        return (
            "warn",
            "抢拍已触发",
            "抢拍已触发 · 即将进入最终拍卖",
            tail,
        )

    fb = advice.get("final_bid") or {}
    fb_act = fb.get("action")
    if fb_act and fb_act != "wait":
        target = (
            f"目标 {wan(fb.get('target_bid'))}"
            if fb.get("target_bid") is not None
            else ""
        )
        rem = fb.get("remaining_bids")
        quota = f" · 余{rem}/{fb.get('max_bids', 5)}" if rem is not None else ""
        s1_warn = bool((fb.get("system1_signal") or {}).get("warning"))
        tone = (
            "bad"
            if fb_act == "abandon"
            else ("warn" if (s1_warn and fb_act == "raise") else "good")
        )
        tail = f"{target}{quota}".strip()
        if s1_warn:
            tail = f"{tail} · S1预警" if tail else "S1预警"
        ppg = fb.get("ppg_shadow")
        if isinstance(ppg, dict) and ppg.get("action"):
            ppg_act = str(ppg.get("action"))
            if ppg.get("guard_triggered"):
                ppg_tag = "PPG护栏弃"
            elif ppg_act == "hold":
                ppg_tag = "PPG稳"
            elif ppg_act == "abandon":
                ppg_tag = "PPG弃"
            else:
                inc_w = int(ppg.get("increment") or 0) // 10000
                ppg_tag = f"PPG+{inc_w}w" if inc_w > 0 else "PPG加"
            if ppg.get("s2_warning") == "overestimate" and not ppg.get(
                "guard_triggered"
            ):
                ppg_tag += "(高估)"
            tail = f"{tail} · {ppg_tag}" if tail else ppg_tag
        return (
            tone,
            _ACTION_LABELS.get(fb_act, str(fb_act)),
            str(fb.get("instruction") or fb.get("reason") or ""),
            tail,
        )

    ca = advice.get("clue_auction") or {}
    ca_act = ca.get("action")
    if ca_act in ("bid", "pass", "locked"):
        card = f" #{ca['card_index']}" if ca.get("card_index") is not None else ""
        ca_bid = (
            ca.get("next_bid")
            if ca.get("next_bid") is not None
            else ca.get("current_bid")
        )
        tail = (
            f"需{wan_short(ca_bid)}/WTP {wan_short(ca.get('max_wtp'))}"
            if ca_act == "bid"
            else ""
        )
        tail = _with_early_bid_cost_hint(tail, snipe, st)
        tail = _append_ppg_shadow(tail, ca.get("ppg_shadow"))
        tone = "good" if ca_act == "bid" else ("warn" if ca_act == "locked" else "bad")
        tag = ("拍线索" if ca_act == "bid" else _ACTION_LABELS[ca_act]) + card
        return (tone, tag, str(ca.get("reason") or ""), tail)

    cb = advice.get("clue_buy") or {}
    cb_act = cb.get("action")
    if cb_act in ("buy", "skip"):
        card = f" #{cb['card_index']}" if cb.get("card_index") is not None else ""
        tail = (
            f"净+{wan_short(cb.get('net_gain'))}"
            if cb.get("net_gain") is not None
            else ""
        )
        tail = _with_early_bid_cost_hint(tail, snipe, st)
        tail = _append_ppg_shadow(tail, cb.get("ppg_shadow"))
        tone = "good" if cb_act == "buy" else "bad"
        return (tone, _ACTION_LABELS[cb_act] + card, str(cb.get("reason") or ""), tail)

    return ("idle", "观望", "当前阶段无操作建议", "")


def _extract_ppg_shadow_row(
    st: Dict[str, Any], advice: Optional[Dict[str, Any]]
) -> Tuple[str, str, str]:
    """Return (tone, badge, detail_text) for the dedicated Row 4 PPG v5 bar."""
    if not st.get("in_auction") or not isinstance(advice, dict):
        return ("idle", "PPG v5", "等待进入拍卖阶段后生成模型影子建议")
    sn = advice.get("snipe") or {}
    phase = str(st.get("phase") or "")
    snipe_triggered = (
        bool(sn.get("triggered"))
        or str(sn.get("decision") or "") == "triggered"
        or "抢拍阶段" in phase
    )
    fb = advice.get("final_bid") or {}
    ca = advice.get("clue_auction") or {}
    cb = advice.get("clue_buy") or {}

    ppg: Optional[Dict[str, Any]] = None
    main_act = ""
    if snipe_triggered and isinstance(sn.get("ppg_shadow"), dict):
        ppg = sn["ppg_shadow"]
        main_act = "wait"
    elif fb.get("action") and fb.get("action") != "wait" and isinstance(fb.get("ppg_shadow"), dict):
        ppg = fb["ppg_shadow"]
        main_act = str(fb.get("action") or "")
    elif ca.get("action") in ("bid", "pass", "locked") and isinstance(ca.get("ppg_shadow"), dict):
        ppg = ca["ppg_shadow"]
        main_act = str(ca.get("action") or "")
    elif cb.get("action") in ("buy", "skip") and isinstance(cb.get("ppg_shadow"), dict):
        ppg = cb["ppg_shadow"]
        main_act = str(cb.get("action") or "")
    elif isinstance(sn.get("ppg_shadow"), dict):
        ppg = sn["ppg_shadow"]
        main_act = "snipe" if sn.get("should_snipe") else "wait"

    if not isinstance(ppg, dict) or not ppg.get("action"):
        return ("idle", "PPG v5", "当前帧暂无 PPG 模型输出")

    act = str(ppg.get("action") or "")
    conf = ppg.get("confidence")
    conf_str = f" ({float(conf):.0%})" if conf is not None else ""
    label = str(ppg.get("label") or _ACTION_LABELS.get(act, act))
    if ppg.get("guard_triggered"):
        label = "护栏禁拍·弃权"
    elif act == "raise" and ppg.get("increment"):
        inc_w = int(ppg.get("increment") or 0) // 10000
        if inc_w > 0:
            label = f"加价 +{inc_w}万"
    elif act in ("buy", "bid") and ppg.get("card_index") is not None:
        label = f"{'买' if act == 'buy' else '拍'}线索 #{ppg['card_index']}"

    diverged = bool(main_act and act and main_act != act and not (main_act == "locked" and act == "pass"))
    parts = [f"{label}{conf_str}"]
    if ppg.get("est_value") is not None:
        parts.append(f"修正估 {wan(ppg['est_value'])}")
    if ppg.get("s2_warning") == "overestimate":
        parts.append("⚠S2疑高估")
    elif ppg.get("s2_warning") == "underestimate":
        parts.append("S2疑低估")
    if diverged:
        parts.append("⚡与主建议分歧")

    tone = "diff" if diverged or ppg.get("guard_triggered") else ("bad" if act in ("abandon", "skip", "pass") else "cyan")
    badge = "PPG 分歧" if diverged else "PPG v5"
    return (tone, badge, " · ".join(parts))


def render_hud_image(
    payload: Dict[str, Any],
    *,
    scale: float = 1.0,
    capture_excluded: bool = True,
    click_through: bool = True,
) -> Image.Image:
    """Render the 3-row HUD as a transparent-ready RGBA image."""
    s = max(0.75, min(2.5, float(scale or 1.0)))
    w = int(round(BASE_WIDTH * s))
    h = int(round(BASE_HEIGHT * s))

    def px(v: float) -> int:
        return int(round(v * s))

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    border_col = (
        (239, 68, 68, 240)
        if not capture_excluded
        else ((240, 180, 41, 210) if not click_through else (43, 49, 57, 240))
    )
    draw.rounded_rectangle(
        (0, 0, w - 1, h - 1),
        radius=px(6),
        fill=(12, 15, 19, 242),
        outline=border_col,
        width=max(1, px(1)),
    )

    row1_h = px(30)
    row2_h = px(44)
    draw.rectangle((1, 1, w - 2, row1_h), fill=(240, 180, 41, 12))
    draw.line((1, row1_h, w - 2, row1_h), fill=(36, 42, 49, 255), width=1)
    draw.line(
        (1, row1_h + row2_h, w - 2, row1_h + row2_h), fill=(36, 42, 49, 255), width=1
    )

    st = payload.get("state") or {}
    pred = payload.get("prediction")
    cap = payload.get("capture") or {}
    advice = payload.get("advice")
    meta = payload.get("meta") or {}

    f_grip = _load_font(True, px(11))
    f_venue = _load_font(True, px(9.5))
    f_phase = _load_font(True, px(10))
    f_alert = _load_font(False, px(9.5))
    f_lbl = _load_font(False, px(8))
    f_val = _load_font(True, px(12.5))
    f_val_dim = _load_font(True, px(11))
    f_intel = _load_font(False, px(8.5))
    f_tag = _load_font(True, px(9.5))
    f_act = _load_font(False, px(10))

    # ---------- Row 1 ----------
    x = px(8)
    draw.text((x, px(7)), "⠿", font=f_grip, fill=(240, 180, 41, 200))
    x += px(14)

    dot_col = (
        (239, 68, 68, 255)
        if not capture_excluded
        else (
            (240, 180, 41, 255)
            if st.get("in_auction")
            else ((61, 220, 132, 255) if cap.get("running") else (85, 96, 112, 255))
        )
    )
    dot_r = max(2, px(2.8))
    cy1 = row1_h // 2
    draw.ellipse((x, cy1 - dot_r, x + dot_r * 2, cy1 + dot_r), fill=dot_col)
    x += dot_r * 2 + px(6)

    venues = {
        v.get("id"): v.get("name")
        for v in meta.get("venues") or []
        if isinstance(v, dict)
    }
    cur_venue = meta.get("venue") or st.get("venue") or ""
    venue_name = (
        ((advice or {}).get("venue") or {}).get("name") or venues.get(cur_venue) or "—"
    )
    vw = int(draw.textlength(venue_name, font=f_venue)) + px(10)
    draw.rounded_rectangle(
        (x, px(6), x + vw, row1_h - px(6)),
        radius=px(2),
        fill=(240, 180, 41, 22),
        outline=(240, 180, 41, 100),
        width=1,
    )
    draw.text((x + px(5), px(8)), venue_name, font=f_venue, fill=(240, 180, 41, 255))
    x += vw + px(6)

    banner = (advice or {}).get("phase_banner")
    if banner:
        parts = str(banner).split("｜")
        if len(parts) > 1:
            parts.pop(0)
        phase_text = "｜".join(parts)
    else:
        if st.get("in_auction"):
            phase_text = f"R{st.get('round_num') or '?'} · {st.get('phase') or st.get('screen_type') or ''}"
        elif st.get("screen_type") == "matching_confirm":
            phase_text = "匹配确认"
        elif st.get("screen_type") == "debrief":
            phase_text = "本局结算"
        else:
            phase_text = "监控中" if cap.get("running") else "待机"
        if st.get("countdown_sec") is not None:
            phase_text += f" · {int(round(float(st['countdown_sec'])))}s"

    alerts: List[str] = (advice or {}).get("alerts") or []
    alert_text = f"⚠ {alerts[0]}" if alerts else ""
    alert_max_w = px(118) if alert_text else 0
    alert_fit = _fit_text(draw, alert_text, f_alert, alert_max_w)
    alert_w = int(draw.textlength(alert_fit, font=f_alert)) if alert_fit else 0
    phase_fit = _fit_text(draw, phase_text, f_phase, w - x - alert_w - px(14))
    draw.text((x, px(8)), phase_fit, font=f_phase, fill=(199, 208, 219, 255))
    if alert_fit:
        draw.text(
            (w - alert_w - px(8), px(8)),
            alert_fit,
            font=f_alert,
            fill=(251, 191, 36, 255),
        )

    # ---------- Row 2 ----------
    y2 = row1_h + px(4)
    intel_w = px(92)
    metrics_w = w - px(16) - intel_w
    col_w = metrics_w // 4

    debrief_mode = _is_debrief(st)
    if debrief_mode:
        db = st["debrief"]
        counts = db.get("quality_counts") or {}
        vals = [int(counts.get(str(q), counts.get(q, 0)) or 0) for q in (1, 2, 3, 4, 5)]
        total_cnt = sum(vals)
        profit = db.get("winner_profit")
        p_col = (
            (239, 68, 68, 255)
            if (profit is not None and profit < 0)
            else (61, 220, 132, 255)
        )
        cols = [
            ("实际总价值", wan(db.get("box_value")), (240, 180, 41, 255), f_val),
            ("获拍者开销", wan(db.get("winner_cost")), (125, 211, 252, 255), f_val),
            ("获拍者净利", wan(profit), p_col, f_val),
            (
                "品质 C/B/A/S/Z",
                "·".join(map(str, vals)) if total_cnt > 0 else "未识别",
                (154, 166, 180, 255),
                f_val_dim,
            ),
        ]
    else:
        cl = st.get("clues") or {}
        rmin, rmax = cl.get("ref_min"), cl.get("ref_max")
        if rmin is not None and rmax is not None:
            ref_txt = f"{wan_short(rmin)}~{wan_short(rmax)}"
        elif rmin is not None:
            ref_txt = f"≥{wan_short(rmin)}"
        elif rmax is not None:
            ref_txt = f"≤{wan_short(rmax)}"
        else:
            ref_txt = "--"
        cols = [
            (
                "期望总价值",
                wan(pred["expected_total"]) if pred else "--",
                (240, 180, 41, 255),
                f_val,
            ),
            (
                "P25 ~ P75",
                f"{wan_short(pred['p25'])}~{wan_short(pred['p75'])}" if pred else "--",
                (125, 211, 252, 255),
                f_val,
            ),
            (
                "建议上限",
                wan(pred["recommended_bid_fair"]) if pred else "--",
                (61, 220, 132, 255),
                f_val,
            ),
            ("整盒参考区间", ref_txt, (154, 166, 180, 255), f_val_dim),
        ]

    for idx, (k_txt, v_txt, v_col, v_font) in enumerate(cols):
        cx = px(8) + idx * col_w
        if idx > 0:
            draw.line(
                (cx, row1_h + px(5), cx, row1_h + row2_h - px(5)),
                fill=(36, 42, 49, 255),
                width=1,
            )
        pad_l = px(6) if idx > 0 else 0
        k_fit = _fit_text(draw, k_txt, f_lbl, col_w - pad_l - px(3))
        v_fit = _fit_text(draw, v_txt, v_font, col_w - pad_l - px(3))
        draw.text((cx + pad_l, y2), k_fit, font=f_lbl, fill=(111, 123, 138, 255))
        draw.text((cx + pad_l, y2 + px(13)), v_fit, font=v_font, fill=v_col)

    ix = px(8) + 4 * col_w
    draw.line(
        (ix, row1_h + px(5), ix, row1_h + row2_h - px(5)),
        fill=(36, 42, 49, 255),
        width=1,
    )
    if cap.get("last_error"):
        err_fit = _fit_text(
            draw, "⚠ " + str(cap["last_error"]), f_intel, intel_w - px(8)
        )
        draw.text(
            (ix + px(6), y2 + px(7)), err_fit, font=f_intel, fill=(251, 191, 36, 255)
        )
    elif debrief_mode:
        db = st["debrief"]
        counts = db.get("quality_counts") or {}
        total_cnt = sum(
            int(counts.get(str(q), counts.get(q, 0)) or 0) for q in (1, 2, 3, 4, 5)
        )
        conf = db.get("quality_counts_confidence")
        conf_txt = (
            "✓ 与盘面一致"
            if conf == "high"
            else (
                "⚠ 不一致仅参考"
                if conf == "low"
                else ("置信度未知" if total_cnt > 0 else "⚠ 盘点失败")
            )
        )
        i_col = (
            (251, 191, 36, 255)
            if (conf == "low" or total_cnt == 0)
            else (147, 161, 179, 255)
        )
        draw.text(
            (ix + px(6), y2 + px(2)),
            _fit_text(
                draw,
                f"品质盘点 {total_cnt}件" if total_cnt > 0 else "品质盘点 --",
                f_intel,
                intel_w - px(8),
            ),
            font=f_intel,
            fill=(214, 222, 232, 255),
        )
        draw.text(
            (ix + px(6), y2 + px(16)),
            _fit_text(draw, conf_txt, f_intel, intel_w - px(8)),
            font=f_intel,
            fill=i_col,
        )
    else:
        n_items = len(st.get("board_items") or [])
        cl = st.get("clues") or {}
        n_clue = (
            len(cl.get("by_quality") or {})
            + len(cl.get("by_category") or {})
            + len(cl.get("by_cell_size") or {})
            + (1 if cl.get("total_items") is not None else 0)
        )
        kr = (
            f"{wan_short(pred['known_min'])}~{wan_short(pred['known_max'])}"
            if pred
            else "--"
        )
        draw.text(
            (ix + px(6), y2 + px(2)),
            _fit_text(
                draw, f"已露 {n_items} · 线索 {n_clue}", f_intel, intel_w - px(8)
            ),
            font=f_intel,
            fill=(214, 222, 232, 255),
        )
        draw.text(
            (ix + px(6), y2 + px(16)),
            _fit_text(draw, f"明牌 {kr}", f_intel, intel_w - px(8)),
            font=f_intel,
            fill=(147, 161, 179, 255),
        )

    # ---------- Row 3 ----------
    row3_h = px(28)
    y3 = row1_h + row2_h
    y4 = y3 + row3_h
    draw.line((1, y4, w - 2, y4), fill=(36, 42, 49, 255), width=1)

    tone, tag_txt, act_txt, tail_txt = _build_action(st, advice, cap, pred)
    tone_colors = {
        "good": ((61, 220, 132, 255), (61, 220, 132, 36), (61, 220, 132, 110)),
        "bad": ((239, 68, 68, 255), (239, 68, 68, 36), (239, 68, 68, 110)),
        "warn": ((251, 191, 36, 255), (251, 191, 36, 36), (251, 191, 36, 110)),
        "idle": ((154, 166, 180, 255), (148, 163, 184, 28), (148, 163, 184, 70)),
    }
    fg_c, bg_c, bd_c = tone_colors.get(tone, tone_colors["idle"])

    tx = px(8)
    tw = int(draw.textlength(tag_txt, font=f_tag)) + px(10)
    draw.rounded_rectangle(
        (tx, y3 + px(4), tx + tw, y4 - px(4)),
        radius=px(2),
        fill=bg_c,
        outline=bd_c,
        width=1,
    )
    draw.text((tx + px(5), y3 + px(6)), tag_txt, font=f_tag, fill=fg_c)
    tx += tw + px(6)

    tail_fit = _fit_text(draw, tail_txt, f_alert, px(140))
    tail_w = int(draw.textlength(tail_fit, font=f_alert)) if tail_fit else 0
    act_fit = _fit_text(draw, act_txt, f_act, w - tx - tail_w - px(14))
    draw.text((tx, y3 + px(5)), act_fit, font=f_act, fill=(232, 238, 245, 255))
    if tail_fit:
        draw.text(
            (w - tail_w - px(8), y3 + px(6)),
            tail_fit,
            font=f_alert,
            fill=(147, 161, 179, 255),
        )

    # ---------- Row 4: Dedicated PPG v5 Shadow ----------
    ppg_tone, ppg_badge, ppg_text = _extract_ppg_shadow_row(st, advice)
    ppg_colors = {
        "cyan": ((56, 189, 248, 255), (56, 189, 248, 34), (56, 189, 248, 120), (224, 242, 254, 255)),
        "diff": ((251, 191, 36, 255), (251, 191, 36, 40), (251, 191, 36, 150), (254, 243, 199, 255)),
        "bad": ((248, 113, 113, 255), (239, 68, 68, 34), (239, 68, 68, 120), (254, 226, 226, 255)),
        "idle": ((148, 163, 184, 255), (148, 163, 184, 20), (148, 163, 184, 60), (148, 163, 184, 255)),
    }
    p_fg, p_bg, p_bd, p_txt = ppg_colors.get(ppg_tone, ppg_colors["idle"])
    px4 = px(8)
    pw = int(draw.textlength(ppg_badge, font=f_intel)) + px(10)
    draw.rounded_rectangle(
        (px4, y4 + px(3), px4 + pw, h - px(4)),
        radius=px(2),
        fill=p_bg,
        outline=p_bd,
        width=1,
    )
    draw.text((px4 + px(5), y4 + px(4)), ppg_badge, font=f_intel, fill=p_fg)
    px4 += pw + px(6)
    ppg_fit = _fit_text(draw, ppg_text, f_intel, w - px4 - px(8))
    draw.text((px4, y4 + px(4)), ppg_fit, font=f_intel, fill=p_txt)

    return img
