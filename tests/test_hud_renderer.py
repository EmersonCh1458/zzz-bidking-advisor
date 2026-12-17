from zzz_auction.hud_renderer import (
    BASE_HEIGHT,
    BASE_WIDTH,
    _build_action,
    render_hud_image,
    wan,
    wan_short,
)
from zzz_auction.overlay import _to_premultiplied_bgra


def test_wan_formatting_handles_negative_values():
    assert wan(None) == "--"
    assert wan(-392_000) == "-39.2万"
    assert wan(1_403_350) == "140.3万"
    assert wan_short(-913_050) == "-91万"
    assert wan_short(120_000_000) == "1.2亿"


def test_build_action_surfaces_capture_state_before_stale_advice():
    st = {"in_auction": True}
    advice = {"clue_buy": {"action": "wait"}}

    tone, tag, text, _ = _build_action(st, advice, {"running": False})
    assert (tone, tag) == ("warn", "未捕获")
    assert "开始持续捕获" in text

    tone, tag, text, _ = _build_action(
        st, advice, {"running": True, "last_error": "mss: access denied"}
    )
    assert (tone, tag) == ("warn", "捕获异常")
    assert "access denied" in text

    tone, tag, text, _ = _build_action({"in_auction": False}, advice, {"running": True})
    assert (tone, tag) == ("idle", "监控中")
    assert "等待进入拍卖界面" in text


def test_build_action_triggers_defensive_prompt_in_snipe_phase():
    st = {"in_auction": True, "round_num": 4, "phase": "抢拍阶段"}
    advice = {
        "snipe": {
            "triggered": True,
            "decision": "triggered",
            "label": "抢拍已触发",
            "should_snipe": False,
            "reason": "抢拍已触发 · 即将进入最终拍卖",
            "expected_total": 3_000_000,
            "recommended_bid_fair": 2_600_000,
        }
    }

    tone, tag, text, tail = _build_action(
        st,
        advice,
        {"running": True},
        {"expected_total": 3_000_000, "recommended_bid_fair": 2_600_000},
    )
    assert (tone, tag) == ("warn", "抢拍已触发")
    assert text == "抢拍已触发 · 即将进入最终拍卖"
    assert "E[V]" in tail and "建议上限" in tail
    assert "先观察" not in f"{tag}{text}{tail}"


def test_build_action_keeps_r2_snipe_cost_hint_with_clue_action():
    st = {"in_auction": True, "round_num": 2, "phase": "公共线索"}
    advice = {
        "snipe": {
            "triggered": False,
            "decision": "wait",
            "early_bid_cost": 250_000,
            "should_snipe": False,
        },
        "clue_buy": {
            "action": "buy",
            "card_index": 1,
            "reason": "高性价比线索",
            "net_gain": 120_000,
        },
    }

    tone, tag, text, tail = _build_action(st, advice, {"running": True})
    assert (tone, tag) == ("good", "买线索 #1")
    assert text == "高性价比线索"
    assert "提前竞拍成本 25万" in tail
    assert "先观察" not in tail


def test_build_action_shows_next_bid_cost_for_clue_auction():
    st = {"in_auction": True, "round_num": 3, "phase": "线索拍卖"}
    advice = {
        "clue_auction": {
            "action": "bid",
            "card_index": 1,
            "current_bid": 8_000,
            "next_bid": 12_000,
            "max_wtp": 30_000,
            "reason": "下一手需出 12,000（当前最高 8,000）",
        }
    }

    tone, tag, text, tail = _build_action(st, advice, {"running": True})
    assert (tone, tag) == ("good", "拍线索 #1")
    assert "12,000" in text
    assert tail == "需1万/WTP 3万"


def test_build_action_falls_back_to_current_bid_without_next_bid():
    st = {"in_auction": True, "round_num": 3, "phase": "线索拍卖"}
    advice = {
        "clue_auction": {
            "action": "bid",
            "card_index": 2,
            "current_bid": 15_000,
            "max_wtp": 20_000,
            "reason": "当前最高价 15,000",
        }
    }

    _, tag, _, tail = _build_action(st, advice, {"running": True})
    assert tag == "拍线索 #2"
    assert tail == "需2万/WTP 2万"


def test_winutil_enable_dpi_awareness_is_safe():
    from zzz_auction import winutil

    winutil.enable_dpi_awareness()


def test_render_hud_image_auction_and_debrief_states():
    auction_payload = {
        "capture": {"running": True},
        "state": {
            "in_auction": True,
            "venue": "fuhao",
            "round_num": 5,
            "phase": "出价阶段",
            "countdown_sec": 12,
            "board_items": [{"r0": 0, "c0": 0}],
            "clues": {"ref_min": 1_150_000, "ref_max": 3_580_000, "total_items": 16},
        },
        "prediction": {
            "expected_total": 4_200_000,
            "p25": 3_600_000,
            "p75": 4_750_000,
            "recommended_bid_fair": 3_800_000,
            "known_min": 800_000,
            "known_max": 1_500_000,
        },
        "advice": {
            "venue": {"name": "富豪场"},
            "phase_banner": "富豪场｜最终拍卖｜出价阶段｜12s",
            "alerts": ["领先者 410 万"],
            "final_bid": {
                "action": "raise",
                "instruction": "加价至 4,600,000 领先",
                "target_bid": 4_600_000,
                "remaining_bids": 4,
                "max_bids": 5,
            },
        },
        "meta": {"venue": "fuhao", "venues": [{"id": "fuhao", "name": "富豪场"}]},
    }
    img = render_hud_image(
        auction_payload, scale=1.0, capture_excluded=True, click_through=True
    )
    assert img.size == (BASE_WIDTH, BASE_HEIGHT)
    assert img.mode == "RGBA"
    assert len(_to_premultiplied_bgra(img)) == BASE_WIDTH * BASE_HEIGHT * 4

    debrief_payload = {
        "capture": {"running": True},
        "state": {
            "in_auction": False,
            "screen_type": "debrief",
            "phase": "结算",
            "round_num": 5,
            "venue": "fuhao",
            "debrief": {
                "outcome": "won",
                "winner_name": "东东",
                "box_value": 4_826_000,
                "winner_cost": 5_218_000,
                "winner_profit": -392_000,
                "quality_counts": {"1": 12, "2": 14, "3": 10, "4": 1, "5": 2},
                "quality_counts_confidence": "low",
                "is_complete": True,
            },
        },
        "advice": {
            "venue": {"name": "富豪场"},
            "phase_banner": "富豪场｜最终拍卖｜结算",
            "alerts": [],
        },
        "meta": {"venue": "fuhao", "venues": []},
    }
    img_hi = render_hud_image(
        debrief_payload, scale=1.5, capture_excluded=False, click_through=False
    )
    assert img_hi.size == (int(round(BASE_WIDTH * 1.5)), int(round(BASE_HEIGHT * 1.5)))
    # Top edge pixel should carry red capture-visible border when capture_excluded=False.
    r, g, b, a = img_hi.getpixel((img_hi.width // 2, 0))
    assert r > 200 and g < 100 and a > 200


def test_build_action_without_capture_payload_keeps_advice():
    st = {"in_auction": True}
    advice = {
        "final_bid": {
            "action": "raise",
            "target_bid": 1_000_000,
            "instruction": "加价",
        }
    }
    tone, tag, text, _ = _build_action(st, advice)
    assert tone == "good"
    assert tag != "未捕获"
    assert "加价" in text


def test_build_action_surfaces_ppg_shadow_tag():
    st = {"in_auction": True}
    advice = {
        "final_bid": {
            "action": "raise",
            "target_bid": 1_100_000,
            "remaining_bids": 4,
            "max_bids": 5,
            "instruction": "加价至 1,100,000",
            "ppg_shadow": {
                "action": "abandon",
                "increment": 0,
                "guard_triggered": False,
                "s2_warning": "overestimate",
            },
        }
    }
    tone, _tag, _text, tail = _build_action(st, advice)
    assert tone == "good"
    assert "PPG弃(高估)" in tail

    advice["final_bid"]["ppg_shadow"] = {
        "action": "abandon",
        "increment": 0,
        "guard_triggered": True,
        "s2_warning": "",
    }
    _tone, _tag, _text, tail_guard = _build_action(st, advice)
    assert "PPG护栏弃" in tail_guard
