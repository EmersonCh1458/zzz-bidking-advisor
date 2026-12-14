"""Tests for v6 JevStatePacket, spatial/posterior feature encoder, inference routing, and sim_selfplay."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.sim_selfplay import DEFAULT_CATALOG_PATH, DEFAULT_CONFIG_PATH, Catalog, SimEngineV2
from zzz_auction.advisor import _system1_context
from zzz_auction.jev_features import encode_snapshot, encode_snapshot_v6
from zzz_auction.jev_inference import JevInferenceEngine
from zzz_auction.models import (
    BoardItem,
    MatchEvent,
    MatchState,
    PlayerSlot,
    PredictionResult,
)


def _sample_state() -> MatchState:
    return MatchState(
        in_auction=True,
        round_num=2,
        phase="线索购买",
        venue="fuhao",
        players=[
            PlayerSlot(seat=1, name="1P", character_slug="wanzhou", is_self=True),
            PlayerSlot(seat=2, name="2P", character_slug="miyabi"),
            PlayerSlot(seat=3, name="3P", character_slug="nangongyu"),
            PlayerSlot(seat=4, name="4P", character_slug="yeshunguang"),
        ],
        board_items=[
            BoardItem(r0=0, c0=0, r1=0, c1=0, has_outline=False),
            BoardItem(r0=1, c0=1, r1=2, c1=2, has_outline=True, quality=None),
            BoardItem(r0=4, c0=4, r1=5, c1=5, has_outline=True, quality=4),
            BoardItem(r0=7, c0=8, r1=7, c1=9, has_outline=True, quality=5, is_full_info=True),
        ],
        events=[
            MatchEvent(seq=1, round_num=2, phase="线索购买", seat=4, event_type="snipe_rush"),
        ],
    )


def test_v6_packet_and_encoder_parity() -> None:
    state = _sample_state()
    pred = PredictionResult(
        expected_total=5_000_000,
        median_total=4_900_000,
        p10=3_800_000,
        p25=4_300_000,
        p75=5_600_000,
        p90=6_200_000,
        known_expected=1_200_000,
        known_min=1_000_000,
        known_max=1_500_000,
        unknown_expected=3_800_000,
        estimated_total_cells=104.0,
        revealed_cells=11,
        unknown_cells=93.0,
        recommended_bid_safe=4_000_000,
        recommended_bid_fair=4_800_000,
        simulations=200,
        effective_sample_size=180.0,
    )
    packet, _, _ = _system1_context(state, pred)
    assert len(packet.board_grid) == 10
    assert all(len(row) == 12 for row in packet.board_grid)
    assert packet.board_grid[0][0] == 1  # dashed
    assert packet.board_grid[1][1] == 2  # solid unknown
    assert packet.board_grid[4][4] == 6  # S quality (2 + 4)
    assert packet.board_grid[7][8] == 12  # full info Z (7 + 5)
    assert set(packet.opponent_posteriors.keys()) == {2, 3, 4}
    assert packet.s2_quantiles["expected"] == 5_000_000.0

    # v3 compatibility preserved
    s_v3, q_v3 = encode_snapshot(packet)
    assert s_v3.shape == (1, 1, 64)
    assert q_v3.shape == (1, 3, 16)
    assert np.all(s_v3[0, 0, 54:64] == 0.0)

    # v6 multi-modal encoding
    enc = encode_snapshot_v6(packet)
    assert enc["state_vec"].shape == (1, 1, 96)
    assert enc["query_vecs"].shape == (1, 3, 16)
    assert enc["board_grid"].shape == (1, 1, 10, 12)
    assert enc["flat_vec"].shape == (1, 144)
    assert float(np.sum(enc["state_vec"][0, 0, 64:76])) > 0.0
    assert float(np.sum(enc["state_vec"][0, 0, 76:84])) > 0.0
    assert float(np.sum(enc["state_vec"][0, 0, 84:96])) > 0.0


def test_jev_inference_signature_routing() -> None:
    engine = JevInferenceEngine()
    assert engine.available
    assert engine.protocol == "v6_dual"
    pred = engine.infer(_sample_state().to_jev_packet())
    assert pred is not None
    assert pred.latency_ms < 30.0
    assert len(pred.card_positive_prob) == 3
    assert abs(sum(pred.score_probs) - 1.0) < 1e-4

    # Ambiguity gate: coin-flip tie is ambiguous, clear pass dominance is not
    clear_raw = [
        np.array([[[0.501, 0.1], [0.113, 0.1], [0.021, 0.1]]], dtype=np.float32),
        np.array([[3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([[3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    ]
    tie_raw = [
        np.array([[[0.505, 0.1], [0.495, 0.1], [0.485, 0.1]]], dtype=np.float32),
        clear_raw[1],
        clear_raw[2],
    ]
    clear_pred = engine._parse_outputs(clear_raw, {}, 0.1)
    tie_pred = engine._parse_outputs(tie_raw, {}, 0.1)
    assert not clear_pred.is_ambiguous
    assert tie_pred.is_ambiguous

    # Synthetic v6_lgbm session routing check
    fake_lgbm = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="float_input", shape=[None, 144])]
    )
    proto, names = JevInferenceEngine._detect_signature(fake_lgbm)
    assert proto == "v6_lgbm"
    assert names == ("float_input",)

    # Synthetic v6_dual session routing check
    fake_dual = SimpleNamespace(
        get_inputs=lambda: [
            SimpleNamespace(name="state_vec", shape=[1, 1, 96]),
            SimpleNamespace(name="query_vecs", shape=[1, 3, 16]),
            SimpleNamespace(name="board_grid", shape=[1, 1, 10, 12]),
        ]
    )
    proto2, names2 = JevInferenceEngine._detect_signature(fake_dual)
    assert proto2 == "v6_dual"
    assert "board_grid" in names2


def test_sim_engine_v6_snapshot_and_crn_outcomes() -> None:
    import json

    sim_cfg = json.loads(Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8"))
    catalog = Catalog(Path(DEFAULT_CATALOG_PATH))
    engine = SimEngineV2(catalog, sim_cfg)
    snap = engine.reset(venue="fuhao", seed=123, ood_mode=False)

    assert len(snap["board_grid"]) == 10
    assert all(len(r) == 12 for r in snap["board_grid"])
    assert set(snap["opponent_posteriors"].keys()) == {2, 3, 4}
    for post in snap["opponent_posteriors"].values():
        assert abs(sum(post.values()) - 1.0) < 1e-3
    assert "p90" in snap["s2_quantiles"]

    enc = encode_snapshot_v6(snap)
    assert np.all(np.isfinite(enc["flat_vec"]))

    # Advance to R2 buy phase to verify snipe counterfactual outcome fields
    engine.rt.round_num = 2
    engine.rt.phase = "线索购买"
    cf = engine.eval_per_card_counterfactual(rollouts=2)
    assert "card_mean_net" in cf
    assert "card_win_probs" in cf
    assert "pass_dividend_prob" in cf
    assert "snipe_ev_delta" in cf
    assert "snipe_pos_prob" in cf

    # Final phase must produce distinct query vectors for pass / +step1 / +step2
    engine.rt.phase = "最终拍卖"
    engine.rt.offers = []
    engine.rt.final_top = 2_000_000
    snap_fin = engine.snapshot()
    enc_fin = encode_snapshot_v6(snap_fin)
    q_fin = enc_fin["query_vecs"][0]
    assert not np.allclose(q_fin[0], q_fin[1])
    assert not np.allclose(q_fin[1], q_fin[2])


def test_advisor_and_hud_surface_s1_signals() -> None:
    from unittest.mock import patch

    from zzz_auction.advisor import advise_clue_auction, advise_final_bid
    from zzz_auction.hud_renderer import _build_action
    from zzz_auction.models import ClueOffer, FinalBidState

    state = _sample_state()
    state.round_num = 5
    state.phase = "最终拍卖"
    state.clues.ref_min = 4_000_000
    state.clues.ref_max = 6_000_000
    state.final_bid_state = FinalBidState(my_bid=None, remaining_bids=5, is_leading=False)
    pred = PredictionResult(
        expected_total=5_000_000,
        median_total=5_000_000,
        p10=4_000_000,
        p25=4_500_000,
        p75=5_500_000,
        p90=6_000_000,
        known_expected=1_200_000,
        known_min=1_000_000,
        known_max=1_500_000,
        unknown_expected=3_800_000,
        estimated_total_cells=104.0,
        revealed_cells=11,
        unknown_cells=93.0,
        recommended_bid_safe=4_000_000,
        recommended_bid_fair=4_800_000,
        simulations=200,
        effective_sample_size=180.0,
    )

    s1_pass_warn = SimpleNamespace(
        confidence=0.95,
        card_positive_prob=(0.62, 0.25, 0.10),
        card_opponent_snipe_prob=(0.65, 0.20, 0.15),
        card_expected_positive_net=(0.0, 0.0, 0.0),
        is_ambiguous=False,
        score_expected=5_000_000.0,
        to_dict=lambda: {"confidence": 0.95},
    )
    with patch("zzz_auction.jev_inference.predict_snapshot", return_value=s1_pass_warn):
        adv_raise = advise_final_bid(state, pred)
        assert adv_raise["action"] == "raise"
        assert adv_raise["system1_signal"] is not None
        assert adv_raise["system1_signal"]["warning"] is True
        assert "[S1博弈预警]" in adv_raise["reason"]

        tone, _, _, tail = _build_action({"in_auction": True, "phase": "最终拍卖"}, {"final_bid": adv_raise})
        assert tone == "warn"
        assert "S1预警" in tail

        # Confirmation when S2 holds/abandons and S1 agrees on pass
        state.final_bid_state = FinalBidState(my_bid=1_000_000, remaining_bids=5, is_leading=True)
        adv_hold = advise_final_bid(state, pred)
        assert adv_hold["action"] == "hold"
        assert adv_hold["system1_signal"]["warning"] is False
        assert "[S1博弈确认]" in adv_hold["reason"]

        # Clue auction snipe warning
        state.round_num = 2
        state.phase = "线索拍卖"
        offer = ClueOffer(
            card_index=1,
            offer_type="auction",
            quality=5,
            price=6000,
            current_bid=6000,
            reveal_count=2,
            target_scope="highest_quality",
            reveal_dims=["quality", "outline"],
        )
        state.round_offers = [offer]
        adv_auc = advise_clue_auction(state, pred, offer=offer)
        assert adv_auc["system1_snipe_prob"] == 0.65
        assert "[S1截胡预警]" in adv_auc["reason"]


def test_topology_vectorized_exact_parity() -> None:
    from collections import deque

    from zzz_auction.jev_features import extract_board_topology_features

    def _ref_topo(g: np.ndarray) -> np.ndarray:
        feats = np.zeros(12, dtype=np.float32)
        unrev = g == 0
        feats[0] = float(np.sum(~unrev)) / 120.0
        feats[1] = float(np.sum(unrev)) / 120.0
        feats[2] = float(np.sum(g == 1)) / 120.0
        feats[3] = float(np.sum(g == 2)) / 120.0
        feats[4] = float(np.sum((g == 6) | (g == 7) | (g == 11) | (g == 12))) / 120.0
        feats[5] = float(np.sum(g >= 8)) / 120.0
        u = unrev.astype(np.int32)
        for idx, k in ((6, 2), (7, 3), (8, 4)):
            wins = sum(
                1
                for r in range(10 - k + 1)
                for c in range(12 - k + 1)
                if int(np.sum(u[r : r + k, c : c + k])) == k * k
            )
            feats[idx] = float(wins) / ((10 - k + 1) * (12 - k + 1))
        vis = np.zeros((10, 12), dtype=bool)
        max_cc = 0
        for r in range(10):
            for c in range(12):
                if not unrev[r, c] or vis[r, c]:
                    continue
                dq = deque([(r, c)])
                vis[r, c] = True
                cnt = 0
                while dq:
                    cr, cc = dq.popleft()
                    cnt += 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < 10 and 0 <= nc < 12 and unrev[nr, nc] and not vis[nr, nc]:
                            vis[nr, nc] = True
                            dq.append((nr, nc))
                max_cc = max(max_cc, cnt)
        feats[9] = float(max_cc) / 120.0
        cm = np.zeros((10, 12), dtype=bool)
        cm[2:8, 2:10] = True
        feats[10] = float(np.sum((~unrev) & cm)) / 48.0
        feats[11] = float(np.sum((~unrev) & (~cm))) / 72.0
        return feats

    rng = np.random.default_rng(7)
    for _ in range(20):
        grid = rng.integers(0, 13, size=(10, 12), dtype=np.int32)
        assert np.allclose(extract_board_topology_features(grid), _ref_topo(grid), atol=1e-6)


def test_tracker_skips_parse_board_when_board_roi_unchanged() -> None:
    from unittest.mock import MagicMock

    from zzz_auction.vision import MatchStateTracker

    parser = MagicMock()
    parser._f720.side_effect = lambda f: f
    tracker = MatchStateTracker(parser)
    tracker._frame_changed = MagicMock(return_value=True)
    parser.detect_screen_and_header.return_value = ("board", 2, "线索购买", 1_000_000, 2_000_000)
    parser.is_board_complete.return_value = True
    parser.parse_countdown.return_value = 10.0
    parser.parse_final_bid_state.return_value = None
    parser.parse_sunk_cost.return_value = 0
    parser.parse_board.return_value = [BoardItem(r0=0, c0=0, r1=1, c1=1, has_outline=True, quality=4)]

    f1 = np.zeros((720, 1280, 3), dtype=np.uint8)
    f2 = f1.copy()
    f2[120:400, 820:1150] = 220  # right-side panel changed, board ROI unchanged

    tracker.update(f1)
    assert parser.parse_board.call_count == 1
    tracker.update(f2)
    assert parser.parse_board.call_count == 1

    f3 = f2.copy()
    f3[200:300, 250:350] = 180  # inside board ROI changed
    tracker.update(f3)
    assert parser.parse_board.call_count == 2
