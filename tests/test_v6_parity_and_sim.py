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
