"""Compare predictors on four pre-settlement frames from the local recordings."""

import argparse
from pathlib import Path
from statistics import mean, median

import cv2

from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.models import AggregateClues, MatchState
from zzz_auction.predictor import AuctionPredictor
from zzz_auction.vision import BoardVisionParser


# Board timestamps in seconds. Table clues were transcribed at 72, 134.4
# and 290 seconds in recordings 1, 3 and 4. Recording 2 uses the board only.
# The last table is later than its board frame, both before settlement.
CASES = [
    ("21.16.59.28", 122, 2277000, 4466050, {
        "by_quality": {5: {"total_cells": 4}},
        "by_category": {2: {"avg_value": 40360, "avg_value_tolerance": 10}, 3: {"count": 7, "total_cells": 11},
                        5: {"count": 6, "total_cells": 23}},
    }),
    ("21.25.14.29", 260, 3231250, 4378100, {}),
    ("21.43.35.30", 247, 1483350, 3944350, {
        "by_category": {1: {"count": 5, "total_cells": 10}, 3: {"count": 12, "total_cells": 27},
                        5: {"count": 4}, 6: {"count": 6, "total_cells": 20}},
    }),
    ("21.51.27.31", 280, 3465900, 5397150, {
        "by_quality": {4: {"avg_value": 325830, "avg_value_tolerance": 10, "total_cells": 16}},
        "by_category": {1: {"count": 7, "total_cells": 9}, 3: {"count": 6, "total_cells": 19},
                        4: {"count": 3, "total_value": 364550, "avg_value": 121520, "total_cells": 4,
                            "avg_value_tolerance": 10, "total_value_tolerance": 10},
                        5: {"count": 1, "total_value": 980000, "avg_value": 980000, "total_cells": 4,
                            "avg_value_tolerance": 1000, "total_value_tolerance": 1000}},
    }),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, default=Path("temp-files"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    args = parser.parse_args()
    vision = BoardVisionParser()
    catalog = CollectibleCatalog(venue="fuhao")
    errors = []
    widths = []
    hits = 0
    for suffix, timestamp, ref_min, actual, rows in CASES:
        video = next(args.videos.rglob(f"*{suffix}.mp4"))
        cap = cv2.VideoCapture(str(video))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError(f"Cannot read {video} at {timestamp}s")
        state = MatchState(board_items=vision.parse_board(frame),
                           clues=AggregateClues(ref_min=ref_min, **rows))
        results = [AuctionPredictor(catalog, seed).predict(state, 1500) for seed in args.seeds]
        p50 = median(r.median_total for r in results)
        low = median(r.p10 for r in results)
        high = median(r.p90 for r in results)
        errors.append(abs(p50 - actual))
        widths.append(high - low)
        hits += low <= actual <= high
        print(suffix, "items", len(state.board_items), "actual", actual, "P50", int(p50),
              "abs_error", int(errors[-1]), "P10/P90",
              int(low), int(high), flush=True)
    print("MAE", mean(errors), "interval coverage", f"{hits}/{len(CASES)}", "mean width", mean(widths))


if __name__ == "__main__":
    main()
