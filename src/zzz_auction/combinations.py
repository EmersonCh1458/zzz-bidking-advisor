"""Clue-conditioned combinatorics for the blind-box posterior.

This is a clean-room implementation of the two primitives the predictor and the
regression suite depend on:

``SmallGroup``
    Enumerates the catalogue combinations that can satisfy a one- or two-item
    clue row (count + total cells + total/average value).  The result is indexed
    by the items already observed, so a partially revealed group can be
    completed with the matching partner item.

``FillPool``
    Samples item identities that consume a remaining cell budget, optionally
    honouring an exact item count.  Item probabilities are supplied by
    :class:`CollectibleCatalog` (tier prior x size/value decay).

Only public game evidence is used: a clue says how many items of a quality,
category or size exist and how many cells/丁尼 they are worth together.  The
modules below translate that into feasible combinations and conditional draws.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import accumulate, combinations_with_replacement
from random import Random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .catalog import CollectibleCatalog
from .models import Collectible, StatRow


class SmallGroup:
    """All catalogue completions of a one- or two-item clue row.

    ``support`` is the set of item ids that occur in at least one completion.
    ``completions`` maps an observation key to candidate continuations:

    * ``()``            -> ``[(combo_tuple, mass), ...]`` (no item observed yet)
    * ``(id_a, id_b)``  -> ``[((), 1.0), ...]`` (group already complete)
    * ``(id_a,)``       -> ``[((partner,), mass), ...]`` (one item observed)
    """

    def __init__(
        self,
        items: List[Collectible],
        row: StatRow,
        catalog: CollectibleCatalog,
    ) -> None:
        self.support: set[int] = set()
        self.completions: Dict[object, List[Tuple[Tuple[Collectible, ...], float]]] = (
            defaultdict(list)
        )
        count = int(row.count or 0)
        if count <= 0 or not items:
            return

        for combo in combinations_with_replacement(items, count):
            cells = sum(it.occupied_cells for it in combo)
            if row.total_cells is not None and cells != row.total_cells:
                continue
            total = sum(it.value for it in combo)
            if (
                row.total_value is not None
                and abs(total - row.total_value) > row.total_value_tolerance
            ):
                continue
            if (
                row.avg_value is not None
                and abs(total / count - row.avg_value) > row.avg_value_tolerance
            ):
                continue

            ids = tuple(sorted(it.item_id for it in combo))
            self.support.update(ids)
            mass = _composition_mass(combo, catalog)
            self.completions[()].append((combo, mass))
            # Observing every member closes the group.
            self.completions[ids].append(((), 1.0))
            if count == 2:
                left, right = combo
                self.completions[(left.item_id,)].append(
                    ((right,), catalog.item_weight(right))
                )
                if left.item_id != right.item_id:
                    self.completions[(right.item_id,)].append(
                        ((left,), catalog.item_weight(left))
                    )


def _composition_mass(
    combo: Sequence[Collectible], catalog: CollectibleCatalog
) -> float:
    """Order-independent probability mass of one completion."""
    if not combo:
        return 1.0
    mass = 1.0
    for item in combo:
        mass *= catalog.item_weight(item)
    if len(combo) == 2 and combo[0].item_id != combo[1].item_id:
        mass *= 2.0  # either draw order produces the same pair
    return mass


class FillPool:
    """Budget-aware sampler over a subset of the catalogue.

    ``draw(rng, cells, count)`` returns items whose total occupied cells equals
    ``cells`` and whose number equals ``count`` whenever that is feasible.  With
    ``count=None`` it greedily fills the cell budget with the largest shapes that
    still fit.  When conflicting clues make the exact budget unreachable it falls
    back to the closest feasible count/cells instead of returning nothing.
    """

    def __init__(
        self,
        items: List[Collectible],
        catalog: CollectibleCatalog,
        capacity: int,
    ) -> None:
        weights = [catalog.item_weight(it) for it in items]
        if items and not any(weights):
            weights = [1.0] * len(items)
        total_weight = sum(weights)

        self._by_size: Dict[int, Tuple[List[Collectible], List[float]]] = {}
        self._size_share: Dict[int, float] = {}
        for size in sorted({it.occupied_cells for it in items}):
            members = [
                (it, w)
                for it, w in zip(items, weights)
                if it.occupied_cells == size and w > 0
            ]
            if not members:
                continue
            self._by_size[size] = (
                [it for it, _ in members],
                list(accumulate(w for _, w in members)),
            )
            self._size_share[size] = self._by_size[size][1][-1] / total_weight

        self._capacity = capacity
        self._size_order = sorted(self._by_size)
        self._min_size = self._size_order[0] if self._size_order else 0
        self._max_size = self._size_order[-1] if self._size_order else 0

        # Lazily grown table: _ways[k][c] = P(k items occupy exactly c cells).
        seed = np.zeros(capacity + 1)
        seed[0] = 1.0
        self._ways: List[np.ndarray] = [seed]

        # Greedy path: for each cap, the eligible items and their CDF.
        self._capped: Dict[int, Tuple[List[Collectible], List[float]]] = {}
        for cap in range(1, self._max_size + 1):
            eligible = [
                (it, w)
                for it, w in zip(items, weights)
                if it.occupied_cells <= cap and w > 0
            ]
            if eligible:
                self._capped[cap] = (
                    [it for it, _ in eligible],
                    list(accumulate(w for _, w in eligible)),
                )

    # ------------------------------------------------------------------ public
    def draw(
        self,
        rng: Random,
        cells: int,
        count: Optional[int],
        exact_cells: bool = True,
    ) -> List[Collectible]:
        if not self._by_size or cells <= 0 or count == 0:
            return []
        if count is not None:
            return self._draw_counted(rng, cells, int(count), exact_cells)
        return self._draw_greedy(rng, cells)

    # ----------------------------------------------------------------- private
    def _grow(self, count: int) -> None:
        while len(self._ways) <= count:
            previous = self._ways[-1]
            layer = np.zeros_like(previous)
            for size, share in self._size_share.items():
                layer[size:] += share * previous[:-size]
            self._ways.append(layer)

    def _draw_counted(
        self, rng: Random, cells: int, count: int, exact_cells: bool
    ) -> List[Collectible]:
        count = min(count, cells // self._min_size)
        if count <= 0:
            return []
        self._grow(count)
        totals = self._ways[count][: cells + 1]

        if not exact_cells or totals[cells] == 0:
            while count > 0 and not totals.any():
                count -= 1
                totals = self._ways[count][: cells + 1]
            if count == 0:
                return []
            if exact_cells:
                cells = int(np.flatnonzero(totals)[-1])
            else:
                cells = rng.choices(range(len(totals)), weights=totals)[0]

        drawn: List[Collectible] = []
        for remaining in range(count - 1, -1, -1):
            options = [
                size
                for size in self._size_order
                if size <= cells and self._ways[remaining][cells - size]
            ]
            if not options:  # numerically impossible; stop instead of hanging
                break
            shares = [
                self._size_share[size] * self._ways[remaining][cells - size]
                for size in options
            ]
            size = rng.choices(options, weights=shares)[0]
            members, cumulative = self._by_size[size]
            drawn.append(rng.choices(members, cum_weights=cumulative)[0])
            cells -= size
        return drawn

    def _draw_greedy(self, rng: Random, cells: int) -> List[Collectible]:
        drawn: List[Collectible] = []
        while cells > 0:
            entry = self._capped.get(min(self._max_size, cells))
            if entry is None:
                break
            members, cumulative = entry
            item = rng.choices(members, cum_weights=cumulative)[0]
            drawn.append(item)
            cells -= item.occupied_cells
        return drawn
