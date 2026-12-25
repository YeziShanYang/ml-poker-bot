# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# cython: language_level=3str
"""Big Bad Bots bot: rule-set driven gear-up, matrix-game fight.

Gear-up (``b3.gearup``): a log-factor build rating scores bodies and parts, the
auction bids to maximise expected surplus against a model of the opponent's
bids, and the fitting is searched exhaustively.

Fight (``b3.fight``): punishes stuck opponents, best-responds to a posterior
over a hidden wind-up, and plays neutral ticks as a zero-sum matrix game solved
by regret matching+, shifted toward a best response to the opponent's habits.

Logging. The full rule set reaches a bot only in ``match_start``, so the bot
prints it once (``B3CFG``), and prints what it measured at the end
(``B3END``): startup lengths, damage per listed point, the opponent's habits
and the round scores. Both lines go to the per-match log on the platform.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import zlib

from chipzen import Action, BigBadBotsBot
from chipzen.bigbadbots import AuctionState, BodyShopState, FightState, FittingState
from chipzen.client import run_bot

from b3v2 import gearup
from b3v2.fight import FightBrain
from b3v2.tables import ATTRIBUTES, Tables

BOT_VERSION = "b3-v2"


class B3Bot(BigBadBotsBot):
    def __init__(self) -> None:
        super().__init__()
        self.tables = Tables(None)
        self.brain = FightBrain(self.tables)
        self.bids = gearup.BidModel()
        self.window_ms = 250
        self.match_id = ""
        self.logged_end = False

    # ------------------------------------------------------------------
    def on_match_start(self, match_info: dict) -> None:
        super().on_match_start(match_info)
        config = match_info.get("game_config") or {}
        clock = config.get("response_clock") or {}
        self.window_ms = int(clock.get("deadline_ms", 250))
        self.match_id = str(match_info.get("match_id", ""))
        self.tables = Tables(config.get("rule_set") or {})
        seed = zlib.crc32(self.match_id.encode("utf-8"))
        self.brain = FightBrain(self.tables, seed=seed, deadline_ms=self.window_ms)
        self.bids = gearup.BidModel()
        self.logged_end = False
        try:
            print("B3CFG " + json.dumps({"version": BOT_VERSION, "game_config": config}, separators=(",", ":")))
        except (TypeError, ValueError):
            pass

    def on_reconnected(self, message: dict) -> None:
        super().on_reconnected(message)
        if "game_config" in message:
            self.tables = Tables((message.get("game_config") or {}).get("rule_set") or {})
            self.brain.t = self.tables

    def on_match_end(self, results: dict) -> None:
        if self.logged_end:
            return
        self.logged_end = True
        try:
            summary = {"version": BOT_VERSION, "fight": self.brain.track.summary(), "cases": self.brain.stats, "late": self.brain.stats_late}
            print("B3END " + json.dumps(summary, separators=(",", ":")))
        except (TypeError, ValueError):
            pass

    # ------------------------------------------------------------------
    # Gear-up
    def choose_body(self, state: BodyShopState) -> Action:
        lots = state.lots_total or self.tables.raw.get("gearup", {}).get("auction_lots", 6)
        self._offer = {b.id: b for b in state.offer}
        return Action.choose_body(gearup.choose_body(state.offer, state.me.credits, int(lots), self.tables))

    def _stats_and_slots(self, body_id):
        """A body's base stats and slots: the rule set's body table, or my own
        offer from the body shop when the table is missing."""
        stats = self.tables.body_stats(body_id)
        slots = self.tables.body_slots(body_id)
        offered = getattr(self, "_offer", {}).get(body_id or "")
        if stats is None and offered is not None:
            stats = {k: float(v) for k, v in offered.stats.items()}
        if not slots and offered is not None:
            slots = list(offered.slots)
        return stats, slots

    def _parts(self, ids, known=None) -> list[dict]:
        parts = []
        for pid in ids:
            part = (known or {}).get(pid) or self.tables.part(pid)
            if part is not None:
                parts.append(part)
        return parts

    def bid(self, state: AuctionState) -> Action:
        me, opp = state.me, state.opp
        credits = int(me.credits)
        if credits <= 0:
            return Action.bid(0)
        lot = {"id": state.lot.id, "slot": state.lot.slot, "bonus": dict(state.lot.bonus), "effects": dict(state.lot.effects)}
        self._remember_lot(lot)
        lots_left = max(1, state.lots_total - state.lot_index)
        self._learn_bids(state)
        cap = self.tables.attr_range
        my_stats, my_slots = self._stats_and_slots(me.body)
        if not my_slots:
            my_slots = [lot["slot"]] if my_stats is None else my_slots
        known = getattr(self, "_seen_lots", {})
        my_owned = self._parts(me.owned, known)
        opp_stats, opp_slots = self._stats_and_slots(opp.body)
        opp_owned = self._parts(opp.owned, known)
        unseen = self._unseen_parts(state)
        if my_stats is not None and my_slots and unseen:
            amount = gearup.plan_bid(
                lot, credits, int(opp.credits), lots_left, unseen,
                my_stats, my_slots, my_owned, opp_stats, opp_slots, opp_owned, self.bids, cap,
            )
            return Action.bid(int(max(0, min(credits, amount))))
        # Without a parts table or my body's stats: price credits by a rough
        # count of the parts still to come.
        my_gain = gearup.build_gain(my_stats, my_slots, my_owned, lot, cap)
        opp_gain = gearup.build_gain(opp_stats, opp_slots, opp_owned, lot, cap) if opp_slots else 0.0
        value = my_gain + gearup.DENIAL_WEIGHT * opp_gain
        if value <= 0:
            return Action.bid(0)
        cap_bid = min(credits, int(opp.credits) + 1)
        if lots_left <= 1:
            return Action.bid(cap_bid)
        # Shadow price of a credit: what the remaining credits could buy in the
        # lots after this one.
        free_slots = max(0, len(my_slots) - len(me.owned))
        share = gearup.slot_type_share(self.tables, my_slots)
        future_parts = min(free_slots, (lots_left - 1) * share * 0.6)
        future_value = future_parts * gearup.typical_part_rating(self.tables, my_slots)
        if future_value <= 1e-6:
            return Action.bid(cap_bid)
        price = future_value / credits
        reservation = value / price
        fair_share_opp = max(0.0, opp.credits / lots_left)
        amount = gearup.choose_bid(reservation, credits, int(opp.credits), fair_share_opp, opp_gain > 0, self.bids)
        return Action.bid(int(max(0, min(cap_bid, amount))))

    def _unseen_parts(self, state: AuctionState) -> list[dict]:
        """Parts of the table not yet shown: the lots still to come are drawn
        from these."""
        shown = {h.part for h in state.history} | {state.lot.id}
        out = []
        for pid in self.tables.parts:
            if pid in shown:
                continue
            part = self.tables.part(pid)
            if part is not None:
                out.append(dict(part, id=pid))
        return out

    def _remember_lot(self, lot: dict) -> None:
        if not hasattr(self, "_seen_lots"):
            self._seen_lots = {}
        self._seen_lots[lot["id"]] = lot

    def _learn_bids(self, state: AuctionState) -> None:
        """Re-read the opponent's bids from ``history`` (it is the whole record)."""
        self.bids = gearup.BidModel()
        opp_credits = int(state.opp.credits) + sum(h.opp_bid for h in state.history if h.winner == "opp")
        known = getattr(self, "_seen_lots", {})
        opp_stats, opp_slots = self._stats_and_slots(state.opp.body)
        owned: list[dict] = []
        cap = self.tables.attr_range
        for i, h in enumerate(state.history):
            lots_left = max(1, state.lots_total - i)
            fair = opp_credits / lots_left if opp_credits > 0 else 0.0
            part = known.get(h.part) or self.tables.part(h.part)
            # Useful: it would have improved the opponent's build at the time
            # (the same test the bid uses), not just matched a slot type.
            if part is None or not opp_slots:
                useful = True
            elif opp_stats is None:
                useful = part["slot"] in opp_slots
            else:
                useful = gearup.build_gain(opp_stats, opp_slots, owned, part, cap) > 0
            if fair > 0:
                self.bids.observe(h.opp_bid / fair, useful)
            if h.winner == "opp":
                opp_credits -= h.opp_bid
                if part is not None:
                    owned.append(part)

    def fit(self, state: FittingState) -> Action:
        owned = [{"id": p.id, "slot": p.slot, "bonus": dict(p.bonus), "effects": dict(p.effects)} for p in state.owned]
        stats, _ = self._stats_and_slots(state.me.body)
        if stats is None:
            stats = {k: 50.0 for k in ATTRIBUTES}
        fitting, _ = gearup.best_fitting(stats, list(state.slots), owned, self.tables.attr_range)
        self.brain.my_effects = _effects(fitting.values())
        self.brain.opp_effects = self._opp_effects(state)
        self.brain.opp_gear = self._opp_gear(state)
        return Action.fit({index: part["id"] for index, part in fitting.items()})

    def _opp_gear(self, state: FittingState):
        """(base stats, slots, parts won) of the opponent, or None."""
        stats, slots = self._stats_and_slots(state.opp.body)
        if stats is None or not slots:
            return None
        known = getattr(self, "_seen_lots", {})
        won = [known.get(h.part) or self.tables.part(h.part) for h in state.history if h.winner == "opp"]
        return stats, list(slots), [p for p in won if p is not None]

    def _opp_effects(self, state: FittingState) -> dict[str, float]:
        """The opponent's part effects, assuming it fits every effect part it
        won that its body has a slot for (its fitting is hidden). The fight
        replaces this with the fitting its shown attributes reproduce."""
        _, slots = self._stats_and_slots(state.opp.body)
        known = getattr(self, "_seen_lots", {})
        won = [known.get(h.part) or self.tables.part(h.part) for h in state.history if h.winner == "opp"]
        return _effects(p for p in won if p is not None and (not slots or p["slot"] in slots))

    # ------------------------------------------------------------------
    # Fight
    def act(self, state: FightState) -> Action:
        return Action.act(self.brain.decide(state))


def _effects(parts) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in parts:
        for key, amount in (part.get("effects") or {}).items():
            out[key] = out.get(key, 0.0) + float(amount)
    return out


def main() -> None:
    url = os.environ.get("CHIPZEN_WS_URL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not url:
        print("error: CHIPZEN_WS_URL not set and no URL passed on the command line", file=sys.stderr)
        sys.exit(1)
    asyncio.run(
        run_bot(
            url,
            B3Bot(),
            token=os.environ.get("CHIPZEN_TOKEN"),
            ticket=os.environ.get("CHIPZEN_TICKET"),
        )
    )


if __name__ == "__main__":
    main()
