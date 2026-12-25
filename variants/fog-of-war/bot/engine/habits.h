// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Opening habits: how often recorded ladder bots chose each move with their own pieces arranged
// in a given way. A bot cannot see the opponent, so its own arrangement says most about its next
// developing move, and most ladder bots build the same set-ups game after game.
#pragma once
#include <unordered_map>
#include <vector>

#include "board.h"

namespace fog {

struct Habit { u64 key; uint8_t from, to; uint16_t n; };  // one row of habits_table.h

class Habits {
public:
    static const int PLIES = 24, FEWEST_PIECES = 13;
    Habits() {}
    Habits(const Habit* rows, size_t n) { for (size_t i = 0; i < n; i++) add(rows[i].key, rows[i].from, rows[i].to, rows[i].n); }

    static u64 key(const Pos& p) {
        u64 h = p.side ? T.zob_side : 0;
        for (u64 b = p.color[p.side]; b;) { int s = pop(b); h ^= T.zob[p.side][p.sq[s]][s]; }
        return h;
    }
    void add(u64 k, int from, int to, int n) {
        for (Habit& r : rows_[k]) if (r.from == from && r.to == to) { r.n = uint16_t(r.n + n); return; }
        rows_[k].push_back({k, uint8_t(from), uint8_t(to), uint16_t(n)});
    }
    // Counts a whole game, or takes it out again with n = -1.
    void learn(Pos p, const std::vector<Move>& game, int n = 1) {
        for (size_t i = 0; i < game.size() && i < size_t(PLIES); i++) {
            if (p.captured(game[i]) == NONE) add(key(p), game[i].from, game[i].to, n);
            p.make(game[i]);
        }
    }
    // Mixes the counts into the model's probabilities, which are worth `trust` recorded games.
    void mix(const Pos& p, const MoveList& l, float trust, float* w) const {
        if (rows_.empty() || trust <= 0 || count(p.color[p.side]) < FEWEST_PIECES) return;
        auto it = rows_.find(key(p));
        if (it == rows_.end()) return;
        float n = 0, c[256] = {};
        for (const Habit& r : it->second)
            for (int i = 0; i < l.n; i++) if (l.m[i].from == r.from && l.m[i].to == r.to) { c[i] = r.n; n += r.n; break; }
        if (n > 0) for (int i = 0; i < l.n; i++) w[i] = (c[i] + trust * w[i]) / (n + trust);
    }
    const std::unordered_map<u64, std::vector<Habit>>& rows() const { return rows_; }

private:
    std::unordered_map<u64, std::vector<Habit>> rows_;
};

inline const Habits& recorded_habits();  // habits_table.h

}  // namespace fog
