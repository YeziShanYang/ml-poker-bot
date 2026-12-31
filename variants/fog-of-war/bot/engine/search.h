// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Alpha-beta on one full position. Taking the king wins; there is no check or mate.
// Scores are thousandths of a unit of log-odds, from the side to move.
#pragma once
#include <chrono>
#include <vector>

#include "model.h"

namespace fog {

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

const int WIN = 20000, INF = 30000;

class Search {
public:
    double deadline = 1e18;
    bool stopped = false;
    long nodes = 0;
    int plies_left = 300;  // to the move limit, from the root
    int draw[2] = {0, 0};  // what a draw is worth to White and to Black

    explicit Search(const Weights& w = FITTED) : evaluate_(w), table_(1 << 17) {}
    void new_turn() { stopped = false; nodes = 0; memset(history_, 0, sizeof history_); }

    int alpha_beta(const Pos& p, int depth, int alpha, int beta, int ply) {
        if (stopped || ((++nodes & 511) == 0 && now_ms() > deadline)) { stopped = true; return 0; }
        if (p.can_take_king(p.side)) return WIN - ply;
        if (p.half >= 100 || ply >= plies_left) return draw[p.side];
        bool checked = p.can_take_king(p.side ^ 1);
        if (checked && ply < 10) depth++;
        if (depth <= 0) return quiet(p, alpha, beta, ply);
        u64 h = p.hash();
        Entry& e = table_[h & (table_.size() - 1)];
        Move first;
        if (e.key == h) {
            first = e.move;
            if (e.depth >= depth && ((e.bound == EXACT) || (e.bound == LOWER && e.score >= beta) || (e.bound == UPPER && e.score <= alpha)))
                return e.score;
        }
        MoveList l;
        p.generate(l);
        if (!l.n) return draw[p.side];
        int order[256];
        for (int i = 0; i < l.n; i++) {
            Move m = l.m[i];
            int v = p.captured(m);
            order[i] = m == first ? 1 << 30 : v != NONE ? (1 << 24) + VALUE[v] * 16 - VALUE[p.sq[m.from]] : m.promo == QUEEN ? 1 << 23 : history_[p.side][m.from][m.to];
        }
        int best = -INF, a = alpha;
        Move top;
        for (int i = 0; i < l.n; i++) {
            int j = i;
            for (int k = i + 1; k < l.n; k++) if (order[k] > order[j]) j = k;
            std::swap(order[i], order[j]);
            std::swap(l.m[i], l.m[j]);
            Pos q = p;
            q.make(l.m[i]);
            int s;
            if (i == 0) s = -alpha_beta(q, depth - 1, -beta, -a, ply + 1);
            else {
                int cut = depth >= 3 && i >= 4 && order[i] < (1 << 23) && !checked ? 1 : 0;
                s = -alpha_beta(q, depth - 1 - cut, -a - 1, -a, ply + 1);
                if (s > a && (cut || s < beta)) s = -alpha_beta(q, depth - 1, -beta, -a, ply + 1);
            }
            if (stopped) return 0;
            if (s > best) { best = s; top = l.m[i]; }
            a = std::max(a, s);
            if (a >= beta) {
                if (order[i] < (1 << 23)) {
                    int& x = history_[p.side][top.from][top.to];
                    x = std::min(x + depth * depth, 1 << 22);
                }
                break;
            }
        }
        e = {h, int16_t(best), int8_t(depth), uint8_t(best >= beta ? LOWER : best > alpha ? EXACT : UPPER), top};
        return best;
    }

private:
    enum { EXACT, LOWER, UPPER };
    Evaluator evaluate_;
    struct Entry { u64 key = 0; int16_t score = 0; int8_t depth = -1; uint8_t bound = 0; Move move; };
    std::vector<Entry> table_;
    int history_[2][64][64] = {};

    int quiet(const Pos& p, int alpha, int beta, int ply) {
        nodes++;
        if (p.can_take_king(p.side)) return WIN - ply;
        double v = evaluate_(p) * (p.side ? -1000 : 1000);
        int left = std::min(100 - int(p.half), plies_left - ply);  // a draw nears: the lead is worth less
        if (left < 50) v = draw[p.side] + (v - draw[p.side]) * std::max(left, 0) / 50.0;
        int best = int(std::min(std::max(v, -15000.0), 15000.0));
        if (best >= beta || ply > 24) return best;
        alpha = std::max(alpha, best);
        MoveList l;
        p.generate(l, true);
        int order[256], stand = best;
        for (int i = 0; i < l.n; i++) order[i] = VALUE[p.captured(l.m[i]) % NONE] * 16 - VALUE[p.sq[l.m[i].from]] + (l.m[i].promo == QUEEN ? 9000 : 0);
        for (int i = 0; i < l.n; i++) {
            int j = i;
            for (int k = i + 1; k < l.n; k++) if (order[k] > order[j]) j = k;
            std::swap(order[i], order[j]);
            std::swap(l.m[i], l.m[j]);
            Move m = l.m[i];
            int c = p.captured(m);
            if (m.promo != NONE && m.promo != QUEEN) continue;
            if (m.promo == NONE && c != NONE && stand + VALUE[c] * 5 + 900 < alpha) continue;  // cannot reach alpha
            Pos q = p;
            q.make(m);
            // A defended piece worth less than the taker loses material.
            if (c != NONE && VALUE[c] + 50 < VALUE[p.sq[m.from]] && p.sq[m.from] != KING && q.attacked(q.side, m.to)) continue;
            int s = -quiet(q, -beta, -alpha, ply + 1);
            if (s > best) best = s;
            alpha = std::max(alpha, s);
            if (alpha >= beta) break;
        }
        return best;
    }
};

}  // namespace fog
