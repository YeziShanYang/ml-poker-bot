// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Chooses a move: samples positions from the belief, searches every root move on each, and takes
// the best average chance of winning, with the risk to the king counted over the whole belief.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "belief.h"
#include "search.h"

namespace fog {

struct Params {
    BeliefParams belief;
    const Weights* weights = &FITTED;  // for the evaluation; the belief has its own
    int boards = 96;            // positions searched per move
    int risk_boards = 8000;     // positions checked for king risk
    float scale = 1.0f;         // log-odds to probability
    float aversion = 0.10f;     // standard deviations taken off the average
    float hidden_early = 12;    // king risk is multiplied by this for the first 10 moves ...
    float hidden_late = 2.5f;   // ... and by this later, for attackers the belief holds unlikely
    float queen_early = 0.05f;  // taken off queen moves in the first 8 moves, captures aside
    float queen_risk = 0;       // extra cost of a hidden piece taking our queen, times its chance
    float ignored = 0.5f;       // trust in the move model's chance that a check goes unanswered
    float guarded = 4;          // odds that an unseen piece defends what we take, against the belief's
    float book_margin = 0.02f;  // a repertoire move may score this much below the best
    int book_moves = 12;
    float shuffle = 0.008f;     // early moves within this of the best are chosen at random
    int tie_break = 0;          // 1: a bracket's third game, in which a draw is a win for Black
    int system[2] = {-1, -1};   // by colour. -1: drawn by weight; 100: no repertoire
    int max_depth = 8;
    // Which moves are searched deeper. Dropping all but one after a shallow search used to end the
    // turn there, often within a hundredth of its time (RESEARCH.md).
    int least = 4;              // this many, however much worse they look
    float slack = 0.2f;         // ... and those a deeper search could lift by this much / depth
};

// Set-ups rather than lines, because the opponent's moves are hidden. The next move is the first
// one listed that can be played and was not played before, if the search agrees within a margin.
// Every Black set-up plays c6 before d5, which keeps a queen on a4 away from the king.
// The measured score of these and of the set-ups left out is in RESEARCH.md.
struct System { int side; float weight; const char* name; std::vector<const char*> moves; };
inline const std::vector<System>& repertoire() {
    static const std::vector<System> all = {
        {WHITE, 0.35f, "d4 c4 Nc3 Bf4", {"d2d4", "c2c4", "b1c3", "c1f4", "e2e3", "g1f3", "f1d3", "e1g1", "a1c1", "h2h3"}},
        {WHITE, 0.30f, "d4 Nf3 Bf4", {"d2d4", "g1f3", "c1f4", "e2e3", "c2c4", "b1c3", "f1d3", "e1g1", "h2h3"}},
        {WHITE, 0.35f, "c4 Nc3 g3", {"c2c4", "b1c3", "g2g3", "f1g2", "g1f3", "e1g1", "d2d3", "c1d2", "a1b1"}},
        {BLACK, 0.40f, "c6 d5 e6 Nd7", {"c7c6", "d7d5", "e7e6", "b8d7", "g8f6", "f8d6", "e8g8", "b7b6", "c8b7"}},
        {BLACK, 0.30f, "Nf6 c6 e6 d5", {"g8f6", "c7c6", "e7e6", "d7d5", "f8e7", "e8g8", "b8d7"}},
        {BLACK, 0.30f, "e6 c6 Nf6 d5", {"e7e6", "c7c6", "g8f6", "d7d5", "f8e7", "e8g8", "b8d7"}},
        // What most ladder bots play. Never drawn: tools/arena.cpp uses them for realistic opponents.
        {WHITE, 0, "field d4 Bf4 e3 Nd2", {"d2d4", "c1f4", "e2e3", "b1d2", "f1d3", "g1e2", "e1g1", "c2c4"}},
        {BLACK, 0, "field d5 Nf6 Nc6 Bd7", {"d7d5", "g8f6", "b8c6", "c8d7", "e7e6", "f8e7", "e8g8"}},
    };
    return all;
}

struct Decision {
    Move move;
    float score = 0.5f, risk = 0;
    int depth = 0, boards = 0;
    size_t belief = 0;
    bool book = false, rebuilt = false;
};

class Player {
public:
    Params par;
    Belief belief;
    int us = WHITE, moves = 0;

    explicit Player(Params p = Params()) : par(p), search_(*p.weights) {}
    void start(const Pos& p, int side, u64 seed) {
        us = side;
        moves = 0;
        rng_.seed(seed);
        belief.rng.seed(seed ^ 0x5EED);
        belief.par = par.belief;
        belief.start(p, side);
        system_ = nullptr;
        played_.clear();
        shapes_.clear();
        for (int c : {WHITE, BLACK}) search_.draw[c] = !par.tie_break ? 0 : c == BLACK ? 6000 : -6000;
        first_ply_ = p.side == side ? 0 : 1;
        int fixed = par.system[side];
        if (fixed >= 0 && fixed < int(repertoire().size())) system_ = &repertoire()[size_t(fixed)];
        if (fixed < 0) {
            double u = rng_.uniform();
            for (const System& s : repertoire()) if (s.side == side && s.weight > 0) { system_ = &s; if ((u -= s.weight) < 0) break; }
        }
    }
    // Joins a game after n of our moves, knowing nothing but the next view.
    void resume(int n) { moves = n; belief.forget(); }
    const char* system() const { return system_ ? system_->name : "none"; }

    Decision turn(const View& v, double deadline) {
        Decision d;
        d.rebuilt = !belief.see(v);
        d.belief = belief.at.size();
        decide(v, d, deadline);
        return d;
    }
    // Call once the move is sent.
    void played(Move m) {
        const Pos& p = belief.at[0].p;
        shapes_[shape(p, m)]++;
        played_.push_back(m);
        moves++;
        belief.play(m);
    }

private:
    struct Candidate { Move m; std::vector<float> v; float risk, queen, score; std::vector<char> guard; float mean = 0; };
    Rng rng_;
    Search search_;
    mutable Search replies_;  // weighs what the opponent may answer
    const System* system_ = nullptr;
    u64 seen_ = 0;
    std::vector<float> weight_;  // of each searched position
    std::vector<Move> played_;
    std::map<u64, int> shapes_;  // our own arrangements after each move, to avoid shuffling
    int first_ply_ = 0;

    u64 shape(Pos p, Move m) const {
        p.make(m);
        u64 h = 0;
        for (u64 b = p.color[us]; b;) { int s = pop(b); h ^= T.zob[us][p.sq[s]][s]; }
        return h;
    }

    void decide(const View& v, Decision& d, double deadline) {
        const std::vector<Particle>& all = belief.at;
        MoveList l;
        all[0].p.generate(l);
        if (d.rebuilt) {  // the guess may allow moves that the view rules out
            int n = 0;
            for (Move m : l) if (v.seen & bit(m.to)) l.m[n++] = m;
            l.n = n;
        }
        if (!l.n) return;
        d.move = l.m[0];
        for (Move m : l) if (all[0].p.sq[m.to] == KING) { d.move = m; d.score = 1; return; }
        if (l.n < 2) return;

        std::vector<Candidate> c;
        for (Move m : l) if (m.promo == NONE || m.promo == QUEEN) c.push_back({m, {}, 0, 0, 0, {}});
        seen_ = v.seen;
        king_risk(c, deadline);
        for (Candidate& x : c) d.risk = std::max(d.risk, x.risk);

        std::vector<const Pos*> boards;
        weight_.clear();
        if (all.size() <= size_t(par.boards)) for (const Particle& x : all) { boards.push_back(&x.p); weight_.push_back(x.w); }
        else { boards = belief.sample(size_t(par.boards)); weight_.assign(boards.size(), 1.f / float(boards.size())); }
        size_t n = boards.size();
        for (Candidate& x : c) x.v.assign(n, 0);
        // On recorded games a capture meets an unseen defender far more often than the belief expects
        // (RESEARCH.md), so positions with one count for more when that capture is rated.
        if (par.guarded != 1) for (Candidate& x : c) {
            const Pos& p = *boards[0];
            if (p.captured(x.m) == NONE || p.sq[x.m.from] == KING) continue;
            x.guard.resize(n);
            for (size_t k = 0; k < n; k++) x.guard[k] = (boards[k]->attackers(us ^ 1, x.m.to, boards[k]->occ() & ~bit(x.m.from)) & ~v.seen) != 0;
        }
        search_.new_turn();
        search_.deadline = deadline;
        search_.plies_left = std::max(1, 300 - (2 * moves + first_ply_));
        static const size_t widest[] = {0, 256, 14, 9, 6, 5, 4, 4, 4};
        for (int depth = 1; depth <= std::min(par.max_depth, 8) && !search_.stopped; depth++) {
            size_t k = 0;
            std::vector<std::vector<float>> now(c.size(), std::vector<float>(n));
            for (; k < n; k++) {
                int best = -INF;
                for (size_t i = 0; i < c.size(); i++) {
                    Pos q = *boards[k];
                    q.make(c[i].m);
                    int s = -search_.alpha_beta(q, depth - 1, -INF, -std::max(best - 3000, -INF), 1);
                    if (search_.stopped) break;
                    best = std::max(best, s);
                    now[i][k] = value(q, s, {c[i].m.to, boards[k]->captured(c[i].m) != NONE});
                }
                if (search_.stopped) break;
            }
            if (depth == 1) {
                if (!k) { pick_blind(c, d); return; }
                for (size_t i = 0; i < c.size(); i++) { c[i].v = now[i]; c[i].v.resize(k); }
                n = k;
            } else {
                if (k * 4 < n) break;
                for (size_t i = 0; i < c.size(); i++) {  // boards not reached move by the average change
                    double change = 0;
                    int m = 0;
                    for (size_t b = 0; b < k; b++) if (now[i][b] >= 0 && c[i].v[b] >= 0) { change += now[i][b] - c[i].v[b]; m++; }
                    for (size_t b = 0; b < n; b++) {
                        if (b < k) c[i].v[b] = now[i][b];
                        else if (c[i].v[b] >= 0 && m) c[i].v[b] = std::min(1.f, std::max(0.f, c[i].v[b] + float(change / m)));
                    }
                }
            }
            for (Candidate& x : c) rate(x);
            std::sort(c.begin(), c.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
            d.depth = depth;
            d.boards = int(k);
            if (search_.stopped) break;
            size_t keep = 1;
            for (; keep < c.size() && keep < widest[std::min(depth + 1, 8)]; keep++)
                if (int(keep) >= par.least && c[keep].score < c[0].score - 0.02f && hopeless(c[keep], c[0], par.slack / float(depth))) break;
            // The repertoire move stays in the running however it ranks.
            Move b = book_move(l);
            for (size_t i = keep; i < c.size(); i++) if (b.ok() && c[i].m == b) { std::swap(c[keep], c[i]); keep++; break; }
            c.resize(keep);
            if (keep == 1) break;
        }
        std::sort(c.begin(), c.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
        size_t pick = 0;
        Move b = book_move(l);
        if (b.ok()) for (size_t i = 0; i < c.size(); i++)
            if (c[i].m == b && c[i].score >= c[0].score - par.book_margin && c[i].risk <= c[0].risk + 0.01f) { pick = i; d.book = true; }
        if (!d.book && moves < 8 && par.shuffle > 0) {
            size_t near = 1;
            while (near < c.size() && c[near].score >= c[0].score - par.shuffle) near++;
            pick = size_t(rng_.next() % near);
        }
        d.move = c[pick].m;
        d.score = c[pick].score;
        d.risk = c[pick].risk;
    }

    // -1 marks a position where our king can be taken at once; king_risk accounts for those.
    float value(const Pos& after, int s, Last last) const {
        if (s <= -(WIN - 1)) return -1;
        float p = 1 / (1 + std::exp(-par.scale * float(s) / 1000));
        if (par.ignored > 0 && after.half < 100 && search_.plies_left > 1 && after.can_take_king(us)) {  // nothing tells the opponent it is in check
            MoveList l;
            after.generate(l);
            float w[256], miss = 0;
            move_probabilities(after, l, 0, *par.belief.weights, w, last, Own(), &replies_);
            for (int i = 0; i < l.n; i++) {
                if (after.captured(l.m[i]) == KING) continue;
                Pos q = after;
                q.make(l.m[i]);
                if (q.can_take_king(us)) miss += w[i];
            }
            p += par.ignored * miss * (1 - p);
        }
        return p;
    }
    void rate(Candidate& x) const {
        double s = 0, s2 = 0, n = 0;
        for (size_t i = 0; i < x.v.size(); i++) {
            double v = x.v[i], w = weight_[i] * (!x.guard.empty() && x.guard[i] ? par.guarded : 1.f);
            if (v >= 0) { s += w * v; s2 += w * v * v; n += w; }
        }
        double mean = n > 0 ? s / n : 0, sd = n > 0 ? std::sqrt(std::max(0.0, s2 / n - mean * mean)) : 0;
        x.mean = float(mean);
        double r = std::min(1.0, x.risk * double(moves < 10 ? par.hidden_early : par.hidden_late));
        // The boost is for risks the belief may understate; a known risk is already right.
        r = std::max(double(x.risk), std::min(r, 0.25 + 0.75 * x.risk));
        x.score = float((1 - r) * std::max(0.0, mean - par.aversion * sd));
        const Pos& p = belief.at[0].p;
        if (moves < 8 && p.sq[x.m.from] == QUEEN && p.sq[x.m.to] == NONE) x.score -= par.queen_early;
        x.score -= par.queen_risk * x.queen;
        auto it = shapes_.find(shape(belief.at[0].p, x.m));
        if (it == shapes_.end()) return;
        if (par.tie_break) {  // our side of a repetition: the third time, the game may well be drawn
            float drawn = it->second > 1 ? 0.3f : 0.03f;
            x.score += drawn * ((us == BLACK ? 1.f : 0.f) - x.score);
        } else if (x.score > 0.45f) x.score -= 0.015f * float(it->second);
    }
    bool hopeless(const Candidate& a, const Candidate& b, double slack) const {
        double s = 0, s2 = 0, n = 0;
        for (size_t i = 0; i < a.v.size(); i++) {
            double x = std::max(a.v[i], 0.f) - std::max(b.v[i], 0.f), w = weight_[i];
            s += w * x; s2 += w * x * x; n += w;
        }
        double mean = s / n, se = std::sqrt(std::max(0.0, s2 / n - mean * mean) / double(a.v.size()));
        return a.mean - b.mean + 2.5 * se + slack < 0;
    }
    void king_risk(std::vector<Candidate>& c, double deadline) {
        std::vector<double> bad(c.size()), queen(c.size());
        double w = 0, end = std::min(deadline - 5, now_ms() + std::max(5.0, (deadline - now_ms()) * 0.15));
        const std::vector<Particle>& all = belief.at;
        bool every = all.size() <= size_t(par.risk_boards);
        std::vector<const Pos*> some;
        if (!every) some = belief.sample(size_t(par.risk_boards));
        size_t n = every ? all.size() : some.size();
        // Visit in a scattered order so that stopping early still leaves a fair sample.
        size_t step = n > 7 ? 7919 % n : 1;
        while (step > 1 && gcd(step, n) != 1) step--;
        if (!step) step = 1;
        for (size_t j = 0, i = 0; j < n; j++, i = (i + step) % n) {
            const Pos& p = every ? all[i].p : *some[i];
            double x = every ? all[i].w : 1.0;
            w += x;
            for (size_t k = 0; k < c.size(); k++) {
                Pos q = p;
                q.make(c[k].m);
                if (q.can_take_king(us ^ 1)) bad[k] += x;
                else if (par.queen_risk > 0) for (u64 b = q.pieces(us, QUEEN); b;) {
                    int s = pop(b);
                    u64 by = q.attackers(us ^ 1, s, q.occ());
                    // Seen attackers are in the search already; a defended queen may take a queen back.
                    if (!by || (by & seen_)) continue;
                    if ((by & ~q.type[QUEEN]) || !q.attacked(us, s)) { queen[k] += x; break; }
                }
            }
            if ((j & 63) == 63 && now_ms() > end) break;
        }
        for (size_t k = 0; k < c.size(); k++) { c[k].risk = float(w > 0 ? bad[k] / w : 0); c[k].queen = float(w > 0 ? queen[k] / w : 0); }
    }
    static size_t gcd(size_t a, size_t b) { return b ? gcd(b, a % b) : a; }

    // No time to search one board: the safest move, captures first.
    void pick_blind(const std::vector<Candidate>& c, Decision& d) {
        double best = -1e9;
        const Pos& p = belief.at[0].p;
        for (const Candidate& x : c) {
            int v = p.captured(x.m);
            double s = -20.0 * x.risk + (v == NONE ? 0 : VALUE[v] / 1000.0);
            if (s > best) { best = s; d.move = x.m; d.risk = x.risk; }
        }
    }
    Move book_move(const MoveList& l) const {
        if (!system_ || moves >= par.book_moves) return Move();
        const Pos& p = belief.at[0].p;
        for (const char* s : system_->moves) {
            Move m = parse_uci(s);
            bool done = false, legal = false;
            for (Move x : played_) done |= x.from == m.from && x.to == m.to;
            for (int i = 0; i < l.n; i++) legal |= l.m[i] == m;
            if (!done && legal && p.sq[m.to] == NONE && home(m, p.sq[m.from])) return m;
        }
        return Move();
    }
    // The listed square must still hold the piece the plan means.
    static bool home(Move m, int t) {
        static const int back[8] = {ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK};
        int r = rank_of(m.from);
        return r == 1 || r == 6 ? t == PAWN : t == back[file_of(m.from)];
    }
};

}  // namespace fog
