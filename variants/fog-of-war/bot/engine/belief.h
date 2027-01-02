// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// The belief: every position that fits all we have been shown, each with a weight. A turn plays
// our move on each position, branches over the opponent's moves weighted by the move model, and
// keeps the results that would show us exactly what we now see.
#pragma once
#include <algorithm>
#include <functional>
#include <unordered_map>
#include <vector>

#include "habits.h"
#include "model.h"
#include "search.h"

namespace fog {

struct Particle { Pos p; float w; Own own; };  // own: the opponent's last move on the way here

struct BeliefParams {
    size_t cap = 20000;    // positions kept after each turn
    float floor = 0.05f;   // share of the opponent's moves taken as uniformly random
    float keep_power = 0.7f;  // below 1, thinning keeps more unlikely positions
    float calm = 1;        // the move model's scores count this much, the moves' worth aside, once the opening is over;
                           // 0.74 follows ladder bots better, but has not beaten 1 in matches yet (RESEARCH.md)
    bool prior = true;     // false: every opponent move equally likely
    size_t searched = 6000;   // the likeliest positions, where captures are searched to weigh the opponent's moves
    double search_ms = 500;   // and no longer than this in a turn: a slow machine does without the rest
    const Weights* weights = &FITTED;
    const Habits* habits = &recorded_habits();
    float trust = 2;       // the model's say against the recorded habits, in games; 0 leaves habits out
};

// What each move in l is worth to the mover once captures are played out, less the best of them:
// 0 to -3, in log-odds of the game. The mover may not see why, but players mostly avoid losing material.
inline void move_worth(const Pos& p, const MoveList& l, Search& search, float* v) {
    float best = -1e9f;
    for (int i = 0; i < l.n; i++) {
        Pos q = p;
        q.make(l.m[i]);
        v[i] = float(std::max(-4000, std::min(4000, -search.alpha_beta(q, 0, -INF, INF, 1)))) / 1000;
        best = std::max(best, v[i]);
    }
    for (int i = 0; i < l.n; i++) v[i] = std::max(v[i] - best, -3.f);
}

// Fills w with the probability of each move in l. Without a search the moves' worth is left out.
inline void move_probabilities(const Pos& p, const MoveList& l, float floor, const Weights& model, float* w, Last last = Last(), Own own = Own(),
                               Search* search = nullptr, float scale = 1) {
    MoveContext c(p, last, own);
    float top = -1e9f, z = 0, v[256] = {};
    if (search && l.n && model.move[M_WORTH] != 0) move_worth(p, l, *search, v);
    for (int i = 0; i < l.n; i++) top = std::max(top, w[i] = scale * move_score(p, c, l.m[i], model) + model.move[M_WORTH] * v[i]);
    for (int i = 0; i < l.n; i++) z += w[i] = std::exp(w[i] - top);
    for (int i = 0; i < l.n; i++) w[i] = (1 - floor) * w[i] / z + floor / float(l.n);
}

class Belief {
public:
    std::vector<Particle> at;  // our turn: weights sum to 1
    BeliefParams par;
    int us = WHITE, rebuilds = 0;
    double surprise = 0;  // -log of the probability the last view was given
    Rng rng;

    void start(const Pos& p, int side) {
        us = side;
        rebuilds = 0;
        last_ = Last();
        at.assign(1, {p, 1, Own()});
        ahead_.clear();
        before_.clear();
        ends_.clear();
        fresh_ = p.side == us;
        plays_ = 0;
        if (!fresh_) { before_ = at; expand(); }
    }
    // The history is lost: the next view rebuilds the belief.
    void forget() { fresh_ = false; before_.clear(); ahead_.clear(); ends_.clear(); }
    // Plays our move and works out the opponent's replies. Runs on the opponent's time.
    void play(Move m) {
        fresh_ = false;
        plays_++;
        before_ = at;
        // Every position agrees on whether we just took something: we saw it.
        if (!at.empty()) last_ = {m.to, at[0].p.captured(m) != NONE};
        for (Particle& x : before_) x.p.make(m);
        expand();
    }
    // Keeps what fits the new view. False if nothing did and the belief was rebuilt from the view.
    bool see(const View& v) {
        if (fresh_) return true;  // White's first turn
        std::vector<Particle> next;
        next.reserve(par.cap * 2);
        std::unordered_map<u64, uint32_t> index;
        index.reserve(par.cap * 2);
        size_t e = 0;
        for (size_t i = 0; i < before_.size(); i++) {
            const Pos& p = before_[i].p;
            u64 lost = p.color[us] & ~v.own, opp = p.color[us ^ 1];
            bool possible = p.color[us] == (v.own | lost) && count(lost) <= 1;
            for (size_t end = ends_[i]; e < end; e++) {
                if (!possible) continue;
                const Branch& b = ahead_[e];
                bool ep = p.is_ep(b.m);
                u64 hit = ep ? bit(b.m.to + (us == WHITE ? 8 : -8)) : bit(b.m.to) & p.color[us];
                if (hit != lost) continue;
                u64 now = (opp & ~bit(b.m.from)) | bit(b.m.to);
                bool castles = p.sq[b.m.from] == KING && (b.m.to - b.m.from == 2 || b.m.from - b.m.to == 2);
                if (!castles && (now & v.seen) != v.opp) continue;
                Particle q{p, before_[i].w * b.w, {b.m.from, b.m.to, lost != 0}};
                q.p.make(b.m);
                if (!v.matches(q.p, us)) continue;
                auto put = index.emplace(q.p.hash(), uint32_t(next.size()));
                if (put.second) next.push_back(q);
                else {  // two ways to the same position: the likelier one's last move
                    Particle& o = next[put.first->second];
                    if (q.w > o.w) o.own = q.own;
                    o.w += q.w;
                }
            }
        }
        bool ok = !next.empty();
        double fits = 0, all = 0;
        for (const Particle& x : next) fits += double(x.w);
        for (const Particle& x : before_) all += double(x.w);
        surprise = ok ? -std::log(fits / all) : 20;
        if (!ok) { rebuild(v, next); rebuilds++; }
        thin(next);
        at.swap(next);
        return ok;
    }
    // k positions drawn by weight, evenly spread through the belief.
    std::vector<const Pos*> sample(size_t k) {
        std::vector<const Pos*> out;
        double u = rng.uniform(), sum = 0;
        for (const Particle& x : at) {
            sum += double(x.w) * double(k);
            while (u < sum && out.size() < k) { out.push_back(&x.p); u += 1; }
        }
        while (out.size() < k) out.push_back(&at.back().p);
        for (size_t i = k - 1; i > 0; i--) std::swap(out[i], out[rng.next() % (i + 1)]);
        return out;
    }

private:
    struct Branch { Move m; float w; };
    Search search_;
    Last last_;
    bool fresh_ = true;  // the start position, and we move first
    int plays_ = 0;      // moves we have made
    std::vector<Particle> before_;  // after our move, the opponent to move
    std::vector<Branch> ahead_;
    std::vector<size_t> ends_;

    void expand() {
        ahead_.clear();
        ends_.clear();
        float w[256], least = 0;
        if (before_.size() > par.searched) {
            std::vector<float> v;
            v.reserve(before_.size());
            for (const Particle& x : before_) v.push_back(x.w);
            std::nth_element(v.begin(), v.begin() + long(par.searched), v.end(), std::greater<float>());
            least = v[par.searched];
        }
        const double stop = now_ms() + par.search_ms;
        size_t n = 0;
        bool late = false;
        for (const Particle& x : before_) {
            if (++n % 64 == 0 && !late) late = now_ms() > stop;
            MoveList l;
            x.p.generate(l);
            if (x.p.king(us ^ 1) >= 0 && l.n) {  // taking the king would have ended the game
                if (par.prior) move_probabilities(x.p, l, par.floor, *par.weights, w, last_, x.own, x.w >= least && !late ? &search_ : nullptr,
                                                   plays_ <= 8 && phase(x.p) >= 22 ? 1 : par.calm);
                else std::fill(w, w + l.n, 1.f / float(l.n));
                par.habits->mix(x.p, l, par.trust, w);
                for (int i = 0; i < l.n; i++) if (x.p.sq[l.m[i].to] != KING) ahead_.push_back({l.m[i], w[i]});
            }
            ends_.push_back(ahead_.size());
        }
    }
    void thin(std::vector<Particle>& v) {
        double sum = 0;
        for (auto& x : v) sum += x.w;
        for (auto& x : v) x.w = float(x.w / sum);
        if (v.size() <= par.cap) return;
        // Keep each with probability min(1, c * w^power) and divide by it, which leaves every
        // expectation unchanged. c is found by bisection.
        std::vector<float> k(v.size());
        for (size_t i = 0; i < v.size(); i++) k[i] = std::pow(v[i].w, par.keep_power);
        double lo = 0, hi = 1;
        auto expect = [&](double c) { double s = 0; for (float x : k) s += std::min(1.0, c * x); return s; };
        while (expect(hi) < double(par.cap)) hi *= 4;
        for (int i = 0; i < 30; i++) { double mid = (lo + hi) / 2; (expect(mid) < double(par.cap) ? lo : hi) = mid; }
        size_t n = 0;
        sum = 0;
        for (size_t i = 0; i < v.size(); i++) {
            double q = std::min(1.0, hi * k[i]);
            if (rng.uniform() >= q) continue;
            v[n] = v[i];
            v[n].w = float(v[i].w / q);
            sum += v[n++].w;
        }
        v.resize(n);
        for (auto& x : v) x.w = float(x.w / sum);
    }
    // Last resort: hidden pieces from the previous belief, moved off the squares we now see.
    void rebuild(const View& v, std::vector<Particle>& out) {
        const std::vector<Particle>& from = before_.empty() ? at : before_;
        int best = 1 << 30;
        for (int attempt = 0; attempt < 4000 && out.size() < 1000; attempt++) {
            const Pos& old = from[rng.next() % from.size()].p;
            Pos p;
            p.clear();
            p.side = uint8_t(us);
            p.ep = v.ep;
            p.castle = uint8_t(v.castle | (old.castle & (us == WHITE ? 12 : 3)));
            p.half = v.own == old.color[us] ? uint8_t(std::min(old.half + 1, 200)) : 0;
            int left[6];
            for (int t = 0; t < 6; t++) left[t] = count(old.pieces(us ^ 1, t));
            left[KING] = 1;  // a wrong guess may have lost it
            for (u64 b = v.own; b;) { int s = pop(b); p.put(us, v.sq[s], s); }
            for (u64 b = v.opp; b;) { int s = pop(b); p.put(us ^ 1, v.sq[s], s); left[v.sq[s]]--; }
            u64 must = 0;  // an unseen square in front of our pawn holds a piece
            for (u64 b = p.pieces(us, PAWN); b;) must |= bit(pop(b) + (us == WHITE ? 8 : -8));
            must &= ~v.seen & ~v.own;
            for (int t = KING; t >= 0; t--) {
                u64 spots = old.pieces(us ^ 1, t) & ~v.seen & ~p.occ();
                for (; left[t] > 0; left[t]--) {
                    u64 room = ~v.seen & ~p.occ() & (t == PAWN ? 0x00FFFFFFFFFFFF00ULL : ~0ULL);
                    u64 pick = must & room ? must & room : spots ? spots : room;
                    if (!pick) pick = t == KING ? ~p.occ() : 0;
                    if (!pick) break;
                    for (int skip = int(rng.next() % u64(count(pick))); skip; skip--) pick &= pick - 1;
                    int s = lsb(pick);
                    p.put(us ^ 1, t, s);
                    spots &= ~bit(s);
                    must &= ~bit(s);
                }
            }
            for (int s : {0, 4, 7, 56, 60, 63})  // rights need the king and rook at home
                if (p.sq[s] != (s % 8 == 4 ? KING : ROOK) || p.color_at(s) != (s > 7)) p.castle &= uint8_t(~Pos::rights(s));
            int miss = count(p.visible(us) ^ v.seen);
            if (miss < best) { best = miss; out.clear(); }
            if (miss == best) out.push_back({p, 1, Own()});
        }
    }
};

}  // namespace fog
