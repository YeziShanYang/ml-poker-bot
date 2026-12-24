// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Plays two settings of the engine against each other, in colour-swapped pairs, and referees.
//   arena <pairs> <ms per move> <threads> <A settings> <B settings> [seed] [games file] [plies]
// With plies, each pair starts from its own balanced position, that many human-like plies in,
// which both sides are told. Without it, games start from the usual position.
// Settings are "name=value,name=value", or "-" for the defaults. Two simple opponents:
// "greedy", the SDK starter bot's rule, and "human", which draws from the fitted move model.
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

#include "../bot/engine/player.h"
#include "../bot/engine/weights.h"

const fog::Tables fog::T;
using namespace fog;

struct Setting { Params p; bool greedy = false, human = false; double ms = 0; };
// Another weights file written by fit.cpp, for comparing fits.
static const Weights* load(const std::string& path) {
    std::ifstream in(path);
    std::string s((std::istreambuf_iterator<char>(in)), {});
    Weights* w = new Weights;
    float* f = &w->move[0];
    size_t n = 0, want = sizeof(Weights) / sizeof(float), i = s.find("FITTED");
    for (i = s.find('{', i); i < s.size() && n < want; i++) {
        if (!strchr("-0123456789", s[i])) continue;
        size_t used;
        f[n++] = std::stof(s.substr(i, 24), &used);
        i += used;
    }
    if (n != want) { std::cerr << "cannot read weights from " << path << "\n"; exit(2); }
    return w;
}

static Setting parse(const std::string& s, double ms) {
    Setting x;
    x.ms = ms;
    x.human = s == "human";
    x.greedy = x.human || s == "greedy";
    if (x.greedy) return x;
    std::istringstream in(s);
    for (std::string kv; std::getline(in, kv, ',');) {
        size_t e = kv.find('=');
        if (e == std::string::npos) continue;
        std::string k = kv.substr(0, e);
        if (k == "eval") { x.p.weights = load(kv.substr(e + 1)); continue; }
        if (k == "model") { x.p.belief.weights = load(kv.substr(e + 1)); continue; }
        float v = std::stof(kv.substr(e + 1));
        Params& p = x.p;
        if (k == "boards") p.boards = int(v);
        else if (k == "cap") p.belief.cap = size_t(v);
        else if (k == "floor") p.belief.floor = v;
        else if (k == "power") p.belief.keep_power = v;
        else if (k == "prior") p.belief.prior = v > 0;
        else if (k == "scale") p.scale = v;
        else if (k == "aversion") p.aversion = v;
        else if (k == "early") p.hidden_early = v;
        else if (k == "late") p.hidden_late = v;
        else if (k == "queen_early") p.queen_early = v;
        else if (k == "queen_risk") p.queen_risk = v;
        else if (k == "ignored") p.ignored = v;
        else if (k == "margin") p.book_margin = v;
        else if (k == "shuffle") p.shuffle = v;
        else if (k == "white") p.system[WHITE] = int(v);
        else if (k == "black") p.system[BLACK] = int(v);
        else if (k == "book_moves") p.book_moves = int(v);
        else if (k == "depth") p.max_depth = int(v);
        else if (k == "ms") x.ms = v;
        else { std::cerr << "unknown setting " << k << "\n"; exit(2); }
    }
    return x;
}

static Move greedy(const Pos& p, Rng& r) {
    MoveList l;
    p.generate(l);
    int best = -1, n = 0;
    Move pick;
    for (Move m : l) {
        int c = p.captured(m), v = c == KING ? 9999 : c != NONE ? VALUE[c] : m.promo == QUEEN ? 50 : 0;
        if (v > best) best = v, n = 0;
        if (v == best && r.next() % u64(++n) == 0) pick = m;
    }
    return pick;
}

static Move human(const Pos& p, Rng& r) {
    MoveList l;
    p.generate(l);
    float w[256];
    for (Move m : l) if (p.captured(m) == KING) return m;
    move_probabilities(p, l, 0, FITTED, w);
    double u = r.uniform();
    for (int i = 0; i < l.n; i++) if ((u -= w[i]) < 0) return l.m[i];
    return l.m[0];
}

struct Stats { double lost = 0, truth = 0, turns = 0, late = 0, depth = 0, boards = 0, belief = 0, hit = 0; };

static Pos opening(Pos start, int plies, Rng& r) {
    Search s;
    for (;;) {
        Pos p = start;
        bool good = true;
        for (int i = 0; i < plies && good; i++) { p.make(human(p, r)); good = p.king(0) >= 0 && p.king(1) >= 0; }
        if (!good || p.can_take_king(0) || p.can_take_king(1)) continue;
        s.new_turn();
        if (std::abs(s.alpha_beta(p, 4, -INF, INF, 1)) < 500) return p;
    }
}

int main(int argc, char** argv) {
    if (argc < 6) return 1;
    int pairs = atoi(argv[1]), threads = atoi(argv[3]);
    Setting set[2] = {parse(argv[4], atof(argv[2])), parse(argv[5], atof(argv[2]))};
    u64 seed = argc > 6 ? strtoull(argv[6], nullptr, 10) : 1;
    std::ofstream out;
    if (argc > 7) out.open(argv[7]);
    int plies_in = argc > 8 ? atoi(argv[8]) : 0;
    Pos start;
    start.from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    std::mutex lock;
    int next = 0, win = 0, draw = 0, loss = 0, white = 0;
    double sum = 0, sum2 = 0, plies = 0;
    std::map<std::string, int> ends;
    std::map<std::string, std::pair<double, int>> systems;
    Stats st[2];
    auto work = [&] {
        std::unique_ptr<Player> pl[2] = {std::make_unique<Player>(set[0].p), std::make_unique<Player>(set[1].p)};
        for (;;) {
            int pair;
            { std::lock_guard<std::mutex> g(lock); if (next >= pairs) return; pair = next++; }
            double got = 0;
            Pos first = start;
            if (plies_in) { Rng o; o.seed(seed * 7919 + u64(pair)); first = opening(start, plies_in, o); }
            for (int g = 0; g < 2; g++) {
                Rng r;
                r.seed(seed * 1000003 + u64(pair) * 2 + u64(g));
                Pos p = first;
                for (int i = 0; i < 2; i++) if (!set[i].greedy) pl[i]->start(p, i ^ g, r.next());
                std::map<u64, int> seen;
                std::string moves, end;
                double result = 0.5;  // for white
                int ply = 0;
                Stats mine[2];
                for (;; ply++) {
                    MoveList l;
                    p.generate(l);
                    if (!l.n) { end = "no move"; break; }
                    if (ply >= 300) { end = "300 plies"; break; }
                    if (p.half >= 100) { end = "50 moves"; break; }
                    if (++seen[p.hash()] >= 3) { end = "threefold"; break; }
                    int who = p.side ^ g;
                    Move m;
                    if (set[who].greedy) m = set[who].human ? human(p, r) : greedy(p, r);
                    else {
                        View v;
                        v.of(p, p.side);
                        double t = now_ms();
                        Decision d = pl[who]->turn(v, t + set[who].ms);
                        double took = now_ms() - t;
                        Stats& s = mine[who];
                        s.turns++;
                        s.lost += d.rebuilt;
                        s.late += took > set[who].ms + 30;
                        s.depth += d.depth;
                        s.boards += d.boards;
                        s.belief += double(d.belief);
                        u64 h = p.hash();
                        for (const Particle& x : pl[who]->belief.at) if (x.p.hash() == h) { s.truth += std::log(double(x.w)); s.hit++; break; }
                        m = d.move;
                        bool legal = false;
                        for (Move x : l) legal |= x == m;
                        if (!legal) { std::cerr << "illegal " << uci(m) << " in " << p.fen() << "\n"; exit(3); }
                        pl[who]->played(m);
                    }
                    moves += " " + uci(m);
                    if (p.captured(m) == KING) { result = p.side == WHITE ? 1 : 0; end = "king"; ply++; break; }
                    p.make(m);
                }
                std::lock_guard<std::mutex> lk(lock);
                double a = g ? 1 - result : result;
                got += a;
                (a == 1 ? win : a == 0 ? loss : draw)++;
                white += result == 1;
                plies += ply;
                ends[end + (ply < 20 ? " <20" : "")]++;
                for (int i = 0; i < 2; i++) {
                    if (set[i].greedy) continue;
                    auto& x = systems[std::string(i ? "B " : "A ") + ((i ^ g) ? "black " : "white ") + pl[i]->system()];
                    x.first += i ? 1 - a : a;
                    x.second++;
                    double* f = &st[i].lost;
                    double* m = &mine[i].lost;
                    for (int k = 0; k < 8; k++) f[k] += m[k];
                }
                if (out && !plies_in) out << result << " 1" << moves << "\n";
            }
            std::lock_guard<std::mutex> lk(lock);
            sum += got / 2;
            sum2 += got * got / 4;
        }
    };
    std::vector<std::thread> v;
    for (int i = 0; i < threads; i++) v.emplace_back(work);
    for (auto& t : v) t.join();
    double n = pairs, mean = sum / n, se = std::sqrt(std::max(0.0, sum2 / n - mean * mean) / std::max(1.0, n - 1));
    printf("A %.1f%% +- %.1f  (+%d =%d -%d)  white won %d of %d, %.0f plies\n", 100 * mean, 100 * se, win, draw, loss, white, 2 * pairs, plies / (2 * n));
    for (auto& e : ends) printf("  %s %d", e.first.c_str(), e.second);
    puts("");
    for (int i = 0; i < 2; i++) {
        Stats& s = st[i];
        if (s.turns) printf("  %c: truth held %.2f%%, log-weight %.2f, rebuilt %.2f%%, late %.2f%%, depth %.1f, boards %.0f, belief %.0f\n", 'A' + i, 100 * s.hit / s.turns,
                            s.truth / std::max(1.0, s.hit), 100 * s.lost / s.turns, 100 * s.late / s.turns, s.depth / s.turns, s.boards / s.turns, s.belief / s.turns);
    }
    for (auto& x : systems) printf("  %-28s %.0f%% of %d\n", x.first.c_str(), 100 * x.second.first / x.second.second, x.second.second);
}
