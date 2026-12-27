// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Where games are lost: plays the engine against itself, or follows recorded games, and sorts
// what each move gave away, judged on the true position, by what the opponent could do next.
//   leaks play <pairs> <ms per move> <threads> <seed> <plies in> <A settings> <B settings> [games file]
//   leaks read <ms per move> <threads> <colour to follow, or both> < games (moves in UCI)
// Settings are as in arena.cpp ("-" for the defaults); only A's moves are counted in "play".
// A line for each cause: moves, the winning chance given away in all of them per 100 games, the
// chance the belief gave to that reply being possible and how often it was, and for lost games,
// how often the largest single loss had this cause. "read" prints the moves played; the engine
// only supplies the belief.
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

#include "../bot/engine/habits_table.h"
#include "../bot/engine/player.h"
#include "../bot/engine/weights.h"
#include "load.h"
#include "settings.h"

const fog::Tables fog::T;
using namespace fog;

struct Row { double n = 0, cost = 0, said = 0, big = 0, saw = 0; };
struct Mistake { std::string cause; double cost, said; std::string text; int ply = 0; };
static std::mutex lock;
static std::map<std::string, Row> table;
static std::map<int, Row> by_move[2];
static double games = 0, lost = 0;
static std::vector<std::string> examples;
static std::ofstream games_out;  // every game: result for A, its side, A's mistakes (ply:cost), start, moves

static double chance(int s) { return 1 / (1 + std::exp(-double(s) / 1000)); }
static const char* NAMES[] = {"pawn", "knight", "bishop", "rook", "queen", "king"};
static std::string name(int t) { return t == PAWN ? NAMES[0] : t == KNIGHT ? NAMES[1] : t == BISHOP ? NAMES[2] : t == ROOK ? NAMES[3] : t == QUEEN ? NAMES[4] : NAMES[5]; }

// What the move m gave away in the true position p, and to which reply.
static Mistake judge(Search& s, const Pos& p, Move m, const Player& pl, const View& v) {
    auto after = [&](Move x, int depth) {
        if (p.captured(x) == KING) return WIN;
        Pos q = p; q.make(x);
        return -s.alpha_beta(q, depth, -INF, INF, 1);
    };
    s.new_turn(); s.deadline = 1e18;
    MoveList l; p.generate(l);
    int best = -INF;
    for (Move x : l) best = std::max(best, after(x, 4));
    Mistake r{"", std::max(0.0, chance(best) - chance(after(m, 4))), 0, ""};
    if (r.cost < 0.04 || p.captured(m) == KING) return r;
    const int us = p.side;
    Pos q = p; q.make(m);
    MoveList o; q.generate(o);
    Move reply; int top = -INF;
    for (Move x : o) {
        int z = WIN;
        if (q.captured(x) != KING) { Pos t = q; t.make(x); z = -s.alpha_beta(t, 3, -INF, INF, 1); }
        if (z > top) top = z, reply = x;
    }
    const int took = q.captured(reply);
    const bool seen = (v.seen >> reply.from & 1) != 0;
    if (took == NONE) r.cause = "a quiet reply, " + std::string(seen ? "seen piece" : "unseen piece");
    else {
        const bool moved = reply.to == m.to;
        r.cause = took == KING ? "king taken" : name(took) + (moved ? p.captured(m) != NONE ? " lost taking something" : " moved into it" : " left standing");
        r.cause += seen ? ", attacker seen" : ", attacker UNSEEN";
    }
    for (const Particle& x : pl.belief.at) {
        Pos b = x.p; b.make(m);
        if (took == NONE) { r.said += b.sq[reply.from] == q.sq[reply.from] && b.color[us ^ 1] >> reply.from & 1 ? x.w : 0; continue; }
        const int target = took == KING ? b.king(us) : reply.to;
        r.said += b.attackers(us ^ 1, target, b.occ()) & ~(took == KING ? 0 : (seen ? 0 : v.seen)) ? x.w : 0;
    }
    char buf[300];
    std::snprintf(buf, sizeof buf, "%-44s cost %.2f belief %.3f  %s then %s  %s", r.cause.c_str(), r.cost, r.said, uci(m).c_str(), uci(reply).c_str(), p.fen().c_str());
    r.text = buf;
    return r;
}

static void add(const std::vector<Mistake>& made, bool was_lost, int us) {
    std::lock_guard<std::mutex> g(lock);
    games++; lost += was_lost;
    const Mistake* worst = nullptr;
    for (size_t i = 0; i < made.size(); i++) {
        const Mistake& x = made[i];
        Row& t = by_move[us][int(i) / 10];
        t.n++; t.cost += x.cost;
        if (x.cause.empty()) { Row& e = table["(under 4% each)"]; e.n++; e.cost += x.cost; continue; }
        Row& r = table[x.cause];
        r.n++; r.cost += x.cost; r.said += x.said;
        if (!worst || x.cost > worst->cost) worst = &x;
    }
    if (was_lost && worst) { table[worst->cause].big++; examples.push_back(worst->text); }
}

static void report() {
    printf("%.0f sides followed, %.0f lost\n%-48s %6s %9s %7s %6s\n", games, lost, "cause", "moves", "given/100", "belief", "worst");
    std::vector<std::pair<std::string, Row>> rows(table.begin(), table.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.cost > b.second.cost; });
    for (auto& [k, r] : rows) printf("%-48s %6.0f %9.1f %7.2f %6.0f\n", k.c_str(), r.n, 100 * r.cost / games, r.said / r.n, r.big);
    for (int c = 0; c < 2; c++) {
        printf("%s, given away per move, by tens of moves:", c == WHITE ? "White" : "Black");
        for (auto& [k, r] : by_move[c]) if (r.n >= 50) printf(" %.4f", r.cost / r.n);
        puts("");
    }
    for (size_t i = 0; i < examples.size() && getenv("SHOW") && i < size_t(atoi(getenv("SHOW"))); i++) puts(examples[i].c_str());
}

int main(int argc, char** argv) {
    if (argc < 5) return 1;
    const std::string mode = argv[1];
    Pos start;
    start.from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    std::vector<std::thread> v;
    if (mode == "play") {
        const int pairs = atoi(argv[2]), threads = atoi(argv[4]), plies_in = atoi(argv[6]);
        const double ms = atof(argv[3]);
        const u64 seed = strtoull(argv[5], nullptr, 10);
        Setting set[2] = {parse(argv[7], ms), parse(argv[8], ms)};
        int next = 0;
        if (argc > 9) games_out.open(argv[9]);
        auto work = [&] {
            std::unique_ptr<Player> pl[2] = {std::make_unique<Player>(set[0].p), std::make_unique<Player>(set[1].p)};
            Search truth;
            for (;;) {
                int g;
                { std::lock_guard<std::mutex> k(lock); if (next >= 2 * pairs) return; g = next++; }
                Rng r; r.seed(seed * 1000003 + u64(g));
                Pos p = start;
                if (plies_in) { Rng o; o.seed(seed * 7919 + u64(g / 2)); p = opening(start, plies_in, o); }
                for (int i = 0; i < 2; i++) pl[i]->start(p, i ^ (g & 1), r.next());
                std::map<u64, int> before;
                std::vector<Mistake> made;
                double result = 0.5;
                std::string moves; const std::string from = p.fen();
                for (int ply = 0; ply < 300 && p.half < 100; ply++) {
                    MoveList l; p.generate(l);
                    if (!l.n || ++before[p.hash()] >= 3) break;
                    const int who = p.side ^ (g & 1);
                    View w; w.of(p, p.side);
                    Decision d = pl[who]->turn(w, now_ms() + set[who].ms);
                    if (who == 0) { made.push_back(judge(truth, p, d.move, *pl[0], w)); made.back().ply = ply; }
                    moves += " " + uci(d.move);
                    pl[who]->played(d.move);
                    if (p.captured(d.move) == KING) { result = who == 0; break; }
                    p.make(d.move);
                }
                add(made, result == 0, g & 1);
                if (games_out.is_open()) {
                    std::lock_guard<std::mutex> k(lock);
                    games_out << result << "|" << (g & 1 ? "black" : "white") << "|";
                    for (const Mistake& x : made) if (!x.cause.empty()) games_out << x.ply << ":" << int(100 * x.cost) << ":" << x.cause << ";";
                    games_out << "|" << from << "|" << moves << "\n";
                }
            }
        };
        for (int i = 0; i < threads; i++) v.emplace_back(work);
    } else {
        const double ms = atof(argv[2]);
        const std::string side = argv[4];
        auto work = [&] {
            Search truth;
            for (std::string line;;) {
                { std::lock_guard<std::mutex> k(lock); if (!std::getline(std::cin, line)) return; }
                for (int us = 0; us < 2; us++) {
                    if (side == (us == WHITE ? "black" : "white")) continue;
                    std::istringstream in(line);
                    auto pl = std::make_unique<Player>();
                    Pos p = start; pl->start(p, us, 1);
                    std::vector<Mistake> made; bool gone = false;
                    for (std::string s; in >> s;) {
                        Move m = parse_uci(s);
                        if (p.side == us) {
                            View w; w.of(p, us);
                            pl->turn(w, now_ms() + ms);
                            made.push_back(judge(truth, p, m, *pl, w));
                            if (p.captured(m) == KING) break;
                            pl->played(m);
                        } else if (p.captured(m) == KING) { gone = true; break; }
                        p.make(m);
                    }
                    add(made, gone, us);
                }
            }
        };
        for (int i = 0; i < atoi(argv[3]); i++) v.emplace_back(work);
    }
    for (auto& t : v) t.join();
    report();
}
