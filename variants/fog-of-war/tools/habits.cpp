// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Opening habits of the ladder's bots, and how well the belief follows real games.
//   habits write <out habits_table.h> <games.txt>
//   habits score <games.txt> <model file or -> <trust> [cap] [fold of 3 or -1] [floor] [power] [games to learn from]
// "score" follows every game from both sides, as each player saw it, with the habits learned from
// the other games only, or from the games of the last file. It prints the average surprise (-log probability) at the true content of
// the hidden squares, at the new view, and the share of turns whose belief held the true position.
// Then, for moves that a piece could be taken after by something unseen: how often the belief
// expected that and how often it was so, for captures and other moves, all legal ones and those played.
// Last, the same for our pieces where they stand: attacked by something unseen, by type.
#include <algorithm>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>

#include "../bot/engine/belief.h"
#include "../bot/engine/habits_table.h"
#include "../bot/engine/weights.h"
#include "load.h"

const fog::Tables fog::T;
using namespace fog;

int main(int argc, char** argv) {
    if (argc < 4) return 1;
    std::string mode = argv[1];
    Pos start;
    start.from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    if (mode == "write") {
        Habits h;
        for (const Record& g : read_games(argv[3])) h.learn(start, g.moves);
        std::vector<Habit> rows;
        for (auto& k : h.rows()) for (const Habit& r : k.second) rows.push_back(r);
        std::sort(rows.begin(), rows.end(), [](const Habit& a, const Habit& b) { return std::tie(a.key, a.from, a.to) < std::tie(b.key, b.from, b.to); });
        std::ofstream out(argv[2]);
        out << "// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.\n"
               "// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.\n"
               "// Written by tools/habits.cpp. Do not edit by hand.\n#pragma once\n#include \"habits.h\"\n\nnamespace fog {\n\n"
               "const Habit HABIT_ROWS[] = {\n";
        for (size_t i = 0; i < rows.size(); i++) {
            char s[80];
            snprintf(s, sizeof s, "{0x%016llxULL, %d, %d, %d},", (unsigned long long)rows[i].key, rows[i].from, rows[i].to, rows[i].n);
            out << s << (i % 4 == 3 ? "\n" : " ");
        }
        out << "{0, 0, 0, 0}};\n\ninline const Habits& recorded_habits() {\n"
               "    static const Habits all(HABIT_ROWS, sizeof HABIT_ROWS / sizeof *HABIT_ROWS - 1);\n    return all;\n}\n\n}  // namespace fog\n";
        printf("%zu rows\n", rows.size());
        return 0;
    }
    std::vector<Record> games = read_games(argv[2]);
    const Weights* model = std::string(argv[3]) == "-" ? &FITTED : load(argv[3]);
    float trust = std::stof(argv[4]);
    size_t cap = argc > 5 ? size_t(atoi(argv[5])) : 6000;
    int fold = argc > 6 ? atoi(argv[6]) : -1;
    float floor = argc > 7 ? std::stof(argv[7]) : BeliefParams().floor, power = argc > 8 ? std::stof(argv[8]) : BeliefParams().keep_power;
    std::vector<Record> others;
    if (argc > 9) others = read_games(argv[9]);
    struct Sum { double hidden = 0, view = 0, held = 0, lost = 0, n = 0; } sum[4];  // by stage of the game
    double stands[6][6][3] = {};    // [our piece][bin][expected, true, pieces]
    double guard[2][2][6][3] = {};  // [capture][played][bin][expected, true, moves]
    std::mutex lock;
    size_t next = 0;
    auto work = [&] {
        for (;;) {
            size_t g;
            { std::lock_guard<std::mutex> l(lock); do g = next++; while (g < games.size() && fold >= 0 && int(g % 3) != fold); if (g >= games.size()) return; }
            Habits h;
            for (const Record& o : others) h.learn(start, o.moves);
            if (others.empty()) for (size_t i = 0; i < games.size(); i++) if (i != g && games[i].moves != games[g].moves) h.learn(start, games[i].moves);
            for (int us = 0; us < 2; us++) {
                Belief b;
                b.par.cap = cap; b.par.weights = model; b.par.trust = trust; b.par.habits = &h; b.par.floor = floor; b.par.keep_power = power;
                b.rng.seed(g * 2 + u64(us));
                Pos p = start;
                b.start(p, us);
                Sum mine[4];
                for (size_t i = 0; i < games[g].moves.size(); i++) {
                    Move m = games[g].moves[i];
                    if (p.side == us) {
                        View v;
                        v.of(p, us);
                        bool ok = b.see(v);
                        Sum& s = mine[std::min<size_t>(i / 16, 3)];
                        double hidden = 0, now[64][7] = {};
                        for (const Particle& x : b.at) for (u64 q = ~v.seen; q;) { int k = pop(q); now[k][x.p.sq[k]] += double(x.w); }
                        for (u64 q = ~v.seen; q;) { int k = pop(q); hidden -= std::log(0.999 * now[k][p.sq[k]] + 0.001 / 7); }
                        s.hidden += hidden; s.view += b.surprise; s.lost += !ok; s.n++;
                        for (const Particle& x : b.at) if (x.p.hash() == p.hash()) { s.held++; break; }
                        MoveList l;
                        p.generate(l);
                        double here[2][2][6][3] = {}, still[6][6][3] = {};
                        auto bin_of = [](double e) { return e < .02 ? 0 : e < .1 ? 1 : e < .25 ? 2 : e < .5 ? 3 : e < .8 ? 4 : 5; };
                        for (u64 o = p.color[us]; o;) {
                            int k = pop(o);
                            auto hit = [&](const Pos& q) { return (q.attackers(us ^ 1, k, q.occ()) & ~v.seen) != 0; };
                            double e = 0;
                            for (const Particle& q : b.at) if (hit(q.p)) e += double(q.w);
                            double* c = still[p.sq[k]][bin_of(e)];
                            c[0] += e; c[1] += hit(p); c[2]++;
                        }
                        for (Move x : l) {
                            if (p.sq[x.from] == KING || p.captured(x) == KING) continue;
                            auto taken = [&](const Pos& q) { return (q.attackers(us ^ 1, x.to, q.occ() & ~bit(x.from)) & ~v.seen) != 0; };
                            Pos t = p;
                            if (t.attackers(us ^ 1, x.to, t.occ() & ~bit(x.from)) & v.seen) continue;
                            double e = 0;
                            for (const Particle& q : b.at) if (taken(q.p)) e += double(q.w);
                            int bin = bin_of(e);
                            for (int pl = 0; pl <= (x == m); pl++) { double* c = here[p.captured(x) != NONE][pl][bin]; c[0] += e; c[1] += taken(p); c[2]++; }
                        }
                        {
                            std::lock_guard<std::mutex> lk(lock);
                            for (int k = 0; k < 72; k++) (&guard[0][0][0][0])[k] += (&here[0][0][0][0])[k];
                            for (int k = 0; k < 108; k++) (&stands[0][0][0])[k] += (&still[0][0][0])[k];
                        }
                        if (p.captured(m) == KING) break;
                        b.play(m);
                    }
                    if (p.captured(m) == KING) break;
                    p.make(m);
                }
                std::lock_guard<std::mutex> l(lock);
                for (int k = 0; k < 4; k++) { double* a = &sum[k].hidden; double* c = &mine[k].hidden; for (int j = 0; j < 5; j++) a[j] += c[j]; }
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < 4; i++) pool.emplace_back(work);
    for (auto& t : pool) t.join();
    const char* name[] = {"moves 1-8  ", "moves 9-16 ", "moves 17-24", "later      "};
    double a = 0, v = 0, n = 0;
    for (int k = 0; k < 4; k++) {
        Sum& s = sum[k];
        a += s.hidden; v += s.view; n += s.n;
        printf("  %s hidden %.3f  view %.3f  held %.1f%%  rebuilt %.1f%%\n", name[k], s.hidden / s.n, s.view / s.n, 100 * s.held / s.n, 100 * s.lost / s.n);
    }
    printf("  all         hidden %.3f  view %.3f  (%d turns)\n", a / n, v / n, int(n));
    for (int c = 1; c >= 0; c--) for (int q = 0; q < 2; q++) {
        printf("  %s, %s:", c ? "captures" : "others", q ? "played" : "all");
        for (auto& x : guard[c][q]) printf("  %.2f/%.2f (%d)", x[0] / std::max(1., x[2]), x[1] / std::max(1., x[2]), int(x[2]));
        puts("");
    }
    const char* piece[] = {"pawns", "knights", "bishops", "rooks", "queen", "king"};
    for (int t = 0; t < 6; t++) {
        printf("  our %s where they stand:", piece[t]);
        for (auto& x : stands[t]) printf("  %.2f/%.2f (%d)", x[0] / std::max(1., x[2]), x[1] / std::max(1., x[2]), int(x[2]));
        puts("");
    }
}
