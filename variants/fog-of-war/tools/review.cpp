// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Reviews recorded games from one side: replays them through the engine, which sees only that
// side's views, and compares its belief and its choices with the true position.
//   review <side: white|black> <ms per move> <seed> <settings: model file or -> < moves
// Input: one game a line, moves in UCI. For each of our turns: the move played, what it cost with
// full information (log-odds, depth 6), the weight the belief gave the true position, the risk it
// saw to our king and whether the king could be taken, the same for an unseen attack on our queen,
// and the engine's own choice now.
#include <iostream>
#include <sstream>

#include "../bot/engine/habits_table.h"
#include "../bot/engine/player.h"
#include "../bot/engine/weights.h"

const fog::Tables fog::T;
using namespace fog;

int main(int argc, char** argv) {
    if (argc < 4) return 1;
    int us = std::string(argv[1]) == "white" ? WHITE : BLACK;
    double ms = atof(argv[2]);
    Search truth;
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream in(line);
        Pos p;
        p.from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        Player pl;
        pl.start(p, us, strtoull(argv[3], nullptr, 10));
        int ply = 0;
        double cost_all = 0, held = 0, turns = 0;
        for (std::string s; in >> s; ply++) {
            Move m = parse_uci(s);
            if (p.side == us) {
                View v;
                v.of(p, us);
                Decision d = pl.turn(v, now_ms() + ms);
                double w = 0, hit = 0;  // hit: the belief's chance that something unseen attacks our queen
                u64 queens = p.pieces(us, QUEEN);
                auto attacked = [&](const Pos& q) { for (u64 b = queens; b;) if (q.attackers(us ^ 1, pop(b), q.occ()) & ~v.seen) return true; return false; };
                for (const Particle& x : pl.belief.at) {
                    if (x.p.hash() == p.hash()) w = double(x.w);
                    if (attacked(x.p)) hit += double(x.w);
                }
                auto score = [&](Move x) {
                    Pos q = p;
                    if (p.captured(x) == KING) return WIN;
                    q.make(x);
                    truth.new_turn();
                    truth.deadline = 1e18;
                    return -truth.alpha_beta(q, 5, -INF, INF, 1);
                };
                MoveList l;
                p.generate(l);
                int best = -INF;
                Move top;
                for (Move x : l) { int z = score(x); if (z > best) best = z, top = x; }
                int got = score(m), alt = score(d.move);
                double cost = std::min(best - got, 9999) / 1000.0;
                cost_all += std::min(cost, 5.0);
                turns++;
                held += w > 0;
                Pos q = p;
                q.make(m);
                printf("%3d %-6s true %+6.2f cost %5.2f  belief %6zu truth %.4f  risk %.3f%s  queen %.2f%s  now %s cost %.2f p=%.2f%s best %s%s\n", ply / 2 + 1, s.c_str(), got / 1000.0, cost,
                       pl.belief.at.size(), w, double(d.risk), p.captured(m) != KING && q.can_take_king(us ^ 1) ? " KING HANGS" : "", hit, attacked(p) ? " ATTACKED" : "", uci(d.move).c_str(),
                       std::min(best - alt, 9999) / 1000.0, double(d.score), d.book ? " book" : "", uci(top).c_str(), cost > 0.8 ? "  <<<" : "");
                if (p.captured(m) == KING) break;
                pl.played(m);
            }
            if (p.captured(m) == KING) break;
            p.make(m);
        }
        printf("== %d turns, mean cost %.3f, truth held %.1f%%\n", int(turns), cost_all / turns, 100 * held / turns);
    }
}
