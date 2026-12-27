// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// The engine process that bot.py runs. One command a line on stdin:
//   ready                                      -> readyok
//   new <white|black> <seed> <start fen>       -> newok
//   turn <board> <castling> <ep> <deadline>    -> bestmove <uci> <notes>
//   resume <own moves made>                    joins a game part-way; prints nothing
//   played <uci>                               thinks ahead; prints nothing
//   inspect <fen>                              -> inspect <visible squares, hex> <moves>   (tests)
//   quit
// <board> is 64 characters from a1, b1, ... to h8: a FEN letter, '.' for empty, '?' for unseen.
// <deadline> is in milliseconds on CLOCK_MONOTONIC, the clock Python's time.monotonic() reads.
#include <iostream>
#include <sstream>

#include "habits_table.h"
#include "player.h"
#include "weights.h"

const fog::Tables fog::T;
using namespace fog;

int main() {
    std::ios::sync_with_stdio(false);
    Player player;
    for (std::string line, cmd; std::getline(std::cin, line);) {
        std::istringstream in(line);
        in >> cmd;
        if (cmd == "quit") break;
        if (cmd == "ready") std::cout << "readyok" << std::endl;
        else if (cmd == "new") {
            std::string side, fen;
            u64 seed;
            in >> side >> seed;
            std::getline(in >> std::ws, fen);
            Pos p;
            if (!p.from_fen(fen)) { std::cout << "error bad fen" << std::endl; continue; }
            player.start(p, side == "white" ? WHITE : BLACK, seed);
            std::cout << "newok" << std::endl;
        } else if (cmd == "draws") {  // for the next game: "even", or "black" when a draw is a win for Black
            std::string who;
            in >> who;
            player.par.tie_break = who == "black";
        } else if (cmd == "turn") {
            std::string board, castling, ep;
            double deadline;
            in >> board >> castling >> ep >> deadline;
            if (board.size() != 64) { std::cout << "error bad board" << std::endl; continue; }
            View v;
            memset(v.sq, NONE, 64);
            for (int s = 0; s < 64; s++) {
                char x = board[size_t(s)];
                if (x == '?') continue;
                v.seen |= bit(s);
                if (x == '.') continue;
                v.sq[s] = uint8_t(std::string("pnbrqk").find(char(x | 32)));
                ((x < 'a' ? WHITE : BLACK) == player.us ? v.own : v.opp) |= bit(s);
            }
            for (char x : castling) { size_t k = std::string("KQkq").find(x); if (k != std::string::npos) v.castle |= uint8_t(1 << k); }
            if (ep.size() == 2) v.ep = uint8_t((ep[1] - '1') * 8 + ep[0] - 'a');
            Decision d = player.turn(v, deadline);
            char note[200];
            snprintf(note, sizeof note, "p=%.3f risk=%.3f depth=%d/%d belief=%zu%s%s", double(d.score), double(d.risk), d.depth, d.boards, d.belief,
                     d.book ? " book" : "", d.rebuilt ? " rebuilt" : "");
            std::cout << "bestmove " << uci(d.move) << ' ' << note << std::endl;
        } else if (cmd == "resume") {
            int n = 0;
            in >> n;
            player.resume(n);
        } else if (cmd == "played") {
            std::string m;
            in >> m;
            player.played(parse_uci(m));
        } else if (cmd == "inspect") {
            std::string fen;
            std::getline(in >> std::ws, fen);
            Pos p;
            p.from_fen(fen);
            MoveList l;
            p.generate(l);
            std::cout << "inspect " << std::hex << p.visible(p.side) << std::dec;
            for (Move m : l) std::cout << ' ' << uci(m);
            std::cout << std::endl;
        }
    }
}
