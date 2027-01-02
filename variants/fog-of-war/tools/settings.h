// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Shared by arena.cpp and leaks.cpp: a player's settings from "name=value,name=value", or "-"
// for the defaults, a player that draws moves from the fitted model, and varied starts.
#pragma once
#include <iostream>
#include <sstream>
#include <string>

#include "../bot/engine/player.h"
#include "../bot/engine/weights.h"
#include "load.h"

using namespace fog;

struct Setting { Params p; bool greedy = false, human = false; double ms = 0; };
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
        else if (k == "calm") p.belief.calm = v;
        else if (k == "power") p.belief.keep_power = v;
        else if (k == "trust") p.belief.trust = v;
        else if (k == "prior") p.belief.prior = v > 0;
        else if (k == "scale") p.scale = v;
        else if (k == "aversion") p.aversion = v;
        else if (k == "early") p.hidden_early = v;
        else if (k == "late") p.hidden_late = v;
        else if (k == "queen_early") p.queen_early = v;
        else if (k == "queen_risk") p.queen_risk = v;
        else if (k == "guarded") p.guarded = v;
        else if (k == "ignored") p.ignored = v;
        else if (k == "margin") p.book_margin = v;
        else if (k == "shuffle") p.shuffle = v;
        else if (k == "white") p.system[WHITE] = int(v);
        else if (k == "black") p.system[BLACK] = int(v);
        else if (k == "book_moves") p.book_moves = int(v);
        else if (k == "depth") p.max_depth = int(v);
        else if (k == "least") p.least = int(v);
        else if (k == "tie") p.tie_break = int(v);
        else if (k == "slack") p.slack = v;
        else if (k == "ms") x.ms = v;
        else { std::cerr << "unknown setting " << k << "\n"; exit(2); }
    }
    return x;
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
