// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
#pragma once
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../bot/engine/model.h"

namespace fog {

// Another weights file written by fit.cpp, for comparing fits.
inline const Weights* load(const std::string& path) {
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

struct Record { float result; std::vector<Move> moves; };
// Games in fit.cpp's format, with moves in UCI.
inline std::vector<Record> read_games(const std::string& path) {
    std::vector<Record> out;
    std::ifstream in(path);
    for (std::string line, s; std::getline(in, line);) {
        std::istringstream ss(line);
        Record g;
        float weight;
        if (!(ss >> g.result >> weight)) continue;
        while (ss >> s) g.moves.push_back(parse_uci(s));
        out.push_back(g);
    }
    return out;
}

}  // namespace fog
