// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Fits bot/engine/weights.h from game records.
//   fit <out weights.h> <games.txt> [moves:<games.txt> ...]
// Files marked "moves:" train the move model only. Files marked "test:" are only ever held out, and
// then nothing else is. "times:<n>:<file>" gives a file's decisions n times the weight.
// "eval:<weights.h>" keeps the evaluation of an earlier fit.
// A line is "<result> <weight for the move model> <move> <move> ...", with the result 1, 0 or 0.5
// for White and moves in UCI or SAN. One game in ten, chosen by its first plies, is held out.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../bot/engine/belief.h"
#include "../bot/engine/habits_table.h"
#include "../bot/engine/weights.h"
using namespace fog;
const Tables fog::T;

struct Game { float result, weight; std::vector<Move> moves; bool held; };

static Move read_move(const Pos& p, std::string s) {
    MoveList l;
    p.generate(l);
    Move u;
    if (s.size() >= 4 && islower(s[0]) && isdigit(s[1]) && islower(s[2]) && isdigit(s[3])) {
        u = parse_uci(s);
        for (Move m : l) if (m == u) return m;
        return Move();
    }
    while (!s.empty() && strchr("+#!?", s.back())) s.pop_back();
    if (s == "O-O" || s == "O-O-O") {
        int d = s == "O-O" ? 2 : -2;
        for (Move m : l) if (p.sq[m.from] == KING && m.to - m.from == d) return m;
        return Move();
    }
    int promo = NONE, type = PAWN;
    size_t e = s.find('=');
    if (e != std::string::npos && e + 1 < s.size()) { promo = int(std::string("PNBRQK").find(s[e + 1])); s.resize(e); }
    if (s.empty()) return Move();
    if (isupper(s[0])) { size_t t = std::string("PNBRQK").find(s[0]); if (t == std::string::npos) return Move(); type = int(t); s.erase(0, 1); }
    s.erase(std::remove(s.begin(), s.end(), 'x'), s.end());
    if (s.size() < 2) return Move();
    int to = (s[s.size() - 1] - '1') * 8 + s[s.size() - 2] - 'a', hits = 0;
    std::string from = s.substr(0, s.size() - 2);
    for (Move m : l) {
        if (m.to != to || p.sq[m.from] != type || m.promo != promo) continue;
        bool good = true;
        for (char c : from) good &= isdigit(c) ? rank_of(m.from) == c - '1' : file_of(m.from) == c - 'a';
        if (good) { u = m; hits++; }
    }
    return hits == 1 ? u : Move();
}

struct Adam {
    std::vector<double> w, prior, m, v, l2;
    int t = 0;
    Adam(std::vector<double> p, double reg) : w(p), prior(p), m(p.size()), v(p.size()), l2(p.size(), reg) {}
    void step(std::vector<double>& g, double lr) {
        t++;
        for (size_t i = 0; i < w.size(); i++) {
            double d = g[i] + l2[i] * (w[i] - prior[i]);
            m[i] = 0.9 * m[i] + 0.1 * d;
            v[i] = 0.999 * v[i] + 0.001 * d * d;
            w[i] -= lr * (m[i] / (1 - pow(0.9, t))) / (sqrt(v[i] / (1 - pow(0.999, t))) + 1e-8);
        }
    }
};

typedef std::vector<std::pair<int, float>> Row;
struct Choice { std::vector<Row> rows; int chosen; float weight; bool held; };
struct Point { Row row; float phase, y, weight; bool held; };

template <class F> static void parallel(size_t n, F f) {
    unsigned k = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> v;
    for (unsigned i = 0; i < k; i++) v.emplace_back([=] { f(i, n * i / k, n * (i + 1) / k); });
    for (auto& t : v) t.join();
}

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    Pos start;
    start.from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    std::vector<Choice> choices;
    std::vector<Point> points;
    Search search;  // with the evaluation in weights.h
    Rng rng;
    rng.seed(7);
    int games = 0, cut = 0;
    bool tests = false;
    std::string keep;
    for (int a = 2; a < argc; a++) tests |= !strncmp(argv[a], "test:", 5);
    for (int a = 2; a < argc; a++) {
        std::string path = argv[a];
        if (path.rfind("eval:", 0) == 0) { keep = path.substr(5); continue; }
        bool moves_only = path.rfind("moves:", 0) == 0, test = path.rfind("test:", 0) == 0;
        if (moves_only || test) path = path.substr(path.find(':') + 1);
        float times = 1;
        if (path.rfind("times:", 0) == 0) {
            times = std::stof(path.substr(6));
            path = path.substr(path.find(':', 6) + 1);
        }
        std::ifstream in(path);
        for (std::string line; std::getline(in, line);) {
            std::istringstream ss(line);
            Game g;
            if (!(ss >> g.result >> g.weight)) continue;
            Pos p = start;
            std::vector<std::pair<Pos, Move>> seq;
            std::string s;
            u64 key = 0;
            while (ss >> s) {
                Move m = read_move(p, s);
                if (!m.ok()) { if (s.size() > 1) cut++; break; }
                seq.push_back({p, m});
                p.make(m);
                if (seq.size() == 12) key = p.hash();
            }
            if (seq.size() < 6) continue;
            if (!key) key = p.hash();
            g.held = tests ? test : key % 10 == 0;
            g.weight *= times;
            games++;
            for (size_t i = 0; i < seq.size(); i++) {
                const Pos& q = seq[i].first;
                if (g.weight > 0 && rng.uniform() < 0.8 && choices.size() < 400000) {
                    Last last;
                    if (i) last = {seq[i - 1].second.to, seq[i - 1].first.captured(seq[i - 1].second) != NONE};
                    Own own;
                    if (i > 1) own = {seq[i - 2].second.from, seq[i - 2].second.to, seq[i - 2].first.captured(seq[i - 2].second) != NONE};
                    MoveContext c(q, last, own);
                    MoveList l;
                    q.generate(l);
                    Choice ch;
                    ch.weight = g.weight; ch.held = g.held; ch.chosen = -1;
                    float worth[256];
                    move_worth(q, l, search, worth);
                    for (Move m : l) {
                        if (m == seq[i].second) ch.chosen = int(ch.rows.size());
                        Row r;
                        move_features(q, c, m, [&](int j, float v) { r.push_back({j, v}); });
                        r.push_back({M_WORTH, worth[ch.rows.size()]});
                        ch.rows.push_back(r);
                    }
                    if (ch.chosen >= 0 && l.n > 1) choices.push_back(std::move(ch));
                }
                // Quiet positions only: the search resolves captures before it evaluates.
                if (!moves_only && i >= 8 && rng.uniform() < 0.35 && points.size() < 1500000 && q.captured(seq[i].second) == NONE &&
                    !q.can_take_king(q.side) && !q.can_take_king(q.side ^ 1)) {
                    Point pt;
                    eval_features(q, [&](int j, float v) { pt.row.push_back({j, v}); });
                    pt.phase = phase(q) / 24.f; pt.y = g.result; pt.held = g.held;
                    pt.weight = times;
                    points.push_back(std::move(pt));
                }
            }
        }
    }
    printf("%d games (%d ended at an unreadable move), %zu decisions, %zu positions\n", games, cut, choices.size(), points.size());
    unsigned k = std::max(1u, std::thread::hardware_concurrency());

    // --- move model: conditional logit
    Adam mv(std::vector<double>(M_COUNT, 0.0), 2e-5);
    mv.w[M_CAPTURE + KING] = mv.prior[M_CAPTURE + KING] = 9;
    auto move_loss = [&](bool held, std::vector<double>* grad, size_t from, size_t to, double* top) {
        std::vector<std::vector<double>> gs(k, std::vector<double>(grad ? M_COUNT : 0));
        std::vector<double> ls(k), ws(k), us(k), ts(k);
        parallel(to - from, [&](unsigned th, size_t a, size_t b) {
            std::vector<double> s;
            for (size_t i = from + a; i < from + b; i++) {
                const Choice& c = choices[i];
                if (c.held != held) continue;
                s.assign(c.rows.size(), 0);
                double mx = -1e9, z = 0;
                size_t best = 0;
                for (size_t j = 0; j < s.size(); j++) {
                    for (auto& f : c.rows[j]) s[j] += f.second * mv.w[size_t(f.first)];
                    if (s[j] > mx) mx = s[j], best = j;
                }
                for (double x : s) z += exp(x - mx);
                ls[th] -= c.weight * (s[size_t(c.chosen)] - mx - log(z));
                us[th] += c.weight * log(double(s.size()));
                ws[th] += c.weight;
                ts[th] += c.weight * (int(best) == c.chosen);
                if (grad) for (size_t j = 0; j < s.size(); j++) {
                    double d = c.weight * (exp(s[j] - mx) / z - (int(j) == c.chosen));
                    for (auto& f : c.rows[j]) gs[th][size_t(f.first)] += d * f.second;
                }
            }
        });
        double l = 0, w = 1e-9, u = 0, t = 0;
        for (unsigned i = 0; i < k; i++) { l += ls[i]; w += ws[i]; u += us[i]; t += ts[i]; if (grad) for (int j = 0; j < M_COUNT; j++) (*grad)[size_t(j)] += gs[i][size_t(j)]; }
        if (grad) for (double& x : *grad) x /= w;
        if (top) { top[0] = t / w; top[1] = u / w; }
        return l / w;
    };
    if (!choices.empty()) {
        for (size_t i = choices.size() - 1; i; i--) std::swap(choices[i], choices[rng.next() % (i + 1)]);
        size_t batch = 8192;
        int epochs = 10;
        for (int e = 0; e < epochs; e++) {
            double lr = 0.03 * (1 - double(e) / epochs) + 0.001;
            for (size_t i = 0; i < choices.size(); i += batch) {
                std::vector<double> g(M_COUNT);
                move_loss(false, &g, i, std::min(choices.size(), i + batch), nullptr);
                mv.step(g, lr);
            }
        }
        double top[2], held = move_loss(true, nullptr, 0, choices.size(), top);
        printf("move model   held-out %.3f nats (uniform %.3f), top-1 %.1f%%; train %.3f\n", held, top[1], 100 * top[0],
               move_loss(false, nullptr, 0, choices.size(), nullptr));
    }

    // --- evaluation: logistic regression on the result, pulled towards plain material and centralisation
    std::vector<double> prior(2 * E_COUNT);
    for (int h = 0; h < 2; h++) {
        double* w = &prior[size_t(h * E_COUNT)];
        for (int t = 0; t < 5; t++) w[E_MATERIAL + t] = VALUE[t] / 250.0;
        for (int t = 0; t < 6; t++) for (int s = 0; s < 64; s++) {
            int f = file_of(s), r = rank_of(s);
            double centre = 3.5 - std::max(fabs(f - 3.5), fabs(r - 3.5));
            double x = t == KNIGHT ? 0.05 * centre - 0.08 : t == BISHOP ? 0.03 * centre - 0.04 : 0;
            if (t == PAWN) x = 0.025 * (r - 1) * (h ? 2 : 1) + (h ? 0 : 0.03 * centre);
            if (t == KING) x = h ? 0.05 * centre : -0.12 * r + (f == 6 || f == 2 || f == 1 ? 0.12 : 0);
            w[E_SQUARE + t * 64 + s] = x;
        }
        for (int t = KNIGHT; t < KING; t++) w[E_MOBILITY + t] = 0.1;
        for (int r = 1; r < 7; r++) w[E_PASSED + r] = 0.03 * r * r * (h ? 1 : 0.4);
        w[E_KING_OPEN] = h ? 0 : -0.1; w[E_KING_PAWNS] = h ? 0 : 0.05; w[E_KING_RING] = -0.06;
        w[E_PAIR] = 0.1; w[E_TEMPO] = 0.05; w[E_ISOLATED] = w[E_DOUBLED] = -0.05;
        w[E_ROOK_OPEN] = 0.12; w[E_ROOK_SEMI] = 0.06;
    }
    Adam ev(prior, 1e-3);
    // Square values stay near the prior: one per square is more than a few thousand games can settle.
    // Of 3e-4 to 1e-1, 1e-2 to 3e-2 had the lowest held-out loss.
    for (int h = 0; h < 2; h++) for (int i = 0; i < E_MATERIAL; i++) ev.l2[size_t(h * E_COUNT + i)] = 2e-2;
    auto eval_loss = [&](bool held, const std::vector<double>& w, std::vector<double>* grad, size_t from, size_t to) {
        std::vector<std::vector<double>> gs(k, std::vector<double>(grad ? w.size() : 0));
        std::vector<double> ls(k), ns(k);
        parallel(to - from, [&](unsigned th, size_t a, size_t b) {
            for (size_t i = from + a; i < from + b; i++) {
                const Point& p = points[i];
                if (p.held != held) continue;
                double s = 0;
                for (auto& f : p.row) s += f.second * (p.phase * w[size_t(f.first)] + (1 - p.phase) * w[size_t(E_COUNT + f.first)]);
                double q = 1 / (1 + exp(-s));
                q = std::min(std::max(q, 1e-6), 1 - 1e-6);
                ls[th] -= p.weight * (p.y * log(q) + (1 - p.y) * log(1 - q));
                ns[th] += p.weight;
                if (grad) for (auto& f : p.row) {
                    gs[th][size_t(f.first)] += p.weight * (q - p.y) * f.second * p.phase;
                    gs[th][size_t(E_COUNT + f.first)] += p.weight * (q - p.y) * f.second * (1 - p.phase);
                }
            }
        });
        double l = 0, n = 1e-9;
        for (unsigned i = 0; i < k; i++) { l += ls[i]; n += ns[i]; if (grad) for (size_t j = 0; j < w.size(); j++) (*grad)[j] += gs[i][j]; }
        if (grad) for (double& x : *grad) x /= n;
        return l / n;
    };
    if (!points.empty()) {
        for (size_t i = points.size() - 1; i; i--) std::swap(points[i], points[rng.next() % (i + 1)]);
        for (int e = 0; e < 14; e++)
            for (size_t i = 0; i < points.size(); i += 8192) {
                std::vector<double> g(prior.size());
                eval_loss(false, ev.w, &g, i, std::min(points.size(), i + 8192));
                ev.step(g, 0.012 * (1 - e / 14.0) + 0.0005);
            }
        printf("evaluation   held-out %.4f (before fitting %.4f); train %.4f\n", eval_loss(true, ev.w, nullptr, 0, points.size()),
               eval_loss(true, prior, nullptr, 0, points.size()), eval_loss(false, ev.w, nullptr, 0, points.size()));
        const char* n[5] = {"pawn", "knight", "bishop", "rook", "queen"};
        for (int t = 0; t < 5; t++) printf("  %s %.2f/%.2f", n[t], ev.w[size_t(E_MATERIAL + t)], ev.w[size_t(E_COUNT + E_MATERIAL + t)]);
        puts("");
    }

    // Halfway back to the starting values. The fit follows the training games' players too closely:
    // the average beat the fit in matches and predicted ladder results better (RESEARCH.md).
    for (size_t i = 0; i < prior.size(); i++) ev.w[i] = (ev.w[i] + prior[i]) / 2;
    if (!points.empty()) printf("halved       held-out %.4f\n", eval_loss(true, ev.w, nullptr, 0, points.size()));

    if (!keep.empty()) {
        std::ifstream in(keep);
        std::string s((std::istreambuf_iterator<char>(in)), {});
        std::vector<double> all;
        for (size_t i = s.find('{', s.find("FITTED")); i < s.size(); i++) {
            if (!strchr("-0123456789", s[i])) continue;
            size_t used;
            all.push_back(std::stod(s.substr(i, 24), &used));
            i += used;
        }
        if (all.size() < prior.size()) { std::cerr << "cannot read " << keep << "\n"; return 1; }
        std::copy(all.end() - long(prior.size()), all.end(), ev.w.begin());
    }

    // Strong bots pick the likeliest move more often than the mixed players of the training games.
    // Of 1, 1.25, 1.5 and 2, the middle two predicted held-out ladder games best (RESEARCH.md).
    // Since ladder games are in the fit it is too much after the opening: see BeliefParams::calm in belief.h.
    for (double& x : mv.w) x *= 1.35;

    std::ofstream out(argv[1]);
    out << "// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.\n"
           "// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.\n"
           "// Written by tools/fit.cpp. Do not edit by hand.\n#pragma once\n#include \"model.h\"\n\nnamespace fog {\n\n";
    auto put = [&](const std::vector<double>& w, size_t a, size_t b) {
        char s[32];
        for (size_t i = a; i < b; i++) { snprintf(s, sizeof s, "%.4gf,", w[i]); std::string x = s; if (x.find_first_of(".en") == std::string::npos) x.insert(x.size() - 2, "."); out << x << ((i - a) % 16 == 15 ? "\n" : " "); }
    };
    out << "const Weights FITTED = {{\n"; put(mv.w, 0, M_COUNT);
    out << "}, {{\n"; put(ev.w, 0, E_COUNT);
    out << "}, {\n"; put(ev.w, E_COUNT, 2 * E_COUNT);
    out << "}}};\n\n}  // namespace fog\n";
}
