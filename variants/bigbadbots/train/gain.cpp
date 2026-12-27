// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// What the look-ahead is worth, decision by decision. Usage:
//   gain NET GEARS SECONDS PLAYOUTS SEED SETTINGS FOE.bin [FOE.bin ...] -- MODEL.bin [MODEL.bin ...]
// SETTINGS is "samples,depth,heat;samples,depth,heat;..." and GEARS has two builds a line, as in
// matchups.cpp. At one decision in twenty every input is played on to the end of the round
// PLAYOUTS times, NET against the foe, both without look-ahead. Prints, for each setting, how
// much more often its mix of inputs wins than NET's own mix, and the difference to the first
// setting; then the same against each foe. The look-ahead imagines the opponent with the MODEL files, less the foe itself.
// Matches need thousands of rounds to show what this shows in minutes. The best of several
// settings is often luck: try it again with another SEED.
#include <chrono>
#include <mutex>

#include "common.h"

struct Setting { std::string name; int samples, depth; double heat; };
struct Named { std::string path; Net net; };

// Chances of winning from here for each legal input, from ``n`` playouts with shared luck.
static void playouts(const Sim& s, const Seat q[2], int me, bool foe_moves, const Net& net, const Net& foe, int n, Rng& r, double* won) {
  std::fill(won, won + N_ACTIONS, 0.0);
  for (int k = 0; k < n; k++) {
    const uint64_t seed = r();
    for (int a = 0; a < N_ACTIONS; a++) {
      if (!q[me].ok[a]) continue;
      Rng z(seed); Sim t = s; Seat x[2] = {q[0], q[1]}; int in[2] = {0, 0};
      if (foe_moves) in[1 - me] = x[1 - me].choose(foe, z);
      in[me] = x[me].obs.mine = a; t.step(in[0], in[1]);
      while (!t.done) {
        in[0] = in[1] = 0;
        for (int i = 0; i < 2; i++) if (x[i].see(t, i)) in[i] = x[i].choose(i == me ? net : foe, z);
        t.step(in[0], in[1]);
      }
      won[a] += (t.winner < 0 ? 0.5 : t.winner == me) / n;
    }
  }
}

int main(int argc, char** argv) {
  Net net; if (argc < 10 || !net.load(argv[1])) return 1;
  std::ifstream in(argv[2]); std::string a, b; std::vector<std::array<Gear, 2>> gears;
  while (in >> a >> b) { Gear x = parse_gear(a), y = parse_gear(b); if (std::fabs(rate_gear(x) - rate_gear(y)) < 3) gears.push_back({x, y}); }
  const double seconds = std::atof(argv[3]); const int n = std::atoi(argv[4]), seed0 = std::atoi(argv[5]);
  std::vector<Setting> sets; std::stringstream list(argv[6]);
  for (std::string t; std::getline(list, t, ';');) { Setting x; x.name = t; if (std::sscanf(t.c_str(), "%d,%d,%lf", &x.samples, &x.depth, &x.heat) == 3) sets.push_back(x); }
  std::vector<Named> foes, model; bool rest = false;
  for (int i = 7; i < argc; i++) {
    if (std::string(argv[i]) == "--") { rest = true; continue; }
    Named x; x.path = argv[i]; if (!x.net.load(argv[i])) { std::printf("cannot load %s\n", argv[i]); return 1; }
    (rest ? model : foes).push_back(x);
  }
  if (gears.empty() || sets.empty() || foes.empty() || model.empty()) return 1;
  std::vector<std::vector<double>> gain(sets.size()); std::vector<size_t> whom; std::mutex lock;
  const auto t0 = std::chrono::steady_clock::now();
  auto over = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > seconds; };
  parallel(4, [&](int th) {
    Rng r(seed0 * 1000 + th);
    while (!over()) {
      const size_t who = r() % foes.size(); const Named& foe = foes[who]; auto g = gears[r() % gears.size()]; if (r() % 2) std::swap(g[0], g[1]);
      const int me = r() % 2; Sim s; Seat q[2]; Look z;
      for (const Named& m : model) if (m.path != foe.path) z.foes.push_back(m.net);
      z.new_match(); z.build[0] = make_build(g[0]); z.build[1] = make_build(g[1]); z.built = true;
      s.f[me].init(z.build[0]); s.f[1 - me].init(z.build[1]); q[0].obs.new_match(); q[1].obs.new_match();
      const double sh = 2 * uni(r) - 1; s.start(4 + sh, 8 + sh);
      while (!s.done && !over()) {
        int input[2] = {0, 0}; const int sent = q[me].obs.mine;
        const bool theirs = q[1 - me].see(s, 1 - me), mine = q[me].see(s, me);
        View v; s.view(me, v); z.see(v, q[me].obs, sent);
        const Seat now[2] = {q[0], q[1]};
        if (theirs) input[1 - me] = q[1 - me].choose(foe.net, r);
        if (mine) {
          input[me] = q[me].choose(net, r);
          const float* p = q[me].p;
          if (*std::max_element(p, p + N_ACTIONS) < 0.95 && uni(r) < 0.05) {
            double won[N_ACTIONS], plain = 0; playouts(s, now, me, theirs, net, foe.net, n, r, won);
            for (int i = 0; i < N_ACTIONS; i++) if (now[me].ok[i]) plain += p[i] * won[i];
            std::vector<double> got; const uint64_t seed = r();
            for (const Setting& x : sets) {
              Look y = z; y.samples = x.samples; y.depth = x.depth; y.heat = x.heat;
              float m[N_ACTIONS]; std::copy(p, p + N_ACTIONS, m); Rng luck(seed); double t = 0;
              if (!y.choose(net, q[me].obs, now[me].ok, m, 1e9, luck)) break;
              for (int i = 0; i < N_ACTIONS; i++) if (now[me].ok[i]) t += m[i] * won[i];
              got.push_back(100 * (t - plain));
            }
            if (got.size() == sets.size()) { std::lock_guard<std::mutex> l(lock); for (size_t i = 0; i < got.size(); i++) gain[i].push_back(got[i]); whom.push_back(who); }
          }
        }
        s.step(input[0], input[1]);
      }
    }
  });
  const size_t N = whom.size(); if (!N) return 1;
  std::printf("%zu decisions; points of round-winning chance gained at each\n", N);
  // Mean and standard error over the decisions against one foe, or all (-1).
  auto show = [&](size_t i, bool less_first, int foe) {
    double m = 0, sq = 0, n = 0;
    for (size_t k = 0; k < N; k++) if (foe < 0 || whom[k] == (size_t)foe) { const double x = gain[i][k] - (less_first ? gain[0][k] : 0); m += x; sq += x * x; n++; }
    m /= std::max(1.0, n); std::printf("%+.2f +- %.2f  ", m, std::sqrt(std::max(0.0, sq / std::max(1.0, n) - m * m) / std::max(1.0, n)));
  };
  for (size_t i = 0; i < sets.size(); i++) { std::printf("%-14s ", sets[i].name.c_str()); show(i, false, -1); if (i) { std::printf("  to the first "); show(i, true, -1); } std::puts(""); }
  for (size_t f = 0; f < foes.size(); f++) {
    std::printf("%-40s ", foes[f].path.substr(foes[f].path.size() > 40 ? foes[f].path.size() - 40 : 0).c_str());
    show(0, false, (int)f); for (size_t i = 1; i < sets.size(); i++) { std::printf("  to the first "); show(i, true, (int)f); } std::puts("");
  }
}
