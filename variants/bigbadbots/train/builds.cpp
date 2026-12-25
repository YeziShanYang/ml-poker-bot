// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Rounds between random builds with one network in both seats, for rating
// builds (train/fit_builds.py):  builds SECONDS SEED NET > rounds.txt
// Each line: body and parts of seat 0, of seat 1, and seat 0's score (0, 0.5, 1).
#include <chrono>
#include <string>
#include "common.h"
int main(int argc, char** argv) {
  double secs = std::atof(argv[1]); Net n; if (argc < 4 || !n.load(argv[3])) return 1;
  auto t0 = std::chrono::steady_clock::now(); std::vector<std::string> out(4);
  parallel(4, [&](int th) {
    Rng r(std::atoi(argv[2]) * 97 + th); char b[256];
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
      Gear g[2]; random_gear(r, g); Sim s; Seat q[2];
      for (int i = 0; i < 2; i++) { s.f[i].init(make_build(g[i])); q[i].obs.new_match(); }
      double sh = 2 * uni(r) - 1; s.start(4 + sh, 8 + sh);
      while (!s.done) { int in[2] = {0, 0}; for (int i = 0; i < 2; i++) if (q[i].see(s, i)) in[i] = q[i].choose(n, r); s.step(in[0], in[1]); }
      for (auto& e : g) { out[th] += std::to_string(e.body) + ":"; for (int k = 0; k < e.n; k++) out[th] += std::to_string(e.part[k]) + ","; out[th] += " "; }
      std::snprintf(b, sizeof b, "%g\n", s.winner < 0 ? 0.5 : s.winner == 0 ? 1.0 : 0.0); out[th] += b;
    }
  });
  for (auto& o : out) std::fputs(o.c_str(), stdout);
}
