// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// How the first network loses rounds to the second. Usage:
//   losses NET FOE GEARS ROUNDS [LOW HIGH]
// GEARS has two builds a line, as in matchups.cpp. LOW and HIGH bound how much better
// the first network's build is rated (default -1 to 4: rounds it should not lose).
// Prints how often it loses, how many of those on time and by how much, and where both stood.
#include "common.h"

int main(int argc, char** argv) {
  Net me, foe; if (argc < 5 || !me.load(argv[1]) || !foe.load(argv[2])) return 1;
  const int n = std::atoi(argv[4]) / 4; const double low = argc > 5 ? std::atof(argv[5]) : -1, high = argc > 6 ? std::atof(argv[6]) : 4;
  std::ifstream in(argv[3]); std::string a, b; std::vector<std::array<Gear, 2>> gears;
  while (in >> a >> b) {
    Gear x = parse_gear(a), y = parse_gear(b);
    for (int k = 0; k < 2; k++, std::swap(x, y)) { double d = rate_gear(x) - rate_gear(y); if (d >= low && d < high) gears.push_back({x, y}); }
  }
  if (gears.empty()) return 1;
  struct Sum { double lost = 0, drawn = 0, timed = 0, margin = 0, ticks = 0, wall[2] = {0, 0}, behind = 0, behind_free = 0, strikes = 0; } sum[4];
  parallel(4, [&](int th) {
    Rng r(th * 101 + 5); Sum& z = sum[th];
    for (int k = 0; k < n; k++) {
      auto& g = gears[r() % gears.size()]; const int s = r() % 2, o = 1 - s; Sim w; Seat q[2];
      w.f[s].init(make_build(g[0])); w.f[o].init(make_build(g[1])); q[0].obs.new_match(); q[1].obs.new_match();
      double sh = 2 * uni(r) - 1; w.start(4 + sh, 8 + sh); double wall[2] = {0, 0}, behind = 0, free = 0, strikes = 0;
      while (!w.done) {
        int input[2] = {0, 0}; const bool late = w.f[s].dealt < w.f[o].dealt;
        if (q[s].see(w, s)) { input[s] = q[s].choose(me, r); if (late) { free++; strikes += input[s] >= A_ATTACK0; } }
        if (q[o].see(w, o)) input[o] = q[o].choose(foe, r);
        behind += late;
        for (int i = 0; i < 2; i++) { double x = w.f[i].x, y = w.f[1 - i].x; wall[i != s] += (y > x ? x : Sim::W - x) < 1; }
        w.step(input[0], input[1]);
      }
      if (w.winner == s) continue;
      z.drawn += w.winner < 0; z.lost++; z.ticks += w.tick; z.behind += behind; z.behind_free += free; z.strikes += strikes;
      if (w.f[s].hp > 0 && w.f[o].hp > 0) { z.timed++; z.margin += w.f[o].dealt - w.f[s].dealt; }
      for (int i = 0; i < 2; i++) z.wall[i] += wall[i];
    }
  });
  Sum t; for (Sum& z : sum) { t.lost += z.lost; t.drawn += z.drawn; t.timed += z.timed; t.margin += z.margin; t.ticks += z.ticks; t.behind += z.behind; t.behind_free += z.behind_free; t.strikes += z.strikes; for (int i = 0; i < 2; i++) t.wall[i] += z.wall[i]; }
  const double L = std::max(1.0, t.lost), T = std::max(1.0, t.ticks);
  std::printf("lost or drew %.1f%% of %d rounds (drew %.1f%%)\n", 100 * t.lost / (4 * n), 4 * n, 100 * t.drawn / (4 * n));
  std::printf("  on time %.0f%% of them, behind by %.0f HP on average\n", 100 * t.timed / L, t.margin / std::max(1.0, t.timed));
  std::printf("  behind on damage in %.0f%% of their ticks, striking on %.1f%% of the free ones\n", 100 * t.behind / T, 100 * t.strikes / std::max(1.0, t.behind_free));
  std::printf("  our back within 1.0 of the wall %.0f%% of the time, theirs %.0f%%\n", 100 * t.wall[0] / T, 100 * t.wall[1] / T);
}
