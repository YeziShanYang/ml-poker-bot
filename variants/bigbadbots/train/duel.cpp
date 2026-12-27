// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Whole rounds with two settings of the look-ahead's heat, A and B. Usage:
//   duel NET GEARS SECONDS SEED HEAT_A HEAT_B FOE.bin|- MODEL.bin [MODEL.bin ...]
// Against a foe, A and B each play it with the same builds, seat and start, and the foe does not
// look ahead. With "-" A plays B, the builds both ways. The look-ahead imagines the opponent with
// the MODEL files, less the foe itself; with "-", leave NET out of them or the result flatters
// the setting that trusts them more. About ten seconds a round and thread: gain.cpp first.
#include <chrono>
#include <mutex>

#include "common.h"

struct Player {
  const Net* net; bool looks; Look look; Seat seat;
  void start(const Net& n, bool ahead, double heat, const std::vector<Net>& models, const Gear& mine, const Gear& his) {
    net = &n; looks = ahead; look.foes = models; look.heat = heat; look.new_match();
    look.build[0] = make_build(mine); look.build[1] = make_build(his); look.built = true; seat.obs.new_match();
  }
  int act(const Sim& s, int i, Rng& r) {
    const int sent = seat.obs.mine; const bool free = seat.see(s, i);
    if (looks) { View v; s.view(i, v); look.see(v, seat.obs, sent); }
    if (!free) return A_IDLE;
    int a = seat.choose(*net, r);
    if (looks && look.choose(*net, seat.obs, seat.ok, seat.p, 1e9, r)) {
      double u = uni(r);
      for (int k = 0; k < N_ACTIONS; k++) if (seat.p[k] > 0) { a = k; if ((u -= seat.p[k]) < 0) break; }
      seat.obs.mine = a;
    }
    return a;
  }
};

int main(int argc, char** argv) {
  Net net, foe; if (argc < 9 || !net.load(argv[1])) return 1;
  const std::string name = argv[7]; const bool self = name == "-"; if (!self && !foe.load(argv[7])) return 1;
  std::ifstream in(argv[2]); std::string a, b; std::vector<std::array<Gear, 2>> gears;
  while (in >> a >> b) { Gear x = parse_gear(a), y = parse_gear(b); if (std::fabs(rate_gear(x) - rate_gear(y)) < 3) gears.push_back({x, y}); }
  std::vector<Net> models;
  for (int i = 8; i < argc; i++) if (name != argv[i]) { models.emplace_back(); if (!models.back().load(argv[i])) { std::printf("cannot load %s\n", argv[i]); return 1; } }
  if (gears.empty() || models.empty()) return 1;
  const double seconds = std::atof(argv[3]), heat[2] = {std::atof(argv[5]), std::atof(argv[6])};
  double won[2] = {0, 0}, sum = 0, sq = 0; long n = 0; std::mutex lock;
  const auto t0 = std::chrono::steady_clock::now();
  parallel(4, [&](int th) {
    Rng r(std::atoi(argv[4]) * 1000 + th);
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
      auto g = gears[r() % gears.size()]; if (r() % 2) std::swap(g[0], g[1]);
      const double sh = 2 * uni(r) - 1; const int side = r() % 2; double w[2];
      for (int k = 0; k < 2; k++) {  // against a foe: A's round, then B's. Itself: A in one seat, then the other.
        const int me = self ? side ^ k : side; Player p[2]; Sim s;
        for (int i = 0; i < 2; i++) {
          const Gear &mine = self ? g[i] : g[i != me], &his = self ? g[1 - i] : g[i == me];
          p[i].start(i == me || self ? net : foe, i == me || self, self ? heat[i != me] : heat[k], models, mine, his);
          s.f[i].init(make_build(mine));
        }
        s.start(4 + sh, 8 + sh);
        while (!s.done) { const int x = p[0].act(s, 0, r), y = p[1].act(s, 1, r); s.step(x, y); }
        w[k] = s.winner < 0 ? 0.5 : s.winner == me;
      }
      std::lock_guard<std::mutex> l(lock);
      const double d = self ? (w[0] + w[1]) / 2 : w[0] - w[1];
      n++; won[0] += w[0]; won[1] += w[1]; sum += d; sq += d * d;
    }
  });
  if (!n) return 1;
  const double m = sum / n, se = 100 * std::sqrt((sq / n - m * m) / n);
  if (self) std::printf("A wins %.1f%% +- %.1f of %ld rounds against B\n", 100 * m, se, 2 * n);
  else std::printf("%s: A %.1f%%, B %.1f%%, A - B %+.1f +- %.1f (%ld pairs)\n", argv[7], 100 * won[0] / n, 100 * won[1] / n, 100 * m, se, n);
}
