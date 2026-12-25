// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Matches between networks on evenly rated random builds, each pair of builds played from
// both sides:  versus PAIRS SHARP A.bin B.bin [C.bin ...]   (A against each other)
// SHARP multiplies A's logits: 1 is the policy as trained, more is less random.
#include "common.h"
int main(int argc, char** argv) {
  int pairs = std::atoi(argv[1]); float sharp = std::atof(argv[2]); std::vector<Net> n(argc - 3);
  for (int i = 3; i < argc; i++) if (!n[i - 3].load(argv[i])) { std::printf("cannot load %s\n", argv[i]); return 1; }
  double all = 0;
  for (size_t j = 1; j < n.size(); j++) {
    std::vector<Tally> t(4); std::vector<double> sq(4);
    parallel(4, [&](int th) {
      Rng r(1000 * th + 17);
      for (int k = 0; k < pairs / 4; k++) {
        Gear g[2]; even_gear(r, g, 2.5); double pm = 0;
        for (int side = 0; side < 2; side++) {
          Tally q = play(n[0], n[j], g, r, 0, sharp); std::swap(g[0], g[1]);
          t[th].match += q.match; t[th].rounds += q.rounds; t[th].played += q.played; t[th].hp += q.hp; pm += q.match / 2;
        }
        sq[th] += pm * pm;
      }
    });
    Tally s; double z = 0; for (int i = 0; i < 4; i++) { s.match += t[i].match; s.rounds += t[i].rounds; s.played += t[i].played; s.hp += t[i].hp; z += sq[i]; }
    int P = pairs / 4 * 4; double m = s.match / (2 * P); all += m;
    std::printf("%-60s matches %.3f +- %.3f  rounds %.3f  hp %+.2f\n", argv[j + 3], m, std::sqrt(std::max(0.0, z / P - m * m) / P), s.rounds / s.played, s.hp / s.played);
  }
  std::printf("mean %.3f\n", all / (n.size() - 1));
}
