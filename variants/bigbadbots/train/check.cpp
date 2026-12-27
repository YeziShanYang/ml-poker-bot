// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Steps the C++ engine with inputs read from stdin and prints its state after
// each tick (see tests/test_native.py).
#include <cstdio>
#include "../bot/native/sim.h"
int main() {
  Sim s; int n;
  while (true) {
    double a, b;
    for (int i = 0; i < 2; i++) {
      Build q;
      if (scanf("%d", &q.special) != 1) return 0;
      for (double& v : q.attr) if (scanf("%lf", &v) != 1) return 1;
      if (scanf("%lf %lf %d", &q.regen_mult, &q.block_chip, &q.recovery) != 3) return 1;
      s.f[i].init(q);
    }
    if (scanf("%lf %lf %d", &a, &b, &n) != 3) return 1;
    s.start(a, b);
    for (int t = 0; t < n; t++) {
      int i, j; if (scanf("%d %d", &i, &j) != 2) return 1;
      if (!s.done) s.step(i, j);
      printf("%.9f %.9f %.9f %.9f %.9f %.9f %d %d %d %d %d\n", s.f[0].x, s.f[1].x, s.f[0].hp, s.f[1].hp, s.f[0].st, s.f[1].st,
             s.f[0].queued(), s.f[1].queued(), s.f[0].action, s.f[1].action, s.done ? s.winner : -2);
    }
  }
}
