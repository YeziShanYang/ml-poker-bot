// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Prints seat 0's network inputs on every view of two rounds whose inputs are
// read from stdin (see tests/test_native.py).
#include <cstdio>
#include "common.h"
int main() {
  Sim s; Seat q;
  for (int i = 0; i < 2; i++) {
    Build b; if (scanf("%d", &b.special) != 1) return 1;
    for (double& v : b.attr) if (scanf("%lf", &v) != 1) return 1;
    if (scanf("%lf %lf %d", &b.regen_mult, &b.block_chip, &b.recovery) != 3) return 1;
    s.f[i].init(b);
  }
  q.obs.new_match();
  for (int r = 0; r < 2; r++) {
    s.start(4, 8);
    for (int t = 0; t < 600; t++) {
      int a, b; if (scanf("%d %d", &a, &b) != 2) return 1;
      if (s.done) continue;
      bool free = q.see(s, 0); q.obs.write(q.x);
      printf("%d", free); for (float v : q.x) printf(" %.5f", v); printf("\n");
      if (free) q.obs.mine = a;
      s.step(a, b);
    }
  }
}
