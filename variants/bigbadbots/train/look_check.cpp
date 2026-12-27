// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Does the look-ahead rebuild the fight from the views? Plays random builds with
// a network that often acts at random, and compares, tick by tick: the rebuilt
// simulator with the real one (also after playing both on for some ticks), the
// opponent's view as the bot imagines it with the real one, and the opponent's
// input with the ones the bot thinks possible. Usage: look_check NET ROUNDS
// Prints the ticks compared and the number of differences of each kind.
#include "common.h"

int main(int argc, char** argv) {
  Net n; if (argc < 3 || !n.load(argv[1])) return 1;
  Rng r(4); long ticks = 0, state = 0, future = 0, view = 0, guess = 0, choices = 0;
  for (int k = 0; k < std::atoi(argv[2]); k++) {
    Gear g[2]; random_gear(r, g); const int me = k % 2, op = 1 - me; Sim s; Seat q[2]; Look z; z.foes = {n};
    for (int i = 0; i < 2; i++) { s.f[i].init(make_build(g[i])); q[i].obs.new_match(); }
    z.new_match(); z.build[0] = make_build(g[me]); z.build[1] = make_build(g[op]); z.built = true;
    double sh = 2 * uni(r) - 1; s.start(4 + sh, 8 + sh); int did = -1;
    while (!s.done) {
      int in[2] = {0, 0}; const int sent = q[me].obs.mine; const bool mine = q[me].see(s, me), theirs = q[op].see(s, op);
      View v; s.view(me, v);
      if (z.asked) {  // could the true input have led here, for all the bot knows?
        const int saw = did; z.see(v, q[me].obs, sent); choices++;
        guess += (z.his.did[0] >= 0) && (std::min(saw, (int)A_ATTACK0) != std::min(z.took, (int)A_ATTACK0)) && !z.could[saw];
      } else z.see(v, q[me].obs, sent);
      if (theirs) { Observer a = z.his, b = q[op].obs; float x[Observer::N], y[Observer::N]; a.mine = b.mine = 0; a.write(x); b.write(y);
        for (int i = 0; i < Observer::N; i++) if (std::fabs(x[i] - y[i]) > 1e-3) { view++; break; } }
      if (v.side[1].action != MASKED) {
        ticks++; Sim a = z.before, b = s;
        auto differ = [&] { for (int i = 0; i < 2; i++) { const Fighter &F = a.f[i], &G = b.f[i == 0 ? me : op];
          if (std::fabs(F.x - G.x) > 1e-6 || std::fabs(F.hp - G.hp) > 1e-6 || std::fabs(F.st - G.st) > 1e-6 || F.queued() != G.queued() || F.q_a != G.q_a || F.q_s != G.q_s || F.charges != G.charges || F.special_used != G.special_used) return true; }
          return a.done != b.done; };
        if (differ()) state++;
        else { Rng w(k * 1000 + s.tick); for (int t = 0; t < 12 && !b.done; t++) { int x = w() % N_ACTIONS, y = w() % N_ACTIONS; if (uni(w) < 0.6) x = y = A_IN; int c[2]; c[me] = x; c[op] = y; a.step(x, y); b.step(c[0], c[1]); if (differ()) { future++; break; } } }
      }
      if (mine) in[me] = q[me].choose(n, r, 0.3);
      if (theirs) { in[op] = q[op].choose(n, r, 0.3); did = in[op]; }
      s.step(in[0], in[1]);
    }
  }
  std::printf("%ld ticks: state %ld, after playing on %ld, opponent's view %ld; %ld choices: %ld misread\n", ticks, state, future, view, choices, guess);
}
