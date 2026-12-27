// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Look-ahead over the policy. For every input I could send now, the fight is
// played on for some ticks many times, both sides drawing from a policy, and
// the position reached is scored by the value network. The policy's
// probabilities are then tilted towards the inputs that scored better: both
// sides choose at once and wind-ups are hidden, so the answer stays a mix.
//
// The opponent is a mix of policies (``foes``): copies of recorded bots and
// trained ones. Each is weighed by how well it explains the opponent's choices
// so far, so the look-ahead learns whom it is fighting.
//
// It knows only what the server shows. While the opponent's move is hidden, the
// move is drawn from what its policy would have started, leaving out moves that
// would have shown by now.
#pragma once
#include "common.h"

struct Searcher {
  const Net* me = nullptr; std::vector<const Net*> foes;
  int samples = 16, depth = 12; double heat = 0.08, floor = 0.004, trust = 0.5;
  Seat model;            // the opponent's side as it sees the fight
  Fighter start;         // the opponent just before its hidden move
  std::vector<std::array<float, N_ACTIONS>> guess; std::vector<double> fit;  // per foe: its choice now, log weight
  int hidden = 0; bool have = false, asked = false;
  long looked = 0;

  void new_match() { model.obs.new_match(); have = false; fit.assign(foes.size(), 0.0); guess.resize(foes.size()); }
  int draw_foe(Rng& r) const {
    double top = *std::max_element(fit.begin(), fit.end()), t = 0; for (double f : fit) t += std::exp(f - top);
    double u = uni(r) * t; size_t i = 0;
    while (i + 1 < fit.size() && (u -= std::exp(fit[i] - top)) > 0) i++;
    return (int)i;
  }

  // Call once per tick, before both inputs, on the true state (only its visible part is used).
  void watch(const Sim& s, int seat) {
    const Fighter& F = s.f[1 - seat];
    if (s.tick == 0) have = false;
    if (F.masked()) { hidden++; return; }
    hidden = 0;
  }
  // The opponent is free now: what would each policy do, and from which state?
  void note(const Sim& s, int seat) {
    const int o = 1 - seat;
    asked = model.see(s, o);
    if (!asked) return;
    model.obs.write(model.x); Net::Act c;
    for (size_t i = 0; i < foes.size(); i++) { foes[i]->forward(model.x, c); Net::softmax(c.out, model.ok, guess[i].data()); }
    start = s.f[o]; have = true;
  }
  // After the tick: what the opponent visibly did (any attack: A_ATTACK0).
  void saw(int input) {
    model.obs.mine = input;
    if (!asked) return;
    for (size_t i = 0; i < foes.size(); i++) {
      double p = 0; if (input < A_ATTACK0) p = guess[i][input]; else for (int a = A_ATTACK0; a < N_ACTIONS; a++) p += guess[i][a];
      fit[i] += trust * std::log(0.98 * p + 0.004);
    }
    double top = *std::max_element(fit.begin(), fit.end());
    for (double& f : fit) f = std::max(f - top, -8.0);  // never so sure that it cannot change its mind
  }

  bool draw_hidden(Sim& w, int o, const float* guess, Rng& r) const {
    double p[N_ACTIONS] = {}, t = 0; Fighter got[N_ACTIONS];
    for (int a = A_ATTACK0; a < N_ACTIONS; a++) {
      int m = a == A_SPECIAL ? start.b.special : a - A_ATTACK0;
      if (start.st < COST[m] || (a == A_SPECIAL && start.special_used)) continue;
      Fighter F = start; F.begin(m, F.now + 1 > 0 ? w.tick - hidden : 0);
      bool ok = F.masked();
      for (int k = 1; k < hidden && ok; k++) { F.advance(); ok = F.masked(); }
      if (!ok) continue;
      F.x = w.f[o].x; F.hp = w.f[o].hp; F.dealt = w.f[o].dealt; F.now = w.f[o].now; F.venom_left = w.f[o].venom_left;
      F.last_daze = w.f[o].last_daze; F.crash_at = w.f[o].crash_at;
      got[a] = F; p[a] = guess[a] + 1e-3; t += p[a];
    }
    if (t <= 0) return false;
    double u = uni(r) * t;
    for (int a = A_ATTACK0; a < N_ACTIONS; a++) if (p[a] > 0 && (u -= p[a]) <= 0) { w.f[o] = got[a]; return true; }
    return false;
  }

  // Tilts ``q.p`` (already computed by q.choose or here) and returns the input drawn.
  int choose(const Sim& s, int seat, Seat& q, Rng& r) {
    const int o = 1 - seat;
    q.choose(*me, r);
    float base[N_ACTIONS]; std::copy(q.p, q.p + N_ACTIONS, base);
    double sum[N_ACTIONS] = {}; int n = 0;
    const bool veiled = s.f[o].masked();
    if (veiled && !have) return q.obs.mine;
    looked++;
    for (int k = 0; k < samples; k++) {
      const int who = draw_foe(r); const float* g = guess[who].data(); const Net& foe = *foes[who];
      Sim w = s; if (veiled && !draw_hidden(w, o, g, r)) break;
      const uint64_t seed = r(); n++;
      int first = A_IDLE;
      if (asked) { double u = uni(r); for (int i = 0; i < N_ACTIONS; i++) if (g[i] > 0) { first = i; u -= g[i]; if (u < 0) break; } }
      for (int a = 0; a < N_ACTIONS; a++) {
        if (!q.ok[a]) continue;
        Sim v = w; Seat mine = q, his = model; Rng z(seed ^ 0x9E37); mine.obs.mine = a; his.obs.mine = first;
        int in[2]; in[seat] = a; in[o] = first; v.step(in[0], in[1]);
        for (int t = 1; t < depth && !v.done; t++) {
          in[0] = in[1] = A_IDLE;
          if (mine.see(v, seat)) in[seat] = mine.choose(*me, z);
          if (his.see(v, o)) in[o] = his.choose(foe, z);
          v.step(in[0], in[1]);
        }
        double y;
        if (v.done) y = v.winner < 0 ? -0.3 : v.winner == seat ? 1 : -1;
        else {
          Net::Act c; float x[Observer::N];
          mine.see(v, seat); mine.obs.write(x); me->forward(x, c); y = c.out[N_ACTIONS];
          his.see(v, o); his.obs.write(x); me->forward(x, c); y = (y - c.out[N_ACTIONS]) / 2;
        }
        sum[a] += y;
      }
    }
    if (!n) return q.obs.mine;
    double top = -9, t = 0, p[N_ACTIONS] = {};
    for (int a = 0; a < N_ACTIONS; a++) if (q.ok[a]) top = std::max(top, sum[a] / n);
    for (int a = 0; a < N_ACTIONS; a++) if (q.ok[a]) { p[a] = std::max<double>(base[a], floor) * std::exp((sum[a] / n - top) / heat); t += p[a]; }
    double u = uni(r) * t; int a = q.obs.mine;
    for (int i = 0; i < N_ACTIONS; i++) if (p[i] > 0) { a = i; u -= p[i]; if (u < 0) break; }
    q.obs.mine = a;
    return a;
  }
};
