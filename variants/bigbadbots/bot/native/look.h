// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Look-ahead over the fight policy. For every input I could send now, the
// fight is played on for some ticks many times, both sides drawing from a
// policy, and the position reached is scored by the network's value output.
// The policy's mix is then tilted towards the inputs that scored better: both
// sides choose at once and wind-ups are hidden, so the answer stays a mix.
//
// The opponent is a mix of policies (``foes``): trained ones and copies of
// recorded bots. Each is weighed by how well it explains what the opponent has
// done so far, so the look-ahead learns whom it is fighting.
//
// Everything here comes from the views the server sends. The state of the
// simulator is rebuilt from the view; while the opponent's move is hidden, it is
// drawn from the moves its policies would have started and that would still be hidden.
#pragma once
#include <array>
#include <chrono>
#include <vector>

#include "net.h"
#include "sim.h"

using Rng = std::mt19937_64;
inline double uni(Rng& r) { return (r() >> 11) * 0x1.0p-53; }

struct Seat {
  Observer obs; bool ok[N_ACTIONS]; float x[Observer::N]; float p[N_ACTIONS]; Net::Act c;
  // Reads the view; true when there is a choice to make.
  bool see(const Sim& s, int seat) {
    View v; s.view(seat, v); obs.see(v);
    if (v.side[0].phase != P_NONE) { obs.mine = A_IDLE; return false; }
    for (int a = 0; a < N_ACTIONS; a++) ok[a] = obs.legal(a);
    return true;
  }
  int choose(const Net& n, Rng& r, double noise = 0, float sharp = 1) {
    obs.write(x); n.forward(x, c);
    if (sharp != 1) for (int i = 0; i < N_ACTIONS; i++) c.out[i] *= sharp;
    Net::softmax(c.out, ok, p);
    int a = -1;
    if (noise > 0 && uni(r) < noise) { do a = r() % N_ACTIONS; while (!ok[a]); }
    else { double u = uni(r); for (int i = 0; i < N_ACTIONS; i++) if (ok[i]) { a = i; u -= p[i]; if (u < 0) break; } }
    obs.mine = a;
    return a;
  }
};

struct Look {
  using Mix = std::array<float, N_ACTIONS>;
  std::vector<Net> foes;
  static constexpr int LEAST = 6;  // fewer looks than this say too little to act on
  int samples = 24, depth = 12; double heat = 0.07, trust = 0.5;
  Build build[2]; bool built = false;  // mine, the opponent's

  Observer his;                      // the fight as the opponent sees it
  std::vector<Mix> guess;            // per foe: its mix for the opponent's choice now
  std::vector<double> fit;           // per foe: log weight
  bool asked = false, have = false;  // the opponent chooses this tick; ``start`` is set
  Fighter start;                     // the opponent when it last had a choice
  int hidden = 0;                    // views its hidden move has shown
  Side shown;                        // me when I last had a choice: what the opponent sees of my wind-ups
  View last; Sim before; bool seen = false;
  int lead = 0;                      // 0: I have the platform's seat 0, which starts on the left
  bool could[N_ACTIONS] = {}; int took = -1;  // what it may have chosen last tick, and the likeliest

  void new_match() {
    his.new_match(); fit.assign(foes.size(), 0.0); guess.assign(foes.size(), Mix{});
    built = seen = have = asked = false; hidden = 0;
  }

  // One fighter of the simulator from its side of a view. ``played``: its row
  // before this view was already the active part of the same move.
  Fighter fighter(const View& v, const Observer& o, int i, bool played) const {
    const Side& s = v.side[i]; Fighter F; F.init(build[i]); F.reset(s.x);
    F.hp = s.hp; F.st = s.st; F.dealt = o.dealt[i]; F.now = v.tick - 1;
    F.special_used = s.used; F.last_attack = s.last; F.repeats = s.rep; F.charges = s.charges;
    if (s.buff > 0) { F.buff_until = v.tick + s.buff; if (s.special == OVERDRIVE) F.crash_at = F.buff_until - 1; }
    F.venom_left = o.venom[i]; F.last_daze = o.daze_at[i] < 0 ? -100000 : o.daze_at[i];
    if (s.phase == P_NONE || s.action == MASKED) return F;
    const int m = s.action, left = std::max(1, s.left);
    F.q_action = m; F.phase = s.phase; F.action = m;
    if (s.phase >= P_HITSTUN || m < 0 || m > FRENZY) { F.q_r = left; return F; }
    F.move = m; F.move_repeat = m <= THROW ? 1.0 - 0.15 * std::min(F.repeats, 3) : 1.0;
    if (s.phase == P_RECOVERY) { F.q_r = left; return F; }
    const int rec = std::min(left - 1, F.rec(m, v.tick));
    if (s.phase == P_ACTIVE) { F.q_r = rec; F.q_a = left - rec; F.phase = played ? P_ACTIVE : P_STARTUP; }
    else { F.q_r = rec; F.q_a = std::min(left - rec, ACTIVE[m]); F.q_s = left - F.q_r - F.q_a; F.phase = P_STARTUP; }
    return F;
  }
  Sim rebuild(const View& v, const Observer& o) const {
    Sim s; s.lead = lead; s.tick = v.tick; s.done = false; s.winner = -1;
    for (int i = 0; i < 2; i++) s.f[i] = fighter(v, o, i, i == 1 || (seen && last.side[i].phase == P_ACTIVE));
    return s;
  }

  // Call on every view after ``o`` (my observer) has seen it, with my input since the last one.
  void see(const View& v, const Observer& o, int input) {
    if (!built || foes.empty()) return;
    const bool fresh = !seen || v.tick != last.tick + 1;
    if (!seen) lead = v.side[0].x > v.side[1].x;
    if (!fresh && asked) learn(v, input);
    if (!fresh && have) unveil(v);
    if (fresh) { have = false; hidden = 0; }
    const Side &me = v.side[0], &op = v.side[1];
    hidden = op.action == MASKED ? hidden + 1 : 0;
    if (me.phase == P_NONE) shown = me;
    Sim now = rebuild(v, o);

    View w; w.tick = v.tick; w.left = v.left; w.right = v.right; w.side[0] = op; w.side[1] = me;
    const bool first = me.phase == P_ACTIVE && now.f[0].phase != P_ACTIVE && STARTUP[std::min(me.action, (int)FRENZY)] > 0;
    if (me.phase == P_STARTUP || first) {
      Side& s = w.side[1];
      s.st = shown.st; s.used = shown.used; s.last = shown.last; s.rep = shown.rep; s.charges = shown.charges;
      s.buff = std::max(0, shown.buff - 1); s.action = MASKED; s.phase = P_STARTUP; s.left = 0;
    }
    // Its wind-up was over, so to it no longer hidden, one view before it came out.
    if (!fresh && last.side[1].action == MASKED && (op.phase == P_ACTIVE || op.phase == P_RECOVERY)) his.my_hidden = false;
    his.see(w);
    asked = op.phase == P_NONE;
    if (asked) {
      float x[Observer::N]; bool ok[N_ACTIONS]; Net::Act c;
      his.write(x); for (int a = 0; a < N_ACTIONS; a++) ok[a] = his.legal(a);
      for (size_t i = 0; i < foes.size(); i++) { foes[i].forward(x, c); Net::softmax(c.out, ok, guess[i].data()); }
      start = now.f[1]; have = true;
    } else his.mine = A_IDLE;
    before = now; last = v; seen = true;
  }

  // What the opponent chose last tick: every input that leads to what is shown now.
  void learn(const View& v, int input) {
    const Side& op = v.side[1]; std::fill(could, could + N_ACTIONS, false);
    if (op.action == MASKED) std::fill(could + A_ATTACK0, could + N_ACTIONS, true);
    else if (op.phase == P_ACTIVE && op.action == build[1].special) could[A_SPECIAL] = true;
    else for (int a = 0; a < N_ACTIONS; a++) {
      if (a >= A_ATTACK0 && !(a == A_SPECIAL && STARTUP[build[1].special] == 0)) continue;  // these would be hidden now
      Sim s = before; int in[2] = {input, a}; s.step(in[0], in[1]);
      const Fighter& F = s.f[1];
      could[a] = std::fabs(F.x - op.x) < 0.004 && std::fabs(F.st - op.st) < 0.06 && std::fabs(std::max(0.0, F.hp) - op.hp) < 0.1;
    }
    double top = *std::max_element(fit.begin(), fit.end()), p[N_ACTIONS] = {}, all = 0;
    for (size_t i = 0; i < foes.size(); i++) {
      double q = 0, w = std::exp(fit[i] - top);
      for (int a = 0; a < N_ACTIONS; a++) if (could[a]) { q += guess[i][a]; p[a] += w * guess[i][a]; all += w * guess[i][a] + 1e-9; }
      if (std::any_of(could, could + N_ACTIONS, [](bool b) { return b; })) fit[i] += trust * std::log(0.98 * q + 0.004);
    }
    his.mine = took = all > 0 ? (int)(std::max_element(p, p + N_ACTIONS) - p) : A_IDLE;
    top = *std::max_element(fit.begin(), fit.end());
    for (double& f : fit) f = std::max(f - top, -8.0);  // never so sure that it cannot change its mind
  }

  // The opponent's hidden move just came out: which one it was says more.
  void unveil(const View& v) {
    const Side& op = v.side[1];
    if (last.side[1].action != MASKED || op.action == MASKED || op.last < 0) return;
    const int m = op.phase == P_ACTIVE || op.phase == P_RECOVERY ? op.action : op.last;
    if (m < 0 || m > FRENZY) return;
    for (size_t i = 0; i < foes.size(); i++) {
      double all = 1e-9; for (int a = A_ATTACK0; a < N_ACTIONS; a++) all += guess[i][a];
      fit[i] += trust * std::log(0.9 * guess[i][m <= THROW ? A_ATTACK0 + m : A_SPECIAL] / all + 0.02);
    }
  }

  int draw_foe(Rng& r) const {
    double top = *std::max_element(fit.begin(), fit.end()), t = 0;
    for (double f : fit) t += std::exp(f - top);
    double u = uni(r) * t; size_t i = 0;
    while (i + 1 < fit.size() && (u -= std::exp(fit[i] - top)) > 0) i++;
    return (int)i;
  }
  // Puts one move the opponent may be hiding into ``w``. False: none fits.
  bool draw_hidden(Sim& w, const Mix& g, Rng& r) const {
    double p[N_ACTIONS] = {}, t = 0; Fighter got[N_ACTIONS]; const Fighter now = w.f[1];
    for (int a = A_ATTACK0; a < N_ACTIONS; a++) {
      const int m = a == A_SPECIAL ? build[1].special : a - A_ATTACK0;
      if (start.st < COST[m] || (a == A_SPECIAL && start.special_used)) continue;
      Fighter F = start; F.begin(m, w.tick - hidden);
      bool ok = F.masked();
      for (int k = 1; k < hidden && ok; k++) { F.advance(); ok = F.masked(); }
      if (!ok) continue;
      F.x = now.x; F.hp = now.hp; F.dealt = now.dealt; F.now = now.now; F.venom_left = now.venom_left; F.last_daze = now.last_daze;
      got[a] = F; p[a] = g[a] + 1e-3; t += p[a];
    }
    if (t <= 0) return false;
    double u = uni(r) * t; int pick = -1;
    for (int a = A_ATTACK0; a < N_ACTIONS; a++) if (p[a] > 0) { pick = a; if ((u -= p[a]) <= 0) break; }
    w.f[1] = got[pick];
    return true;
  }

  // Tilts ``p``, the policy's mix for the view last seen, by up to ``samples``
  // looks ahead within ``ms``. Returns the looks made (0: too few in the time, and ``p`` is unchanged).
  int choose(const Net& net, const Observer& o, const bool* ok, float* p, double ms, Rng& r) const {
    if (!seen || foes.empty() || last.side[0].phase != P_NONE) return 0;
    const bool veiled = last.side[1].action == MASKED;
    if (veiled && !have) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    double sum[N_ACTIONS] = {}; int n = 0;
    for (; n < samples; n++) {
      if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > ms) break;
      const int who = draw_foe(r); const Mix& g = guess[who];
      Sim w = before; if (veiled && !draw_hidden(w, g, r)) return 0;
      int first = A_IDLE;
      if (asked) { double u = uni(r); for (int i = 0; i < N_ACTIONS; i++) if (g[i] > 0) { first = i; u -= g[i]; if (u < 0) break; } }
      const uint64_t seed = r();
      for (int a = 0; a < N_ACTIONS; a++) {
        if (!ok[a]) continue;
        Sim v = w; Seat mine, theirs; mine.obs = o; theirs.obs = his; mine.obs.mine = a;
        if (asked) theirs.obs.mine = first;
        Rng z(seed);  // the same luck for every input
        v.step(a, first);
        for (int t = 1; t < depth && !v.done; t++) {
          int in[2] = {A_IDLE, A_IDLE};
          if (mine.see(v, 0)) in[0] = mine.choose(net, z);
          if (theirs.see(v, 1)) in[1] = theirs.choose(foes[who], z);
          v.step(in[0], in[1]);
        }
        if (v.done) { sum[a] += v.winner < 0 ? -0.3 : v.winner == 0 ? 1 : -1; continue; }
        Net::Act c; float x[Observer::N]; double y;
        mine.see(v, 0); mine.obs.write(x); net.forward(x, c); y = c.out[N_ACTIONS];
        theirs.see(v, 1); theirs.obs.write(x); net.forward(x, c); sum[a] += (y - c.out[N_ACTIONS]) / 2;
      }
    }
    if (n < std::min(LEAST, samples)) return 0;
    double top = -1e9, t = 0, q[N_ACTIONS] = {};
    for (int a = 0; a < N_ACTIONS; a++) if (ok[a]) top = std::max(top, sum[a] / n);
    for (int a = 0; a < N_ACTIONS; a++) if (ok[a]) t += q[a] = p[a] * std::exp((sum[a] / n - top) / heat);
    if (!(t > 0) || !std::isfinite(t)) return 0;
    for (int a = 0; a < N_ACTIONS; a++) p[a] = (float)(q[a] / t);
    return n;
  }
};
