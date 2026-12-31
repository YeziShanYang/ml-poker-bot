// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// The fitted fight engine (bot/b3/engine.py) in C++, for training. The rules
// and their evidence are documented there; train/check.py replays recorded
// rounds through both and requires the same frames.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

#include "observe.h"

struct Build {
  int body = 0, special = LANCE;
  double attr[6] = {50, 50, 50, 50, 50, 50};  // health power speed reach guard stamina
  double regen_mult = 0, block_chip = 0;
  int recovery = 0;
};

struct Fighter {
  Build b;
  double max_hp, max_st, regen;
  double x, hp, st, dealt;
  int action, phase, move;           // the row just played
  int q_action, q_s, q_a, q_r;       // rows queued: startup, active, recovery (or stun)
  bool special_used, blocking, first_active;
  double move_repeat;
  int last_attack, repeats, charges, buff_until, crash_at, venom_left, last_daze, now;
  // What the opponent is shown while a move of mine is hidden.
  double snap_st; bool snap_used; int snap_last, snap_rep, snap_charges, snap_buff;

  void init(const Build& bb) {
    b = bb;
    max_hp = 130.0 + 1.2 * b.attr[0];
    max_st = 60.0 + 0.8 * b.attr[5];
    regen = max_st / 100.0 * (1.0 + b.regen_mult);
  }
  void reset(double x0) {
    x = x0; hp = max_hp; st = max_st; dealt = 0;
    action = -1; phase = P_NONE; move = -1;
    q_action = -1; q_s = q_a = q_r = 0;
    special_used = blocking = first_active = false;
    move_repeat = 1; last_attack = -1; repeats = 0; charges = 0; buff_until = -1; crash_at = -1;
    venom_left = 0; last_daze = -100000; now = -1;
    snap();
  }
  int queued() const { return q_s + q_a + q_r; }
  bool free() const { return queued() == 0; }
  bool buffed(int t) const { return t < buff_until; }
  double live(int k, int t) const {
    double v = b.attr[k];
    if (buffed(t)) {
      if (b.special == OVERDRIVE && k >= 1 && k <= 4) v += 25;
      if (b.special == STONE_SKIN && k == 4) v += 40;
    }
    return std::min(100.0, v);
  }
  double strike_range(int t) const { return 1.3 + 0.007 * live(3, t); }
  double rate(int t) const {
    if (b.special == STONE_SKIN && buffed(t)) return 0;
    return 0.1 + 0.004 * live(2, t);
  }
  int rec(int m, int t) const {
    int r = recovery_rows(m, (int)b.attr[2], b.recovery);
    if (FIXED_REC[m] < 0 && b.special == OVERDRIVE && buffed(t)) r = std::max(1, r - 1);
    return r;
  }
  void snap() {
    snap_st = st; snap_used = special_used; snap_last = last_attack; snap_rep = repeats;
    snap_charges = charges; snap_buff = std::max(0, buff_until - now - 1);
  }
  int next_phase() const {
    if (free()) return P_NONE;
    if (q_action == HITSTUN) return P_HITSTUN;
    if (q_action == DAZED) return P_DAZED;
    return q_s ? P_STARTUP : q_a ? P_ACTIVE : P_RECOVERY;
  }
  bool masked() const {
    int p = next_phase();
    if (p == P_STARTUP) return true;
    return p == P_ACTIVE && q_action == move && !(phase == P_ACTIVE && action == q_action);
  }
  void pop() {
    phase = next_phase(); action = q_action;
    if (q_s) q_s--; else if (q_a) q_a--; else q_r--;
  }
  void begin(int m, int t) {
    snap();
    st -= COST[m];
    if (m <= QUAKE) { repeats = last_attack == m ? repeats + 1 : 0; last_attack = m; }
    move_repeat = m <= THROW ? 1.0 - 0.15 * std::min(repeats, 3) : 1.0;
    if (m > THROW) special_used = true;
    int su = STARTUP[m];
    if (m <= UPPERCUT && charges > 0) { su = 1; charges--; }
    move = m; q_action = m; q_s = su; q_a = ACTIVE[m]; q_r = rec(m, t);
    pop();
    first_active = phase == P_ACTIVE;
  }
  void advance() {
    bool was = phase == P_ACTIVE && action == move;
    pop();
    first_active = phase == P_ACTIVE && !was && action == move;
  }
  void stun(int rows) {
    action = HITSTUN; phase = P_HITSTUN; move = -1; first_active = false;
    q_action = HITSTUN; q_s = q_a = 0; q_r = rows - 1;
  }
};

struct Sim {
  Fighter f[2];
  int lead = 0;  // which of them has the platform's seat 0, whose step, dash or blink comes first
  int tick = 0, winner = -1;  // winner -1: drawn or still going
  bool done = true;
  static constexpr double W = 12.0, SEP = 1.15;
  static constexpr int TICKS = 600;

  void start(double a, double b) {
    f[0].reset(a); f[1].reset(b);
    tick = 0; done = false; winner = -1;
  }
  static void separate(double* x) {
    if (std::fabs(x[1] - x[0]) < SEP - 1e-12) {
      double mid = (x[0] + x[1]) / 2; int sg = x[1] >= x[0] ? 1 : -1;
      x[0] = mid - sg * SEP / 2; x[1] = mid + sg * SEP / 2;
    }
    for (int q = 0; q < 2; q++) x[q] = std::min(W, std::max(0.0, x[q]));
    if (std::fabs(x[1] - x[0]) < SEP - 1e-9)
      for (int q = 0; q < 2; q++) {
        int o = 1 - q;
        if (x[q] == 0.0 || x[q] == W) x[o] = x[q] + (x[o] > x[q] ? 1 : -1) * SEP;
      }
  }

  void step(int in0, int in1) {
    const int in[2] = {in0, in1};
    const int t = tick;
    const int face[2] = {f[1].x > f[0].x ? 1 : -1, f[0].x > f[1].x ? 1 : -1};
    double dx[2] = {0, 0}, regen[2] = {0, 0};
    int started[2] = {-1, -1};
    for (int s = 0; s < 2; s++) {
      Fighter& F = f[s];
      F.now = t; F.blocking = false;
      if (F.free()) {
        F.action = -1; F.phase = P_NONE; F.first_active = false; F.move = -1;
        int m = -1;
        if (in[s] >= A_ATTACK0 && in[s] < A_SPECIAL) m = in[s] - A_ATTACK0;
        else if (in[s] == A_SPECIAL && !F.special_used) m = F.b.special;
        if (m >= 0 && F.st >= COST[m]) { F.begin(m, t); started[s] = m; }
        else if (in[s] == A_BLOCK) { F.blocking = true; F.st = std::max(0.0, F.st - 0.3); }
        else if (in[s] == A_IN || in[s] == A_OUT) {
          dx[s] = F.rate(t) * face[s] * (in[s] == A_IN ? 1 : -1);
          regen[s] = 0.5 * F.regen;
        } else regen[s] = F.regen;
      } else {
        F.advance();
        if (F.action == DAZED) F.st = std::min(F.max_st, F.st + 2.0 * F.regen);
      }
    }
    // In seat order: a dash from seat 0 covers the gap as it was before seat 1's step.
    double x[2] = {f[0].x, f[1].x};
    for (int k = 0; k < 2; k++) {
      const int s = lead ^ k;
      x[s] += dx[s];
      if (started[s] == DASH) {
        double gap = std::fabs(x[1 - s] - x[s]);
        x[s] += face[s] * std::max(0.0, std::min(3.0, gap - SEP));
      }
    }
    separate(x);
    for (int s : {lead, 1 - lead})
      if (f[s].action == BLINK && f[s].first_active) x[s] = x[1 - s] + (x[1 - s] > x[s] ? 1 : -1) * 1.0;
    for (int s = 0; s < 2; s++) {
      Fighter& F = f[s];
      if (!F.first_active) continue;
      if (F.action == BLINK) F.charges = 1;
      else if (F.action == FRENZY) F.charges = 3;
      else if (F.action == OVERDRIVE) { F.buff_until = t + 50; F.crash_at = t + 49; }
      else if (F.action == STONE_SKIN) F.buff_until = t + 40;
    }
    const double d = std::fabs(x[1] - x[0]);
    struct Out { bool on = false; int kind = 0; double dmg = 0; bool stun = false; int m = 0; } out[2];
    enum { HIT, BLOCKED, RETURNED, REFLECTED };
    for (int s = 0; s < 2; s++) {
      Fighter &A = f[s], &G = f[1 - s];
      if (!(A.first_active && A.action <= QUAKE)) continue;
      int m = A.action;
      double reach = m == THROW ? 1.30 : REACH[m] * A.strike_range(t);
      if (d > reach) continue;
      double raw = DAMAGE[m] * 2.3 * (1 + A.live(1, t) / 100.0) * A.move_repeat;
      double full = raw * (1 - G.live(4, t) / 350.0);
      Out& o = out[s]; o.on = true; o.m = m;
      bool strike = m != THROW;
      if (strike && G.action == COUNTER && G.phase == P_ACTIVE) { o.kind = RETURNED; o.dmg = raw; }
      else if (strike && G.action == BULWARK && G.phase == P_ACTIVE) { o.kind = REFLECTED; o.dmg = raw * 0.5; }
      else if (strike && G.blocking && G.st > 1e-9) { o.kind = BLOCKED; o.dmg = full * (0.40 + A.b.block_chip); }
      else { o.kind = HIT; o.dmg = full; o.stun = !(G.phase == P_ACTIVE || G.phase == P_RECOVERY || G.action == DAZED); }
    }
    bool drained[2] = {false, false};
    int stun[2] = {0, 0};
    double push[2] = {0, 0};
    for (int a = 0; a < 2; a++) {
      if (!out[a].on) continue;
      const Out& o = out[a]; int g = 1 - a;
      Fighter &A = f[a], &G = f[g];
      if (o.kind >= RETURNED) {
        A.hp -= o.dmg; G.dealt += o.dmg;
        if (o.kind == RETURNED) { A.st -= 4.0 * (1 - A.live(4, t) / 350.0); drained[a] = true; }
        continue;
      }
      G.hp -= o.dmg; A.dealt += o.dmg;
      double gf = 1 - G.live(4, t) / 350.0;
      int away = x[g] > x[a] ? 1 : -1;
      if (o.kind == BLOCKED) { G.st -= (o.m == KICK_LOW ? 16.0 : 8.0) * gf; push[g] += away * 0.15; }
      else {
        G.st -= 4.0 * gf; push[g] += away * PUSH[o.m];
        if (o.stun) stun[g] = std::max(stun[g], STUN[o.m]);
        if (o.m == VENOM) G.venom_left = 40;
      }
      drained[g] = true;
    }
    for (int s = 0; s < 2; s++) {
      if (stun[s]) f[s].stun(stun[s]);
      if (f[s].action == -1 && regen[s] > 0) f[s].st = std::min(f[s].max_st, f[s].st + regen[s]);
    }
    for (int s = 0; s < 2; s++) {
      Fighter& F = f[s];
      if (F.venom_left > 0) { F.hp -= 1; f[1 - s].dealt += 1; F.venom_left--; }
      if (F.crash_at == t) F.st -= 20;
      bool zero = F.st <= 1e-9;
      F.st = std::max(0.0, F.st);
      if (drained[s] && zero && t - F.last_daze >= 150) {
        F.last_daze = t;
        F.q_action = DAZED; F.q_s = F.q_a = 0; F.q_r = 14;
        F.st = std::min(F.max_st, 2.0 * F.regen);
      }
    }
    x[0] += push[0]; x[1] += push[1];
    separate(x);
    f[0].x = x[0]; f[1].x = x[1];
    tick = t + 1;
    bool dead0 = f[0].hp <= 1e-9, dead1 = f[1].hp <= 1e-9;
    if (dead0 || dead1) { done = true; winner = dead0 && dead1 ? -1 : dead0 ? 1 : 0; }
    else if (tick >= TICKS) {
      done = true;
      double a = f[0].dealt, b = f[1].dealt;
      winner = std::fabs(a - b) <= 1e-9 * std::max(a, b) ? -1 : a > b ? 0 : 1;
    }
  }

  // What seat ``s`` is shown.
  void view(int s, View& v) const {
    v.tick = tick;
    for (int i = 0; i < 2; i++) {
      const Fighter& F = f[i == 0 ? s : 1 - s];
      Side& o = v.side[i];
      o.x = F.x; o.hp = std::max(0.0, F.hp); o.max_hp = F.max_hp; o.max_st = F.max_st;
      o.range = F.strike_range(F.now); o.rate = F.rate(F.now);
      o.power = F.live(1, F.now); o.guard = F.live(4, F.now);
      o.speed = (int)F.b.attr[2]; o.special = F.b.special; o.rec = F.b.recovery;
      o.regen = F.regen; o.chip = F.b.block_chip;
      if (i == 1 && F.masked()) {
        o.st = F.snap_st; o.used = F.snap_used; o.last = F.snap_last; o.rep = F.snap_rep;
        o.charges = F.snap_charges; o.buff = F.snap_buff;
        o.action = MASKED; o.phase = P_STARTUP; o.left = 0;
      } else {
        o.st = F.st; o.used = F.special_used; o.last = F.last_attack; o.rep = F.repeats;
        o.charges = F.charges; o.buff = std::max(0, F.buff_until - F.now - 1);
        o.phase = F.next_phase(); o.action = F.free() ? -1 : F.q_action; o.left = F.queued();
      }
    }
  }
};
