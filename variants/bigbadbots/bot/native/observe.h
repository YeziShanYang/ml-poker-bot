// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// What the fight policy sees. ``View`` is one fight state as the server shows
// it; ``Observer`` follows a match view by view, keeps what a single view does
// not hold (how long a hidden wind-up has lasted, what the opponent just did,
// its habits), and writes the network's inputs. Training (train/) and the bot
// (policy.cpp) both use this file, so the network plays on what it learned on.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>

enum { PUNCH, KICK_LOW, KICK_HIGH, UPPERCUT, THROW, LANCE, VENOM, DASH, QUAKE,
       BLINK, COUNTER, BULWARK, STONE_SKIN, OVERDRIVE, FRENZY, HITSTUN, DAZED, MASKED };
enum { P_NONE, P_STARTUP, P_ACTIVE, P_RECOVERY, P_HITSTUN, P_DAZED };
enum { A_IDLE, A_IN, A_OUT, A_BLOCK, A_ATTACK0, A_SPECIAL = 9, N_ACTIONS = 10 };

inline constexpr int STARTUP[15] = {2, 3, 5, 4, 3, 6, 3, 2, 8, 1, 0, 0, 0, 0, 0};
inline constexpr int ACTIVE[15] = {1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 10, 15, 1, 1, 1};
inline constexpr int REC22[15] = {2, 3, 5, 5, 4, 5, 3, 3, 7, 0, 0, 0, 0, 0, 0};
inline constexpr int FIXED_REC[15] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 0, 0, 0, 0};
inline constexpr double COST[15] = {5, 8, 14, 14, 10, 40, 40, 40, 40, 25, 40, 40, 40, 40, 40};
inline constexpr double DAMAGE[9] = {5, 6, 12, 13, 10, 12, 4, 10, 18};
inline constexpr double REACH[9] = {1.0, 1.12, 1.2, 0.95, 0, 2.0, 1.0, 1.0, 1.8};
inline constexpr double PUSH[9] = {0.15, 0.15, 0.4, 1.9, 0.15, 0.4, 0.4, 0.4, 0.4};
inline constexpr int STUN[9] = {2, 2, 3, 3, 2, 3, 3, 3, 3};

inline int recovery_rows(int m, int speed, int effect) {
  if (FIXED_REC[m] >= 0) return FIXED_REC[m];
  return std::max(1, REC22[m] + 1 - speed / 22 + effect);
}

struct Side {
  double x, hp, max_hp, st, max_st, range, rate, power, guard, regen, chip;
  int action, phase, left, used, last, rep, charges, buff, speed, special, rec;
};
struct View { int tick; Side side[2]; double left = 0, right = 12; };  // side[0] is the viewer; the walls

struct Observer {
  static constexpr int N = 196;
  View p;                       // the view before
  bool have = false;
  double dealt[2];              // this round: by me, by the opponent
  int windup;                   // views the opponent's hidden move has shown
  int daze_at[2], venom[2];
  int did[3];                   // the opponent's last three free choices (-1 none)
  int mine;                     // my last input
  int quiet;                    // ticks since anyone was hit
  // Habits over the match.
  double kinds[6], near_n, near[5], react_n, react[4];
  bool my_hidden;               // the opponent saw a hidden wind-up of mine in p

  void new_match() {
    have = false;
    std::fill(kinds, kinds + 6, 0.0); std::fill(near, near + 5, 0.0); std::fill(react, react + 4, 0.0);
    near_n = react_n = 0;
    new_round();
  }
  void new_round() {
    have = false; dealt[0] = dealt[1] = 0; windup = 0; quiet = 0; mine = 0; my_hidden = false;
    daze_at[0] = daze_at[1] = -1000; venom[0] = venom[1] = 0;
    did[0] = did[1] = did[2] = -1;
  }

  // Call on every view, in order. ``mine`` must be set to each input sent.
  void see(const View& v) {
    if (have && v.tick < p.tick) new_round();
    if (have) {
      const Side &o = v.side[1], &q = p.side[1], &me = v.side[0], &pm = p.side[0];
      double drop_o = std::max(0.0, q.hp - o.hp), drop_m = std::max(0.0, pm.hp - me.hp);
      dealt[0] += drop_o; dealt[1] += drop_m;
      bool hit = drop_o > 1.05 || drop_m > 1.05;
      quiet = hit ? 0 : quiet + 1;
      windup = o.action == MASKED ? windup + 1 : 0;
      for (int i = 0; i < 2; i++) {
        const Side &n = v.side[i], &b = p.side[i], &a = v.side[1 - i];
        if (n.phase == P_DAZED && b.phase != P_DAZED) daze_at[i] = v.tick - 1;
        if (venom[i] > 0) venom[i]--;
        // It poisons unless blocked, and whoever was or is busy with a move did not block.
        if (a.special == VENOM && a.last == VENOM && b.hp - n.hp > 1.05 &&
            (a.action == VENOM ? n.phase == P_HITSTUN || n.phase == P_ACTIVE || n.phase == P_RECOVERY || b.phase != P_NONE
                               : a.action == HITSTUN && n.phase == P_HITSTUN))
          venom[i] = 39;
      }
      // Which move a hidden wind-up turned out to be.
      if (q.action == MASKED && o.action != MASKED && o.last >= 0) {
        int m = o.phase == P_ACTIVE || o.phase == P_RECOVERY ? o.action : o.last;
        if (m >= 0 && m <= FRENZY) kinds[m <= THROW ? m : 5] += 1;
      }
      int c = -1;
      if (q.phase == P_NONE && !hit) {
        double toward = -(o.x - q.x) * (q.x > pm.x ? 1 : -1), ds = q.st - o.st;
        c = o.phase != P_NONE ? 4 : toward > 1e-3 ? 1 : toward < -1e-3 ? 2 : (ds > 0.05 && ds < 1.0) ? 3 : 0;
        if (my_hidden) { react_n++; react[c == 4 ? 0 : c == 2 ? 1 : c == 3 ? 2 : 3]++; }
        else if (std::fabs(q.x - pm.x) < 1.25 * std::max(q.range, pm.range)) { near_n++; near[c]++; }
      }
      did[2] = did[1]; did[1] = did[0]; did[0] = c;
    } else windup = v.side[1].action == MASKED ? 1 : 0;
    const Side& me = v.side[0];
    my_hidden = v.side[1].phase == P_NONE && me.phase == P_STARTUP;
    p = v; have = true;
  }

  bool legal(int a) const {
    const Side& m = p.side[0];
    if (a < A_ATTACK0) return true;
    if (a < A_SPECIAL) return m.st >= COST[a - A_ATTACK0];
    return !m.used && m.st >= COST[m.special];
  }

  // The network's inputs for the last view seen. Returns how many.
  int write(float* f) const {
    int k = 0;
    auto put = [&](double v) { f[k++] = (float)v; };
    auto clip = [](double v, double lo, double hi) { return std::min(hi, std::max(lo, v)); };
    auto hot = [&](int i, int n) { for (int j = 0; j < n; j++) put(i == j); };
    const double d = std::fabs(p.side[1].x - p.side[0].x);
    for (int i = 0; i < 2; i++) {
      const Side &s = p.side[i], &o = p.side[1 - i];
      put(s.hp / 200); put(s.hp / s.max_hp); put(s.st / 100); put(clip(s.st / 16, 0, 1)); put(clip(s.st / 40, 0, 1));
      put(s.used); hot(s.special - LANCE, 10);
      put(s.charges > 0); put(s.charges / 3.0); put(s.buff > 0); put(s.buff / 50.0);
      double room = o.x > s.x ? s.x - p.left : p.right - s.x;
      put(room / 6 - 1); put(clip(room / 1.5, 0, 1)); put(clip(room / (4 * s.rate + 1e-3), 0, 1));
      put(s.range - 1.6); put(s.rate * 3); put(s.power / 50 - 1); put(s.guard / 50 - .7); put(s.regen - 1);
      put(s.rec); put(s.chip * 10); put(s.speed / 22 - 2);
      put(clip((p.tick - daze_at[i]) / 150.0, 0, 1)); put(venom[i] / 40.0);
      for (int m = 0; m < 5; m++) {
        double reach = m == THROW ? 1.30 : REACH[m] * s.range;
        double gap = reach - d;  // positive: in reach (the view shows x to 0.001)
        put(gap >= -6e-4); put(clip(gap / 0.4, -1, 1));
        put(clip((gap + 2 * s.rate) / 0.8, -1, 1));
        int rep = s.last == m ? std::min(3, s.rep + 1) : 0;
        double dmg = DAMAGE[m] * 2.3 * (1 + s.power / 100) * (1 - 0.15 * rep) * (1 - o.guard / 350);
        put(dmg / 50); put(clip(dmg / std::max(1.0, o.hp), 0, 1)); put(o.hp <= dmg);
      }
    }
    const Side& o = p.side[1];
    bool hid = o.action == MASKED;
    hot(hid ? 1 : o.phase, 6);
    put(hid ? 0 : o.left / 10.0);
    for (int m = 1; m <= 7; m++) put(!hid && o.phase != P_NONE && o.left >= m);
    put(!hid && (o.action == COUNTER || o.action == BULWARK) && o.phase == P_ACTIVE);
    for (int m = 1; m <= 8; m++) put(windup == m);
    hot(did[0], 5); hot(did[1], 5); hot(did[2], 5); hot(mine > 4 ? 4 : mine, 5);
    put((d - 1.15) / 3); put(clip((d - 1.15) / 0.7, 0, 1));
    double left = (600 - p.tick) / 600.0, lead = dealt[0] - dealt[1];
    put(left); put(clip(left * 6, 0, 1)); put(clip(left * 30, 0, 1));
    put(clip(lead / 100, -2, 2)); put(clip(lead / 20, -1, 1)); put(clip(lead / 20, -1, 1) * (1 - clip(left * 6, 0, 1)));
    put(clip(quiet / 60.0, 0, 1));
    double kn = 0; for (double q : kinds) kn += q;
    put(kn / (kn + 10)); for (double q : kinds) put(q / (kn + 3));
    put(near_n / (near_n + 30)); for (double q : near) put(q / (near_n + 5));
    put(react_n / (react_n + 10)); for (double q : react) put(q / (react_n + 3));
    return k;
  }
};
