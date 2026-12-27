// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Shared by the trainers: random builds, one seat of a match, back-propagation
// and Adam.
#pragma once
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <thread>

#include "../bot/native/net.h"
#include "sim.h"

using Rng = std::mt19937_64;
inline double uni(Rng& r) { return (r() >> 11) * 0x1.0p-53; }

enum { LEGS, ARMS, CORE, HEAD };
struct Body { int stat[6]; int slots[4]; int special; int cost; };  // slots per type
inline const Body BODY[10] = {
    {{66, 55, 22, 30, 48, 42}, {0, 1, 1, 1}, QUAKE, 530},      // anvil
    {{58, 34, 22, 30, 70, 52}, {1, 0, 1, 1}, BULWARK, 440},    // bastion
    {{42, 44, 40, 28, 30, 52}, {0, 1, 0, 1}, FRENZY, 360},     // brawler
    {{80, 50, 22, 35, 52, 42}, {1, 1, 1, 1}, STONE_SKIN, 580}, // golem
    {{30, 30, 55, 50, 25, 52}, {1, 1, 0, 1}, DASH, 440},       // kite
    {{32, 42, 40, 52, 20, 45}, {1, 1, 1, 1}, LANCE, 530},      // mantis
    {{35, 35, 35, 35, 35, 45}, {1, 2, 1, 1}, OVERDRIVE, 330},  // scrapper
    {{30, 45, 60, 40, 18, 50}, {1, 1, 0, 1}, VENOM, 340},      // viper
    {{40, 35, 35, 35, 45, 45}, {0, 1, 1, 1}, COUNTER, 560},    // warden
    {{44, 38, 70, 35, 26, 62}, {1, 0, 0, 1}, BLINK, 260},      // wisp
};
struct Part { int slot; int bonus[6]; double regen; int rec; double chip; };
inline const Part PART[24] = {
    {LEGS, {0, 0, 0, 0, 15, 0}, 0, 0, 0}, {LEGS, {0, 0, 12, 8, 0, 0}, 0, 0, 0}, {LEGS, {0, 10, 10, 0, 0, 0}, 0, 0, 0},
    {LEGS, {0, 0, 25, 0, 0, -10}, 0, 0, 0}, {LEGS, {0, 0, 20, 0, 0, 0}, 0, 0, 0}, {LEGS, {10, 0, 0, 0, 10, 0}, 0, 0, 0},
    {ARMS, {0, 10, 0, 10, 0, 0}, 0, 0, 0}, {ARMS, {0, 25, 0, 0, -10, 0}, 0, 0, 0}, {ARMS, {0, 20, 0, 0, 0, 0}, 0, 0, 0},
    {ARMS, {0, 0, 0, 16, 0, 0}, 0, 0, 0}, {ARMS, {0, 5, 0, 0, 15, 0}, 0, 0, 0}, {ARMS, {0, -10, 0, 20, 0, 0}, 0, 0, 0},
    {CORE, {0, 0, 0, 0, 0, 20}, 0, 0, 0}, {CORE, {30, 0, -6, 0, 0, 0}, 0, 0, 0}, {CORE, {0, 10, 15, 0, 0, -10}, 0, 0, 0},
    {CORE, {10, 0, 0, 0, 15, 0}, 0, 0, 0}, {CORE, {20, 0, 0, 0, 0, 0}, 0, 0, 0}, {CORE, {0, 0, 0, 0, 0, 0}, 0.35, 0, 0},
    {HEAD, {-5, 20, 0, 0, 0, 0}, 0, 0, 0}, {HEAD, {0, 0, 15, 0, 5, 0}, 0, 0, 0}, {HEAD, {0, 0, 0, 10, 10, 0}, 0, 0, 0},
    {HEAD, {0, 0, 0, 0, 0, 0}, 0, -1, 0}, {HEAD, {0, 0, 0, 0, 0, 0}, 0, 0, 0.1}, {HEAD, {0, 5, 0, 12, 0, 0}, 0, 0, 0},
};
struct Gear { int body; int n = 0; int part[6]; };
inline Build make_build(const Gear& g) {
  Build b; const Body& y = BODY[g.body];
  b.body = g.body; b.special = y.special;
  double a[6]; for (int k = 0; k < 6; k++) a[k] = y.stat[k];
  for (int i = 0; i < g.n; i++) {
    const Part& p = PART[g.part[i]];
    for (int k = 0; k < 6; k++) a[k] += p.bonus[k];
    b.regen_mult += p.regen; b.recovery += p.rec; b.block_chip += p.chip;
  }
  for (int k = 0; k < 6; k++) b.attr[k] = std::min(100.0, std::max(0.0, a[k]));
  return b;
}
// "body:part,part," as builds.cpp prints it.
inline Gear parse_gear(const std::string& s) {
  Gear g; size_t c = s.find(':'); g.body = std::stoi(s.substr(0, c));
  std::stringstream p(s.substr(c + 1)); std::string t;
  while (std::getline(p, t, ',')) if (!t.empty()) g.part[g.n++] = std::stoi(t);
  return g;
}
// Six distinct lots, each going to either seat or unsold, fitted if it fits.
inline void random_gear(Rng& r, Gear g[2]) {
  int left[2][4];
  for (int s = 0; s < 2; s++) { g[s] = Gear(); g[s].body = r() % 10; std::copy(BODY[g[s].body].slots, BODY[g[s].body].slots + 4, left[s]); }
  bool used[24] = {};
  double tilt = 0.25 + 0.5 * uni(r);
  for (int i = 0; i < 6; i++) {
    int p; do p = r() % 24; while (used[p]); used[p] = true;
    int s = uni(r) < tilt; int t = PART[p].slot;
    if (!left[s][t]) s = 1 - s;
    if (!left[s][t] || uni(r) < 0.1) continue;
    left[s][t]--; g[s].part[g[s].n++] = p;
  }
}

// The build rating in b3/gearup.py (special and effects included).
inline double rate_gear(const Gear& g) {
  static const double L[6] = {0.005, 0.0111, 0.2234, 0.0738, 0.0121, 0.018};
  static const double C[6] = {-0.000145, -7e-06, 0.001047, 0.000343, -3e-06, -0.000449};
  static const double SP[10] = {-0.19, -0.44, 1.65, 0.13, -1.04, -0.39, 0.58, -1.05, -0.37, 1.14};
  Build b = make_build(g); double v = SP[g.body] - 0.282 * b.recovery + 0.605 * b.regen_mult + 1.488 * b.block_chip;
  for (int k = 0; k < 6; k++) v += L[k] * b.attr[k] + C[k] * (b.attr[k] - 50) * (b.attr[k] - 50);
  return v;
}
// Builds within ``gap`` log-odds of each other: rounds the play decides.
inline void even_gear(Rng& r, Gear g[2], double gap) {
  do random_gear(r, g); while (std::fabs(rate_gear(g[0]) - rate_gear(g[1])) > gap);
}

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

// Adds the gradient of the loss whose derivative at the outputs is ``g``.
inline void backward(const Net& n, const float* x, const Net::Act& c, const float* g, float* G) {
  constexpr int I = Net::I, H1 = Net::H1, H2 = Net::H2, O = Net::O;
  float *G1 = G, *G2 = G + (I + 1) * H1, *G3 = G2 + (H1 + 1) * H2;
  float d2[H2], d1[H1];
  for (int i = 0; i < H2; i++) {
    float v = c.h2[i], s = 0; const float* r = n.l3() + i * O; float* q = G3 + i * O;
    if (v <= 0) { d2[i] = 0; continue; }
    for (int j = 0; j < O; j++) { s += r[j] * g[j]; q[j] += v * g[j]; }
    d2[i] = s;
  }
  for (int j = 0; j < O; j++) G3[H2 * O + j] += g[j];
  for (int i = 0; i < H1; i++) {
    float v = c.h1[i];
    if (v <= 0) { d1[i] = 0; continue; }
    const float* r = n.l2() + i * H2; float* q = G2 + i * H2;
    float acc[16] = {};
    for (int j = 0; j < H2; j += 16) for (int k = 0; k < 16; k++) { acc[k] += r[j + k] * d2[j + k]; q[j + k] += v * d2[j + k]; }
    float s = 0; for (float a : acc) s += a;
    d1[i] = s;
  }
  for (int j = 0; j < H2; j++) G2[H1 * H2 + j] += d2[j];
  for (int i = 0; i < I; i++) {
    float v = x[i]; if (v == 0) continue;
    float* q = G1 + i * H1;
    for (int j = 0; j < H1; j++) q[j] += v * d1[j];
  }
  for (int j = 0; j < H1; j++) G1[I * H1 + j] += d1[j];
}

struct Adam {
  std::vector<float> m = std::vector<float>(Net::SIZE, 0.f), v = std::vector<float>(Net::SIZE, 0.f);
  long t = 0;
  void step(Net& n, const std::vector<float>& g, float lr, float clip) {
    double s = 0; for (float q : g) s += (double)q * q;
    float k = std::sqrt(s) > clip ? clip / std::sqrt(s) : 1.f;
    t++;
    float a = lr * std::sqrt(1 - std::pow(0.999, t)) / (1 - std::pow(0.9, t));
    for (int i = 0; i < Net::SIZE; i++) {
      float q = g[i] * k; m[i] = 0.9f * m[i] + 0.1f * q; v[i] = 0.999f * v[i] + 0.001f * q * q;
      n.w[i] -= a * m[i] / (std::sqrt(v[i]) + 1e-5f);
    }
  }
};

inline void init(Net& n, Rng& r) {
  std::normal_distribution<double> z;
  auto fill = [&](float* w, int a, int b, double g) {
    for (int i = 0; i < a * b; i++) w[i] = (float)(z(r) * g / std::sqrt(a));
    for (int j = 0; j < b; j++) w[a * b + j] = 0;
  };
  fill(n.a(), Net::I, Net::H1, 1.4); fill(n.a() + (Net::I + 1) * Net::H1, Net::H1, Net::H2, 1.4);
  fill(n.a() + (Net::I + 1) * Net::H1 + (Net::H1 + 1) * Net::H2, Net::H2, Net::O, 0.05);
}

inline void parallel(int n, const std::function<void(int)>& f) {
  std::vector<std::thread> t; for (int i = 0; i < n; i++) t.emplace_back(f, i);
  for (auto& q : t) q.join();
}

// A best-of-three between two networks; returns seat 0's match score (0, 0.5, 1).
struct Tally { double match = 0, rounds = 0, played = 0, hp = 0; };
inline Tally play(const Net& a, const Net& b, const Gear g[2], Rng& r, double noise_b = 0, float sharp_a = 1) {
  Sim s; Seat q[2]; int w[2] = {0, 0}; Tally out;
  s.f[0].init(make_build(g[0])); s.f[1].init(make_build(g[1]));
  q[0].obs.new_match(); q[1].obs.new_match();
  for (int n = 0; n < 5 && w[0] < 2 && w[1] < 2; n++) {
    double sh = 2 * uni(r) - 1; s.start(4 + sh, 8 + sh);
    while (!s.done) {
      int in[2] = {0, 0};
      if (q[0].see(s, 0)) in[0] = q[0].choose(a, r, 0, sharp_a);
      if (q[1].see(s, 1)) in[1] = q[1].choose(b, r, noise_b);
      s.step(in[0], in[1]);
    }
    out.played++;
    if (s.winner >= 0) w[s.winner]++;
    out.rounds += s.winner == 0 ? 1 : s.winner < 0 ? 0.5 : 0;
    out.hp += std::max(0.0, s.f[0].hp) / s.f[0].max_hp - std::max(0.0, s.f[1].hp) / s.f[1].max_hp;
  }
  out.match = w[0] > w[1] ? 1 : w[0] == w[1] ? 0.5 : 0;
  return out;
}
