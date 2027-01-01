// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Self-play training of the fight policy (PPO). Matches are between the
// current network and itself, earlier snapshots of it, or copies of recorded
// bots (train/imitate.cpp), on random builds. Usage:
//   ppo OUT_DIR MINUTES [--init NET] [--lr X] [--ent X] [--dense X] [--foe NET]... [--threads N]
// With --gears FILE half the matches use a pair of builds from FILE (two per
// line, as in matchups.cpp), so that it practises the builds its own bidding
// leads to, worse ones included.
// --draw X is what a drawn round pays both sides (-0.3 unless set).
// With --behind P the --foe networks get the better build in that share of matches.
// With --foe-share 1 it only plays the --foe networks: a test of how well a
// player trained to beat one network can do.
#include <chrono>
#include <string>
#include "common.h"

struct Sample { float x[Observer::N]; bool ok[N_ACTIONS]; int a; float logp, adv, ret; };
struct Step { int at; float value, reward; int tick; };

struct Config { double gamma = 0.998, lambda = 0.95, dense = 0.5, ent = 0.01, lr = 3e-4; int threads = 4; double foes = 0.30; std::vector<std::array<Gear, 2>> gears; double gear_share = 0.5, behind = 0, draw = -0.3; };

struct Worker {
  Rng r; std::vector<Sample> data; double rounds = 0, ticks = 0, foe_score[64] = {}, foe_n[64] = {}, draws = 0;
  void collect(const Net& me, const std::vector<Net>& old, const std::vector<Net>& foes, const std::vector<double>& need, const Config& c, size_t want) {
    data.clear(); rounds = ticks = draws = 0;
    std::fill(foe_score, foe_score + 64, 0.0); std::fill(foe_n, foe_n + 64, 0.0);
    while (data.size() < want) match(me, old, foes, need, c);
  }
  void match(const Net& me, const std::vector<Net>& old, const std::vector<Net>& foes, const std::vector<double>& need, const Config& c) {
    Gear g[2];
    if (!c.gears.empty() && uni(r) < c.gear_share) {
      auto& e = c.gears[r() % c.gears.size()]; int k = r() % 2; g[0] = e[k]; g[1] = e[1 - k];
    } else even_gear(r, g, uni(r) < 0.8 ? 2.5 : 100);
    Sim s; Seat q[2]; s.f[0].init(make_build(g[0])); s.f[1].init(make_build(g[1]));
    q[0].obs.new_match(); q[1].obs.new_match();
    const Net* n[2] = {&me, &me}; bool learn[2] = {true, true}; double noise = 0; int foe = -1;
    double u = uni(r); int side = r() % 2;
    if (!foes.empty() && u < c.foes) {
      double t = 0; for (double v : need) t += v; double z = uni(r) * t; foe = 0;
      while (foe + 1 < (int)foes.size() && (z -= need[foe]) > 0) foe++;
      if (uni(r) < c.behind) side = rate_gear(g[1]) > rate_gear(g[0]);
      n[side] = &foes[foe]; learn[side] = false;
    } else if (!old.empty() && u < c.foes + 0.25) {
      // Half recent snapshots, half any.
      size_t k = old.size(), m = std::min<size_t>(k, 8);
      n[side] = &old[r() % 2 ? k - 1 - r() % m : r() % k]; learn[side] = false;
      if (uni(r) < 0.25) noise = 0.1;
    }
    int w[2] = {0, 0};
    for (int k = 0; k < 3 && w[0] < 2 && w[1] < 2; k++) {
      double sh = 2 * uni(r) - 1; s.start(4 + sh, 8 + sh);
      std::vector<Step> tr[2]; double last[2] = {1, 1};
      auto credit = [&](bool end) {
        double now[2] = {std::max(0.0, s.f[0].hp) / s.f[0].max_hp, std::max(0.0, s.f[1].hp) / s.f[1].max_hp};
        for (int i = 0; i < 2; i++) {
          if (!learn[i] || tr[i].empty()) continue;
          double v = c.dense * ((last[1 - i] - now[1 - i]) - (last[i] - now[i]));
          // A draw costs both something, or the policy settles on not fighting.
          if (end) v += s.winner < 0 ? c.draw : s.winner == i ? 1 : -1;
          tr[i].back().reward += (float)v;
        }
        last[0] = now[0]; last[1] = now[1];
      };
      while (!s.done) {
        int in[2] = {0, 0};
        for (int i = 0; i < 2; i++) {
          if (!q[i].see(s, i)) continue;
          in[i] = q[i].choose(*n[i], r, learn[i] ? 0 : noise);
          if (!learn[i]) continue;
          Sample& d = data.emplace_back();
          std::memcpy(d.x, q[i].x, sizeof d.x); std::memcpy(d.ok, q[i].ok, sizeof d.ok);
          d.a = in[i]; d.logp = std::log(std::max(1e-9f, q[i].p[in[i]]));
          tr[i].push_back({(int)data.size() - 1, q[i].c.out[N_ACTIONS], 0.f, s.tick});
        }
        s.step(in[0], in[1]);
        credit(s.done);
      }
      rounds++; ticks += s.tick; draws += s.winner < 0;
      if (s.winner >= 0) w[s.winner]++;
      if (foe >= 0) { foe_n[foe]++; foe_score[foe] += s.winner < 0 ? 0.5 : s.winner != side; }
      for (int i = 0; i < 2; i++) {
        double adv = 0, next = 0;
        for (int j = (int)tr[i].size() - 1; j >= 0; j--) {
          const Step& e = tr[i][j];
          int dt = (j + 1 < (int)tr[i].size() ? tr[i][j + 1].tick : s.tick) - e.tick;
          double gm = std::pow(c.gamma, dt), lm = std::pow(c.lambda, std::min(dt, 4));
          double delta = e.reward + gm * next - e.value;
          adv = delta + gm * lm * adv; next = e.value;
          data[e.at].adv = (float)adv; data[e.at].ret = (float)(adv + e.value);
        }
      }
    }
  }
};

int main(int argc, char** argv) {
  std::string out = argv[1]; double minutes = std::atof(argv[2]);
  Config c; Net me; Rng r(std::random_device{}()); std::vector<Net> foes, old; std::string start;
  double ent_end = -1;
  for (int i = 3; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--init") start = v; else if (k == "--lr") c.lr = std::stod(v); else if (k == "--ent") c.ent = std::stod(v);
    else if (k == "--ent-end") ent_end = std::stod(v);
    else if (k == "--dense") c.dense = std::stod(v); else if (k == "--gamma") c.gamma = std::stod(v);
    else if (k == "--foe-share") c.foes = std::stod(v);
    else if (k == "--behind") c.behind = std::stod(v);
    else if (k == "--draw") c.draw = std::stod(v);
    else if (k == "--gear-share") c.gear_share = std::stod(v);
    else if (k == "--gears") {
      std::ifstream f(v); std::string a, b;
      while (f >> a >> b) {
        Gear x = parse_gear(a), y = parse_gear(b);
        if (std::fabs(rate_gear(x) - rate_gear(y)) < 6) c.gears.push_back({x, y});  // the rest are decided
      }
    }
    else if (k == "--threads") c.threads = std::stoi(v);
    else if (k == "--foe" || k == "--old") {
      Net n; if (!n.load(v.c_str())) { std::fprintf(stderr, "cannot load %s\n", v.c_str()); return 1; }
      (k == "--foe" ? foes : old).push_back(n);
    }
    else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
  }
  if (ent_end < 0) ent_end = c.ent;
  { Observer o; o.new_match(); View v{}; v.side[0].max_hp = v.side[1].max_hp = 1; o.see(v); float x[1024]; int n = o.write(x);
    if (n != Observer::N) { std::fprintf(stderr, "Observer writes %d inputs, N is %d\n", n, Observer::N); return 1; } }
  if (start.empty()) init(me, r); else if (!me.load(start.c_str())) { std::fprintf(stderr, "cannot load %s\n", start.c_str()); return 1; }
  std::vector<Worker> ws(c.threads); for (auto& w : ws) w.r.seed(r());
  std::vector<double> need(foes.size(), 1.0), score(foes.size(), 0.5);
  Adam opt; auto t0 = std::chrono::steady_clock::now(); double total = 0;
  for (int it = 0;; it++) {
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 60;
    if (el >= minutes) break;
    double fr = el / minutes; float lr = (float)(c.lr * (1 - 0.9 * fr));
    double ent = c.ent * std::pow(ent_end / c.ent, fr);
    parallel(c.threads, [&](int i) { ws[i].collect(me, old, foes, need, c, 98304 / c.threads); });
    std::vector<Sample*> d; double rounds = 0, ticks = 0, draws = 0;
    for (auto& w : ws) { for (auto& s : w.data) d.push_back(&s); rounds += w.rounds; ticks += w.ticks; draws += w.draws; }
    for (size_t f = 0; f < foes.size(); f++) {
      double a = 0, b = 0; for (auto& w : ws) { a += w.foe_score[f]; b += w.foe_n[f]; }
      if (b > 0) score[f] += std::min(1.0, b / 100) * 0.2 * (a / b - score[f]);
      need[f] = 0.1 + (1 - score[f]);
    }
    double m = 0, v = 0; for (auto* s : d) m += s->adv; m /= d.size();
    for (auto* s : d) v += (s->adv - m) * (s->adv - m); v = std::sqrt(v / d.size()) + 1e-6;
    double H = 0, KL = 0, VL = 0, RV = 0; size_t seen = 0; const size_t B = 8192;
    for (int ep = 0; ep < 3; ep++) {
      std::shuffle(d.begin(), d.end(), r);
      for (size_t b = 0; b + B <= d.size(); b += B) {
        std::vector<std::vector<float>> G(c.threads); std::vector<std::array<double, 4>> st(c.threads);
        parallel(c.threads, [&](int th) {
          G[th].assign(Net::SIZE, 0.f); st[th] = {0, 0, 0, 0}; Net::Act a; float p[N_ACTIONS], g[Net::O];
          for (size_t k = b + th; k < b + B; k += c.threads) {
            const Sample& s = *d[k]; me.forward(s.x, a); Net::softmax(a.out, s.ok, p);
            float lp = std::log(std::max(1e-9f, p[s.a])), ratio = std::exp(lp - s.logp), ad = (float)((s.adv - m) / v);
            bool clipd = (ad > 0 && ratio > 1.2f) || (ad < 0 && ratio < 0.8f);
            float pg = clipd ? 0.f : -ad * ratio, h = 0;
            for (int j = 0; j < N_ACTIONS; j++) if (p[j] > 1e-9f) h -= p[j] * std::log(p[j]);
            for (int j = 0; j < N_ACTIONS; j++) {
              g[j] = 0; if (!s.ok[j]) continue;
              g[j] = pg * ((j == s.a) - p[j]);
              if (p[j] > 1e-9f) g[j] += (float)ent * p[j] * (std::log(p[j]) + h);
              g[j] /= B;
            }
            float ve = a.out[N_ACTIONS] - s.ret; g[N_ACTIONS] = 0.5f * ve / B;
            backward(me, s.x, a, g, G[th].data());
            st[th][0] += h; st[th][1] += s.logp - lp; st[th][2] += ve * ve; st[th][3] += s.ret * s.ret;
          }
        });
        for (int th = 1; th < c.threads; th++) for (int k = 0; k < Net::SIZE; k++) G[0][k] += G[th][k];
        opt.step(me, G[0], lr, 0.5f);
        for (auto& q : st) { H += q[0]; KL += q[1]; VL += q[2]; RV += q[3]; } seen += B;
      }
    }
    total += d.size();
    if (it % 10 == 0) {
      if (it % 40 == 0) { old.push_back(me); if (old.size() > 80) old.erase(old.begin() + (long)(r() % 60)); }
      std::string p = out + "/net.bin"; me.save(p.c_str());
      if (it % 400 == 0) me.save((out + "/net_" + std::to_string(it) + ".bin").c_str());
      double vs = -1;
      if (old.size() > 5) {  // against the snapshot at a quarter of the run so far
        const Net& o = old[old.size() / 4]; std::vector<double> z(c.threads);
        parallel(c.threads, [&](int i) { for (int k = 0; k < 25; k++) { Gear g[2]; even_gear(ws[i].r, g, 2.5); z[i] += play(me, o, g, ws[i].r).match; std::swap(g[0], g[1]); z[i] += play(me, o, g, ws[i].r).match; } });
        vs = 0; for (double q : z) vs += q; vs /= 50 * c.threads;
      }
      std::printf("%5.1f min it %d steps %.1fM len %.0f draws %.2f ent %.3f kl %.4f v %.3f/%.3f vs-old %.2f foes", el, it, total / 1e6, ticks / rounds, draws / rounds, H / seen, KL / seen, VL / seen, RV / seen, vs);
      for (double q : score) std::printf(" %.2f", q);
      std::printf("\n"); std::fflush(stdout);
    }
  }
  me.save((out + "/net.bin").c_str());
}
