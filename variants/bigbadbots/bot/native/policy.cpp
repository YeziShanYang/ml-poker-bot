// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// The fight policy and its look-ahead as a small C library, called by b3/policy.py.
#include "look.h"

struct Policy { Net net; Observer obs; Look look; Rng rng{1}; double left = 0, right = 12; bool ok[N_ACTIONS] = {}; float mix[N_ACTIONS] = {}; };

extern "C" {
void* b3_open(const char* weights) {
  Policy* p = new Policy;
  if (!p->net.load(weights)) { delete p; return nullptr; }
  p->obs.new_match();
  return p;
}
void b3_close(void* h) { delete static_cast<Policy*>(h); }
int b3_inputs() { return Observer::N; }
void b3_match(void* h, unsigned seed) { Policy& p = *static_cast<Policy*>(h); p.obs.new_match(); p.look.new_match(); p.rng.seed(seed); }

// Where the walls stand, for the views that follow. Only some rule sets move them.
void b3_walls(void* h, double left, double right) { Policy& p = *static_cast<Policy*>(h); p.left = left; p.right = right; }

// Reads the opponent models for the look-ahead: networks one after the other,
// weights as signed 8-bit steps (train/pack_foes.py). Returns how many.
int b3_foes(void* h, const char* path) {
  Policy& p = *static_cast<Policy*>(h); FILE* f = std::fopen(path, "rb"); if (!f) return 0;
  int32_t head[5]; std::vector<Net> foes;
  if (std::fread(head, 4, 5, f) == 5 && head[0] == 0x42334631 && head[1] == Net::I && head[2] == Net::H1 && head[3] == Net::H2 && head[4] > 0 && head[4] < 100) {
    foes.resize(head[4]); std::vector<int8_t> q;
    for (Net& n : foes) for (float *w = n.a(), *end = w + Net::SIZE; w < end;) {
      // Row by row: each input's weights share one step size.
      const size_t at = w - n.a(), one = (size_t)(Net::I + 1) * Net::H1, two = one + (size_t)(Net::H1 + 1) * Net::H2;
      const int row = at < one ? Net::H1 : at < two ? Net::H2 : Net::O; float step; q.resize(row);
      if (std::fread(&step, 4, 1, f) != 1 || std::fread(q.data(), 1, row, f) != (size_t)row) { std::fclose(f); return 0; }
      for (int i = 0; i < row; i++) *w++ = step * q[i];
    }
  }
  std::fclose(f);
  p.look.foes = std::move(foes); p.look.new_match();
  return (int)p.look.foes.size();
}
// The two builds, before the first view of a match: special, six attributes, regen, chip, recovery (mine first).
void b3_builds(void* h, const double* v) {
  Policy& p = *static_cast<Policy*>(h);
  for (Build& b : p.look.build) {
    b.special = (int)v[0]; std::copy(v + 1, v + 7, b.attr); b.regen_mult = v[7]; b.block_chip = v[8]; b.recovery = (int)v[9]; v += 10;
  }
  p.look.built = true;
}

// ``v``: the tick, then 22 numbers a side (mine first) in the order of
// ``Side``. Fills ``probs`` and returns 1 when I am free to act.
int b3_view(void* h, const double* v, float* probs, float* value) {
  Policy& p = *static_cast<Policy*>(h);
  View w; w.tick = (int)v[0]; w.left = p.left; w.right = p.right; v++;
  for (Side& s : w.side) {
    s = Side{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], (int)v[11], (int)v[12], (int)v[13],
             (int)v[14], (int)v[15], (int)v[16], (int)v[17], (int)v[18], (int)v[19], (int)v[20], (int)v[21]};
    v += 22;
  }
  const int sent = p.obs.mine;
  p.obs.see(w);
  p.look.see(w, p.obs, sent);
  if (w.side[0].phase != P_NONE) { p.obs.mine = A_IDLE; return 0; }
  float x[Observer::N]; Net::Act c;
  p.obs.write(x);
  for (int a = 0; a < N_ACTIONS; a++) p.ok[a] = p.obs.legal(a);
  p.net.forward(x, c);
  Net::softmax(c.out, p.ok, probs);
  std::copy(probs, probs + N_ACTIONS, p.mix);
  *value = c.out[N_ACTIONS];
  return 1;
}
// After b3_view returned 1: the mix with up to ``samples`` looks ahead in ``ms``. Returns the looks made.
int b3_look(void* h, int samples, double ms, float* probs) {
  Policy& p = *static_cast<Policy*>(h);
  if (p.left != 0 || p.right != Sim::W) return 0;  // the simulator knows only the fixed walls
  p.look.samples = samples;
  std::copy(p.mix, p.mix + N_ACTIONS, probs);
  return p.look.choose(p.net, p.obs, p.ok, probs, ms, p.rng);
}
void b3_sent(void* h, int action) { static_cast<Policy*>(h)->obs.mine = action; }
// The inputs the network got for the last view, and the weight of each opponent model (for tests).
void b3_features(void* h, float* x) { static_cast<Policy*>(h)->obs.write(x); }
void b3_fit(void* h, double* x) { const Look& l = static_cast<Policy*>(h)->look; std::copy(l.fit.begin(), l.fit.end(), x); }
}
