// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// The fight policy as a small C library, called by b3/policy.py.
#include "net.h"

struct Policy { Net net; Observer obs; double left = 0, right = 12; };

extern "C" {
void* b3_open(const char* weights) {
  Policy* p = new Policy;
  if (!p->net.load(weights)) { delete p; return nullptr; }
  p->obs.new_match();
  return p;
}
void b3_close(void* h) { delete static_cast<Policy*>(h); }
int b3_inputs() { return Observer::N; }
void b3_match(void* h) { static_cast<Policy*>(h)->obs.new_match(); }

// Where the walls stand, for the views that follow. Only some rule sets move them.
void b3_walls(void* h, double left, double right) { Policy& p = *static_cast<Policy*>(h); p.left = left; p.right = right; }

// ``v``: the tick, then 22 numbers a side (mine first) in the order of
// ``Side`` below. Fills ``probs`` and returns 1 when I am free to act.
int b3_view(void* h, const double* v, float* probs, float* value) {
  Policy& p = *static_cast<Policy*>(h);
  View w; w.tick = (int)v[0]; w.left = p.left; w.right = p.right; v++;
  for (Side& s : w.side) {
    s = Side{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], (int)v[11], (int)v[12], (int)v[13],
             (int)v[14], (int)v[15], (int)v[16], (int)v[17], (int)v[18], (int)v[19], (int)v[20], (int)v[21]};
    v += 22;
  }
  p.obs.see(w);
  if (w.side[0].phase != P_NONE) { p.obs.mine = A_IDLE; return 0; }
  float x[Observer::N]; Net::Act c; bool ok[N_ACTIONS];
  p.obs.write(x);
  for (int a = 0; a < N_ACTIONS; a++) ok[a] = p.obs.legal(a);
  p.net.forward(x, c);
  Net::softmax(c.out, ok, probs);
  *value = c.out[N_ACTIONS];
  return 1;
}
void b3_sent(void* h, int action) { static_cast<Policy*>(h)->obs.mine = action; }
// The inputs the network got for the last view (for tests).
void b3_features(void* h, float* x) { static_cast<Policy*>(h)->obs.write(x); }
}
