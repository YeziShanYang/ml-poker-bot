// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// The fight network: two hidden ReLU layers, a policy over the ten inputs and
// a value (the expected round result, -1 to 1, plus the training's shaping).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "observe.h"

// One layer of the network. The library runs on any x86-64 CPU and picks the
// version for newer ones (AVX2, FMA) where it can: the look-ahead lives on it.
#if defined(__x86_64__) && defined(__linux__) && !defined(__clang__) && !defined(__AVX2__)
__attribute__((target_clones("default", "arch=x86-64-v3")))
#endif
static void net_layer(const float* W, const float* x, int n, int m, float* y) {
  std::memcpy(y, W + (size_t)n * m, sizeof(float) * m);
  for (int i = 0; i < n; i++) {
    const float v = x[i];
    if (v == 0.f) continue;
    const float* r = W + (size_t)i * m;
    for (int j = 0; j < m; j++) y[j] += v * r[j];
  }
}

struct Net {
  static constexpr int I = Observer::N, H1 = 192, H2 = 128, O = N_ACTIONS + 1;
  static constexpr int SIZE = (I + 1) * H1 + (H1 + 1) * H2 + (H2 + 1) * O;
  std::vector<float> w = std::vector<float>(SIZE, 0.f);
  float* a() { return w.data(); }
  const float* l1() const { return w.data(); }                     // [I+1][H1], last row the bias
  const float* l2() const { return w.data() + (I + 1) * H1; }
  const float* l3() const { return l2() + (H1 + 1) * H2; }

  struct Act { float h1[H1], h2[H2], out[O]; };
  void forward(const float* x, Act& c) const {
    net_layer(l1(), x, I, H1, c.h1);
    for (float& v : c.h1) v = v > 0 ? v : 0;
    net_layer(l2(), c.h1, H1, H2, c.h2);
    for (float& v : c.h2) v = v > 0 ? v : 0;
    net_layer(l3(), c.h2, H2, O, c.out);
  }
  static void softmax(const float* out, const bool* ok, float* p) {
    float top = -1e30f, sum = 0;
    for (int i = 0; i < N_ACTIONS; i++) if (ok[i]) top = std::max(top, out[i]);
    for (int i = 0; i < N_ACTIONS; i++) { p[i] = ok[i] ? std::exp(out[i] - top) : 0.f; sum += p[i]; }
    for (int i = 0; i < N_ACTIONS; i++) p[i] /= sum;
  }
  bool save(const char* path) const {
    FILE* f = std::fopen(path, "wb"); if (!f) return false;
    int32_t head[4] = {0x42334E31, I, H1, H2};
    bool ok = std::fwrite(head, 4, 4, f) == 4 && std::fwrite(w.data(), 4, SIZE, f) == (size_t)SIZE;
    return std::fclose(f) == 0 && ok;
  }
  bool load(const char* path) {
    FILE* f = std::fopen(path, "rb"); if (!f) return false;
    int32_t head[4] = {};
    bool ok = std::fread(head, 4, 4, f) == 4 && head[0] == 0x42334E31 && head[1] == I && head[2] == H1 && head[3] == H2 &&
              std::fread(w.data(), 4, SIZE, f) == (size_t)SIZE;
    std::fclose(f);
    return ok;
  }
};
