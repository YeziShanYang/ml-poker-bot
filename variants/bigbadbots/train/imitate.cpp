// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Fits a network to the inputs recorded bots chose, for opponents and for the
// policy's starting point.
//   imitate rounds.txt OUT EPOCHS LR [--init NET] [--bot NAME]...
// Without --bot it fits every bot in the file. Prints the share of held-out
// choices the most likely input gets right and the held-out loss, against the
// loss of the starting network.
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include "common.h"

struct Ex { float x[Observer::N]; bool ok[N_ACTIONS]; int a; float value; };

int main(int argc, char** argv) {
  std::vector<std::string> bots; Net n; Rng r(7); init(n, r);
  for (int i = 5; i + 1 < argc; i += 2) {
    if (std::string(argv[i]) == "--init") { if (!n.load(argv[i + 1])) return 1; }
    else bots.push_back(argv[i + 1]);
  }
  std::vector<Ex> set[2]; std::ifstream in(argv[1]); std::string line; int match = -1; Seat q[2]; int rounds = 0;
  while (std::getline(in, line)) {
    std::istringstream z(line); int id, held, winner, T; std::string name[2]; Sim s;
    z >> id >> held >> winner;
    for (int i = 0; i < 2; i++) {
      Build b; z >> name[i] >> b.special; for (double& v : b.attr) z >> v;
      z >> b.regen_mult >> b.block_chip >> b.recovery; s.f[i].init(b);
    }
    double a, b; z >> a >> b >> T; s.start(a, b);
    if (id != match) { q[0].obs.new_match(); q[1].obs.new_match(); match = id; }
    bool use[2];
    for (int i = 0; i < 2; i++) { use[i] = bots.empty(); for (auto& w : bots) use[i] |= w == name[i]; }
    rounds += use[0] || use[1];
    for (int t = 0; t < T && !s.done; t++) {
      int act[2]; z >> act[0] >> act[1];
      for (int i = 0; i < 2; i++) {
        if (!q[i].see(s, i)) continue;
        int c = q[i].ok[act[i]] ? act[i] : A_IDLE;
        q[i].obs.write(q[i].x); q[i].obs.mine = c;
        if (!use[i]) continue;
        Ex& e = set[held].emplace_back();
        std::memcpy(e.x, q[i].x, sizeof e.x); std::memcpy(e.ok, q[i].ok, sizeof e.ok); e.a = c;
        e.value = winner < 0 ? 0.f : winner == i ? 1.f : -1.f;
      }
      s.step(act[0], act[1]);
    }
  }
  auto test = [&](const Net& m, const char* tag) {
    double hit = 0, loss = 0; Net::Act c; float p[N_ACTIONS];
    for (auto& e : set[1]) {
      m.forward(e.x, c); Net::softmax(c.out, e.ok, p);
      hit += std::max_element(p, p + N_ACTIONS) - p == e.a; loss -= std::log(std::max(1e-6f, p[e.a]));
    }
    double k = std::max<size_t>(1, set[1].size());
    std::printf("%s hit %.3f loss %.3f\n", tag, hit / k, loss / k); std::fflush(stdout);
    return loss / k;
  };
  std::printf("%d rounds, %zu choices, %zu held out\n", rounds, set[0].size(), set[1].size());
  double best = test(n, "start"); Net keep = n;
  Adam opt; const int E = std::atoi(argv[3]); const float lr = std::atof(argv[4]); const size_t B = 512;
  std::vector<int> ord(set[0].size()); for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
  for (int ep = 0; ep < E; ep++) {
    std::shuffle(ord.begin(), ord.end(), r);
    for (size_t b = 0; b + B <= ord.size(); b += B) {
      constexpr int TH = 2; std::vector<float> G[TH];
      parallel(TH, [&](int th) {
        G[th].assign(Net::SIZE, 0.f); Net::Act c; float p[N_ACTIONS], g[Net::O];
        for (size_t k = b + th; k < b + B; k += TH) {
          const Ex& e = set[0][ord[k]]; n.forward(e.x, c); Net::softmax(c.out, e.ok, p);
          for (int j = 0; j < N_ACTIONS; j++) g[j] = e.ok[j] ? (p[j] - (j == e.a)) / B : 0.f;
          g[N_ACTIONS] = 0.1f * (c.out[N_ACTIONS] - e.value) / B;
          backward(n, e.x, c, g, G[th].data());
        }
      });
      for (int k = 0; k < Net::SIZE; k++) G[0][k] += G[1][k];
      opt.step(n, G[0], lr * (1 - 0.9f * ep / E), 1.f);
    }
    double l = test(n, ("epoch " + std::to_string(ep)).c_str());
    if (l < best) { best = l; keep = n; }
  }
  std::printf("kept loss %.3f\n", best);
  return keep.save(argv[2]) ? 0 : 1;
}
