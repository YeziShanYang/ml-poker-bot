// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Plays given pairs of builds many times. Reads lines "MINE THEIRS NET" from
// stdin (gear as in builds.cpp, "body:part,part,") and prints for each the
// share of matches won by MINE, played by the first network, and the share
// lost by a round decided on time. Usage: matchups NET MATCHES < pairs
#include <atomic>
#include <iostream>
#include <map>
#include "common.h"

int main(int argc, char** argv) {
  Net me; if (argc < 3 || !me.load(argv[1])) return 1;
  int n = std::atoi(argv[2]);
  struct Job { Gear g[2]; const Net* foe; double match = 0, rounds = 0; };
  std::vector<Job> jobs; std::map<std::string, Net> nets; std::string a, b, f;
  while (std::cin >> a >> b >> f) {
    if (!nets.count(f) && !nets[f].load(f.c_str())) { std::fprintf(stderr, "cannot load %s\n", f.c_str()); return 1; }
    jobs.push_back({{parse_gear(a), parse_gear(b)}, &nets[f]});
  }
  std::atomic<size_t> next{0};
  parallel(4, [&](int) {
    for (size_t i; (i = next++) < jobs.size();) {
      Job& j = jobs[i]; Rng r(i * 7919 + 1);
      for (int k = 0; k < n; k++) { Tally t = play(me, *j.foe, j.g, r); j.match += t.match / n; j.rounds += t.rounds / t.played / n; }
    }
  });
  for (auto& j : jobs) std::printf("%.4f %.4f\n", j.match, j.rounds);
}
