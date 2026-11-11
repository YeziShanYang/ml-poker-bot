# Lessons for game-theoretic bot competitions

General lessons from building and testing bots for a timed, multi-round, multi-player bot
tournament. They are written to transfer to other games: card games, auctions, bidding games,
multi-agent simulations, anything where bots play a scored game against a field of other bots.
Numbers in brackets are what happened in this event and show the size of each effect. They are
evidence, not rules.

## 1. The loop that worked

1. Read the official engine and rules before planning. Then submit a trivial valid bot.
2. Build a harness on the official engine and prove it matches the official runner exactly.
3. Build a diverse opponent field, including one strong rival written without knowledge of your
   strategy.
4. Compare every candidate against the current champion on identical randomness (paired).
5. When a simple opponent beats you, decompose your bot by phase to find where the points are lost.
6. Make the structural fix that decomposition points to. Tune parameters only afterwards.
7. As soon as real tournament logs exist, profile the real field and refit your test field to it.
8. Before every release, check the actual upload artifact: legality, latency, and one decisive
   comparison.

The biggest gains came from steps 5-7. The biggest time sinks were parameter sweeps run before
step 5.

## 2. Before the first line of strategy

- **The released engine overrides everything you prepared.** Game-length caps, escalation schedules, the
  memory model, timing rules and failure semantics all differed from what was assumed beforehand
  [the prep documents assumed a shorter game and stateful bots; the kit had a longer game and
  stateless bots with explicit memory]. Re-derive every assumption from the engine source, not
  the docs.
- **Learn exactly what counts as a failure.** Here, a decision over the time limit silently spent
  a time bank, and only bank exhaustion counted as a failure. The official failure counter
  therefore hid slow decisions entirely. Find the gap between "what is penalized" and "what is
  reported", and measure the unreported part yourself.
- **Know the score, not the game.** Optimize the scoring rule (finishing points, payout curves,
  rank weights), not the in-game currency. Side prizes and secondary statistics change other
  entrants' behavior. Model that effect even if you don't chase them.
- **Submit something valid immediately.** A trivial legal bot tests the upload path and starts
  any submission cooldowns.

## 3. Build the harness first, and prove it

- **Use the official engine.** Write your own fast engine only if it matches the official one
  on seeded runs.
- **Validate bit for bit.** Run the official runner and your harness on the same seed with
  deterministic bots, and require identical per-seat results [matched exactly on 40 tables
  before any result was trusted].
- **Run bots in-process for throughput, but keep the wire format.** Serialize the state the way
  the platform does, validate replies with the platform's own parser, and truncate memory the way
  the platform does. In-process calling avoided one subprocess pair per bot per table.
- **Pair everything (common random numbers).** The candidate and the baseline play the same
  seeds, seats and deal order. Report the mean per-table difference, its standard error and
  a 95% CI.
- **Isolate every agent's randomness.** When several bots share one interpreter, they draw from
  one global random stream. Then any change in one bot shifts every other bot's luck and destroys
  the pairing. Give each (table, seat) its own seeded stream, including module-level
  random-number generators [this bug inflated the difference SD from 0 to about 24 points per
  table; it was found only by a null test].
- **Run null tests before trusting the harness:**
  - The same bot run twice must give a difference of exactly 0.
  - A pass-through wrapper around a bot must equal the bot.
  - If either fails, every comparison is noisier or wrong.
- **Put compute where the cores are.** Bulk simulation goes on the biggest machine available.
  Latency measurement goes only on production-like hardware, idle [build machine: 2 cores;
  laptop: 10, about 5x faster for bulk runs].

## 4. Build an opponent field that resembles the real one

- **Cover the space of plausible entrants, not your favorite archetypes:**
  - The unchanged starter template; many entrants submit light edits of it.
  - Simple rule bots across the passive/aggressive and tight/loose spectrum.
  - Bots that chase side objectives.
  - Stand-ins for broken entrants: bots that time out or crash, emulated deterministically by
    playing the platform's default action instead of actually being slow.
  - Bots that make the obvious mistake for this variant, e.g. ignoring a new rule.
  - Copies of your own champion (filler seats and imitators make this realistic).
  - At least one strong rival.
- **Write the strong rival blind:** from only the rules and the kit, with no knowledge of your
  strategy, a time box, and "write the best bot you can". It plays the way a competent rival
  team would, and it was the most informative opponent [its opening-phase module alone beat ours by
  3 points per table].
- **Keep field bots fast and failure-free,** and verify their behavior statistics, for example
  that the aggressive bot really is aggressive.
- **Refit the field to real data as soon as it exists.** Cluster real entrants by style, measure
  each style's share, and build field presets with those shares [the predicted field
  overestimated broken bots; the real field was dominated by moderately aggressive rule bots].
- **Keep several fields, including held-out ones.** A gain on the field you screened with often
  shrinks elsewhere [a tweak scored +2.3 on the screening field and +0.4 on the realistic one].

## 5. Evaluate like a scientist

- **Report uncertainty and sample size every time,** and say "unclear" when the CI spans zero.
  Never promote on a single small run.
- **Screen, then confirm on fresh seeds.** Rank many variants on a screening run, freeze one
  challenger, and confirm it on new seeds and a different field. Expect the confirmed effect to
  be smaller (winner's curse).
- **Watch for multiple comparisons.** Among 10 variants, one will look significant at 2 SE by
  chance.
- **A head-to-head league is the most discriminating single test** for several late candidates.
  Seat all of them at the same tables with a few reference bots [four builds over 3,000 tables
  separated cleanly: 16.4 / 14.3 / 13.3 / 13.1].
- **Nondeterministic opponents add noise.** A bot whose decisions depend on wall-clock time
  breaks perfect pairing. Note it, or replace it with a fixed-iteration version for tests.
- **Test the artifact you will upload,** not the development folder. Unpack the real zip, run the
  official checker on it, and play it from its packaged location. Multi-file bots fail in ways
  single files don't.

## 6. Diagnose before you tune

- **When a simple bot beats yours, find out why before changing anything.** Plausible stories
  are often wrong [the obvious explanation, a missing endgame module, was tested by grafting a
  simpler bot's endgame logic onto ours; it changed nothing].
- **Phase decomposition (swap one module at a time):**
  1. Build a hybrid that plays your bot except for one phase, taken from a donor bot.
  2. Query both bots on every turn so each keeps a consistent view of the game and its own memory;
     use only the chosen phase's action.
  3. Include a control hybrid that uses your bot for every phase. It must equal your bot exactly.
  4. Rank phases by the paired gain, then combine the winning modules [two swapped modules
     together were worth +6 to +7 points per table].
- **Structural changes beat parameter tweaks by an order of magnitude.** Replacing the weakest
  module was worth about 10x more than any amount of threshold tuning on the old core
  [+6.2 vs +0.5]. Tune only once the structure is right.
- **Don't polish rare situations while the common ones leak.** Several iterations refined
  responses to uncommon events while the bot's dominant behavior stayed unchanged [four releases,
  and the real-field style profile did not move].

## 7. Use real data aggressively

- **Real logs beat every prior.** Download them the moment they exist and build the parsing
  pipeline beforehand on the sample file.
- **Profile every entrant on behavior statistics:** frequencies of each action type, sizes,
  aggression, how often each gives up under pressure, and results by game stage. Then correlate
  those statistics with results across all entrants. What the winners do differently is
  usually visible within an hour.
- **Profile your own entry in every round.** It is the only proof that a release changed
  behavior. Your bot's real profile should also match its simulated profile, which checks
  simulator fidelity [it did, to within a few percent].
- **Convert population response rates into decision thresholds.** For each pressure action,
  measure how often the field gives up, and compare that with the indifference rate at which the
  action breaks even. Wherever the field gives up more often than break-even, apply pressure
  with any holding. Wherever it gives up less, apply pressure only with strength.
- **Separate observed response rates from realized results.** Realized gains mix in the strength
  of what players chose to act with (selection bias). Response rates are the cleaner signal for
  how much pressure is worth.
- **Split by the variables that change the decision:**
  - Number of opponents left to act.
  - Stake size relative to resources.
  - Public information already revealed.
  - Opponent style; this one sometimes turns out not to matter, which is itself useful.
- **Expect a population to be exploitable, not optimal.** In large multi-player fields of bots
  written in hours, a best response to the measured population beats equilibrium-style play.
  Use equilibrium reasoning for the baseline and for sanity bounds, then exploit measured
  deviations and blend toward the baseline when evidence is thin.

## 8. Engineering under a decision-time limit

- **Budget each decision well below the limit,** and measure the tail (p99.9 and max), not the
  median, on idle production-like hardware. Operating-system preemption makes long-running
  decisions fail occasionally even when their average is fine.
- **Do expensive work at import time:** tables, models and caches. Then run one warm-up decision,
  because lazy initialization on the first real decision is a guaranteed timeout. Freeze or
  disable garbage collection after building large tables.
- **Re-measure latency every release.** The tail grows as features are added [the slowest
  build's p99 reached half the budget]. Trim before adding more.
- **Treat state passing as part of the budget.** If the bot must carry its memory through the
  protocol, keep it small and parse it defensively. Truncated or corrupt memory must never
  crash the bot.
- **Never let an exception escape.** Wrap the decision in a fallback that returns a sensible legal
  action, and validate every action against the legal set before returning it.

## 9. Working in parallel

- **Split ownership by folder** (one workstream owns the bot and its candidates; another owns
  the harness, the field and the reports), and communicate through append-only files with
  numbered requests. This avoided merge conflicts entirely.
- **Verify that the other side can actually read your channel.** One workstream's environment
  could not reach the shared machine, so about 90 minutes of reports went unread and work was
  re-derived. Confirm the channel with a round trip early, and mirror it anywhere each side can
  read.
- **Under a deadline, answer with what you have and label the caveats,** then refine. A
  five-minute paired run on a crude field was enough to choose the first release.
- **Give independent tasks narrow briefs:** name the output files, a time box and what not to
  touch.
- **Reserve the contended machine.** Heavy simulations on a shared build machine distort
  latency measurements and slow everyone else's work.

## 10. Anti-patterns to avoid

- Sweeping parameters on a structurally weak bot.
- Promoting on a screening run without confirming on fresh seeds and a realistic field.
- Trusting a harness without null tests.
- Testing only against copies of yourself or the starter template.
- Building the field from guesses after real logs are available.
- Releasing without checking the actual artifact's legality and latency.
- Letting a plausible hypothesis drive work before a cheap test has falsified or confirmed it.

## 11. Checklist

**At the start**
- [ ] Read the engine source: state, actions, timing, failure accounting, scoring, and tie rules.
- [ ] Submit a trivial valid bot.
- [ ] Harness on the official engine, matching the official runner exactly on a seed.
- [ ] Per-agent random streams; null tests pass (identical runs give a difference of exactly 0).
- [ ] Isolated latency tool with tail metrics.

**Field**
- [ ] Template, rule bots across styles, side-objective hunters, broken-bot stand-ins, mistake
      bots, mirror copies, and a strong rival written blind.
- [ ] Presets refit to real style shares once logs exist; at least one held-out preset.

**Each candidate**
- [ ] Paired against the champion with CIs, on the screening field and then a fresh seed and
      field.
- [ ] Isolated latency (max, p99.9), zero failed decisions.
- [ ] The packaged artifact passes the official checker and plays from its packaged location.

**Each real round**
- [ ] Profile every entrant; correlate style with results.
- [ ] Profile your own entry and compare it with simulation.
- [ ] Measure population response rates against break-even thresholds; split by key variables.
- [ ] Turn the findings into the next structural change.
