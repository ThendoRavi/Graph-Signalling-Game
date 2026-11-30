"""Question 2 diagnostic: do K2,2 and K3,3 fail because both sides learn at once?

The first Family A run found that the equal-ratio graphs K2,2 and K3,3 miss their
ceiling of 1.0 in 16% and 23% of runs, even though a perfect convention exists. One
explanation (raised in the supervisor meeting of 24 Nov 2026) is non-stationarity:
signallers and guessers learn at the same time, so each side is chasing a partner
whose behaviour keeps changing.

This script trains three arms on the same graphs, seeds and schedule, all with the
independent architecture (one private network, buffer and optimiser per agent):

    both            every agent learns (identical to the first run's independent variant;
                    same seeds give bit-identical runs, so its results double as a check)
    guessers_only   signallers are FIXED to a perfect tracking code (signaller s relays
                    item s); only the guessers learn
    signallers_only guessers are FIXED to read their own light (guesser g says DOG when
                    light g is ON); only the signallers learn

If a one-sided arm reaches the ceiling (nearly) always while "both" does not, the
failures come from the two sides adapting to each other, not from either task being
hard to learn alone. Success is the exact greedy reward reaching 1.0, read from the
policy tables as in q2_family_a.py.

Stages: train, analyse, all (default). Results go to results/question2/nonstationarity/.
Env: GSG_NS_CONDITIONS (default A4,A7), GSG_NS_SEEDS (default 100), GSG_NS_ARMS,
GSG_WORKERS.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

# reuse the first run's schedule (fixed episode budgets) so "both" reproduces it exactly
os.environ.setdefault("GSG_Q2_SCHEDULE", "fixed")

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from gsg.agents.guesser import DeterministicGuesser
from gsg.agents.networks import GraphEncoding, SharedQNetwork
from gsg.agents.replay_buffer import ReplayBuffer
from gsg.agents.signaller import DeterministicSignaller
from gsg.algorithms.iql import IndependentIQLGuesser, IndependentIQLSignaller, train_step
from gsg.environment.pettingzoo_env import GraphSignallingParallelEnv
from gsg.evaluation.conventions import canonical_id, greedy_policy
from gsg.training.trainer import linear_epsilon, train_independent_iql

import q2_family_a as q2
from q1_hypothesis_tests_k22 import fisher_exact, holm, wilson

CONDS = os.environ.get("GSG_NS_CONDITIONS", "A4,A7").split(",")
ARMS = os.environ.get("GSG_NS_ARMS", "both,guessers_only,signallers_only").split(",")
NUM_SEEDS = int(os.environ.get("GSG_NS_SEEDS", 100))
WORKERS = int(os.environ.get("GSG_WORKERS") or os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
OUT_DIR = os.environ.get("GSG_NS_OUT") or os.path.join(HERE, "..", "results", "question2", "nonstationarity")
EPS = 1e-9


def tracking_partners(g: q2.Game):
    """Perfect tracking code for K_{n,n}: signaller s relays item s, guesser g copies light g."""
    worlds = list(itertools.product((0, 1), repeat=g.n))
    patterns = list(itertools.product((0, 1), repeat=g.m))
    signallers = {s: DeterministicSignaller({w: w[i] for w in worlds}) for i, s in enumerate(g.graph.signallers)}
    guessers = {x: DeterministicGuesser({p: p[i] for p in patterns}) for i, x in enumerate(g.graph.guessers)}
    s_ids = [sum(w[i] << k for k, w in enumerate(worlds)) for i in range(g.m)]
    g_ids = [sum(p[i] << k for k, p in enumerate(patterns)) for i in range(g.n)]
    return signallers, guessers, s_ids, g_ids


def train_one_side(env, g: q2.Game, learn: str, num_episodes: int, decay: int, seed: int, log_every: int, on_log):
    """Independent IQL for one role only; the other role plays the fixed tracking code.
    Mirrors train_independent_iql (same seeding, epsilon schedule, buffers, optimiser,
    batch size and learning rate) except that the fixed agents neither explore nor learn."""
    torch.manual_seed(seed)
    random.seed(seed)
    encoding = GraphEncoding.from_graph(env.graph)
    fixed_s, fixed_g, _s_ids, _g_ids = tracking_partners(g)
    learners, nets, buffers, optims = {}, {}, {}, {}
    if learn == "signallers":
        roles = list(env.graph.signallers)
        for s in roles:
            nets[s], buffers[s] = SharedQNetwork(encoding.input_dim, 2), ReplayBuffer(capacity=50_000)
            optims[s] = torch.optim.Adam(nets[s].parameters(), lr=1e-3)
            learners[s] = IndependentIQLSignaller(s, encoding, nets[s], buffers[s], epsilon=1.0)
        signallers, guessers = learners, fixed_g
    else:
        roles = list(env.graph.guessers)
        for x in roles:
            nets[x], buffers[x] = SharedQNetwork(encoding.input_dim, env.item_space.n), ReplayBuffer(capacity=50_000)
            optims[x] = torch.optim.Adam(nets[x].parameters(), lr=1e-3)
            learners[x] = IndependentIQLGuesser(x, encoding, nets[x], buffers[x], env.item_space.n, epsilon=1.0)
        signallers, guessers = fixed_s, learners
    for episode in range(num_episodes):
        epsilon = linear_epsilon(episode, decay)
        for agent in learners.values():
            agent.epsilon = epsilon
        env.run_episode(signallers, guessers)
        for k in roles:
            train_step(nets[k], buffers[k], optims[k], 64)
        if (episode + 1) % log_every == 0:
            on_log(episode + 1, signallers, guessers)
    return signallers, guessers


def run_one(job):
    label, arm, seed = job
    torch.set_num_threads(1)
    t0 = time.time()
    cond = q2.BY_LABEL[label]
    total, decay, every = q2.schedule(cond)
    g = q2.game(cond.m, cond.n)
    env = GraphSignallingParallelEnv(g.graph, seed=seed)
    _fs, _fg, track_s, track_g = tracking_partners(g)
    snaps = []

    def read(signallers, guessers):
        # act() draws random numbers even at epsilon 0, so the RNG state is restored
        py_state, torch_state = random.getstate(), torch.get_rng_state()
        try:
            s_ids = track_s if arm == "guessers_only" else [
                canonical_id(greedy_policy(signallers[s], 2, g.n), 2, 2, g.n) for s in g.graph.signallers]
            g_ids = track_g if arm == "signallers_only" else [
                canonical_id(greedy_policy(guessers[x], 2, g.m), 2, 2, g.m) for x in g.graph.guessers]
        finally:
            random.setstate(py_state)
            torch.set_rng_state(torch_state)
        return s_ids, g_ids

    def log(episode, signallers, guessers):
        s_ids, g_ids = read(signallers, guessers)
        snaps.append([episode, [str(x) for x in s_ids], [str(x) for x in g_ids], g.reward(s_ids, g_ids)])

    if arm == "both":
        train_independent_iql(env, num_episodes=total, epsilon_decay_episodes=decay, seed=seed, log_every=every,
                              on_log=lambda e, _r, _sn, _gn, s, x: log(e, s, x))
    else:
        train_one_side(env, g, "guessers" if arm == "guessers_only" else "signallers",
                       total, decay, seed, every, log)
    return dict(label=label, arm=arm, seed=seed, snaps=snaps, seconds=time.time() - t0)


def key(label, arm, seed):
    return f"{label}|{arm}|{seed}"


def load():
    path = os.path.join(OUT_DIR, "runs.jsonl")
    records = {}
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[key(rec["label"], rec["arm"], rec["seed"])] = rec
    return records


def train_stage():
    os.makedirs(OUT_DIR, exist_ok=True)
    done = load()
    jobs = [(c, a, s) for s in range(NUM_SEEDS) for c in CONDS for a in ARMS if key(c, a, s) not in done]
    print(f"TRAINING: {len(jobs)} runs to do, {len(done)} already finished, {WORKERS} workers", flush=True)
    for c in CONDS:
        cond = q2.BY_LABEL[c]
        total, decay, every = q2.schedule(cond)
        print(f"  {c} {cond.name}: {total} episodes, epsilon decay {decay}, snapshot every {every}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool, \
            open(os.path.join(OUT_DIR, "runs.jsonl"), "a", encoding="utf-8") as out:
        futures = {pool.submit(run_one, j): j for j in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                rec = future.result()
            except Exception:
                print(f"  FAILED {futures[future]}\n{traceback.format_exc()}", flush=True)
                continue
            out.write(json.dumps(rec, separators=(",", ":")) + "\n")
            out.flush()
            if i % max(1, len(jobs) // 100) == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  [{i}/{len(jobs)}] {rec['label']} {rec['arm']} seed {rec['seed']} R={rec['snaps'][-1][3]:.3f} "
                      f"elapsed {el / 60:.1f} min, about {el / i * (len(jobs) - i) / 60:.0f} min left", flush=True)


def analyse_stage():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    records = load()
    print("\n" + "=" * 78)
    print("NON-STATIONARITY DIAGNOSTIC: one side fixed to a perfect tracking code vs both sides learning")
    print("Success = exact greedy reward 1.0 at the end of training. Wilson 95% intervals; Fisher exact tests")
    print("of each one-sided arm against 'both' (Holm-adjusted within each graph).")
    print("=" * 78)
    rows = []
    fig, axes = plt.subplots(1, len(CONDS), figsize=(5.2 * len(CONDS), 3.6), squeeze=False)
    for ci, c in enumerate(CONDS):
        cond = q2.BY_LABEL[c]
        total, decay, every = q2.schedule(cond)
        print(f"\n{c} {cond.name}: {total} episodes, epsilon decay {decay}")
        res = {}
        for arm in ARMS:
            runs = [records[key(c, arm, s)] for s in range(NUM_SEEDS) if key(c, arm, s) in records]
            if not runs:
                continue
            final = [r["snaps"][-1][3] for r in runs]
            k, n = sum(f >= 1 - EPS for f in final), len(runs)
            lo, hi = wilson(k, n)
            first = [next((e for e, _s, _g, rw in r["snaps"] if rw >= 1 - EPS), None) for r in runs]
            first = [x for x in first if x is not None]
            bands = Counter(round(f, 4) for f in final)
            res[arm] = (k, n)
            print(f"  {arm:16s}: {k}/{n} = {100 * k / n:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]  mean R {np.mean(final):.4f}  "
                  f"median first episode at 1.0: {np.median(first) if first else float('nan'):.0f}")
            print("                    final reward bands: " + "  ".join(f"{b:.4f}: {m}" for b, m in sorted(bands.items(), reverse=True)))
            rows.append([c, cond.name, arm, k, n, k / n, lo, hi, float(np.mean(final))])
            share = [np.mean([r["snaps"][i][3] >= 1 - EPS for r in runs]) for i in range(len(runs[0]["snaps"]))]
            episodes = [x[0] for x in runs[0]["snaps"]]
            axes[0][ci].plot(episodes, share, label=arm.replace("_", " "), lw=1.6)
        if "both" in res:
            tests = {}
            for arm in ARMS:
                if arm != "both" and arm in res:
                    (a, na), (b, nb) = res[arm], res["both"]
                    tests[arm] = fisher_exact(a, na - a, b, nb - b)
            if tests:
                adj = holm(tests)
                print("  vs both (Fisher, Holm): " + ", ".join(f"{arm} p = {adj[arm]:.3g}" for arm in tests))
        ax = axes[0][ci]
        ax.axvline(decay, color="#8f8e88", lw=0.8, ls="--")
        ax.set_title(f"{cond.name}: share of runs at the optimum", fontsize=10)
        ax.set_xlabel("episode")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, "figures", "one_sided_vs_joint.png"), dpi=150)
    with open(os.path.join(OUT_DIR, "summary.csv"), "w", encoding="utf-8", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["condition", "graph", "arm", "successes", "runs", "rate", "ci_low", "ci_high", "mean_reward"])
        w.writerows(rows)
    print(f"\nwritten: {os.path.normpath(OUT_DIR)}/summary.csv and figures/one_sided_vs_joint.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("train", "analyse", "all"), default="all")
    stage = parser.parse_args().stage
    for c in CONDS:
        cond = q2.BY_LABEL[c]
        if cond.m != cond.n:
            raise SystemExit(f"{c} {cond.name}: this diagnostic needs K_(n,n) (a perfect tracking partner exists)")
    print(f"conditions {CONDS}; arms {ARMS}; seeds 0..{NUM_SEEDS - 1}; output {os.path.normpath(OUT_DIR)}", flush=True)
    if stage in ("train", "all"):
        train_stage()
    if stage in ("analyse", "all"):
        analyse_stage()


if __name__ == "__main__":
    main()
