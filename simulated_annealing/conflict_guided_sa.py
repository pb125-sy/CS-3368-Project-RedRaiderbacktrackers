"""
Conflict-Guided Simulated Annealing (final model)
Author: Akaela Espina

Changes from the interim model (simulated_annealing.py):
  1. Conflict-guided course selection (from min-conflicts, Minton et al. 1992):
     most moves pick a course that is in a hard clash, or, once the timetable
     is clash-free, the worst of a few sampled courses by soft penalty,
     instead of a random course.
  2. Best-of-k value selection: the chosen course is moved to the best of k
     sampled (room, slot) values. Annealing's stochastic acceptance
     exp(-delta / T) still decides whether the move is taken.
  3. Delta evaluation: a move is scored by recomputing only the cost terms
     that involve the moved course(s), instead of re-scoring the whole
     timetable. Every final score is re-checked with the shared evaluate().
  4. Size-scaled cooling: moves per temperature = moves_per_course x number
     of courses, so larger instances get proportionally more search.

Unchanged from the interim model: shared scheduler_core.py state and cost,
same starting timetables per seed, automatic starting temperature
(about 80% of uphill moves accepted at first), geometric cooling.

Usage (from the repo top folder):
    python simulated_annealing/conflict_guided_sa.py
    python simulated_annealing/conflict_guided_sa.py --scales small --runs 1
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent      # simulated_annealing/
REPO_ROOT = SCRIPT_DIR.parent                       # repo top folder
sys.path.insert(0, str(REPO_ROOT))                  # so "src" is found from anywhere
sys.path.insert(0, str(SCRIPT_DIR))                 # so min_conflicts is found too

from src.scheduler_core import load_instance, create_initial_state
from min_conflicts import LocalCost, conflicted_courses, HARD_WEIGHT


class Move:
    """A proposed change: a list of (course, old value, new value), applied in order."""
    __slots__ = ("changes", "d_hard", "d_soft")

    def __init__(self, changes, d_hard, d_soft):
        self.changes, self.d_hard, self.d_soft = changes, d_hard, d_soft

    @property
    def delta(self):
        return self.d_hard * HARD_WEIGHT + self.d_soft


class ConflictGuidedNeighborhood:
    def __init__(self, problem, rng, guided_prob=0.7, k_values=10, soft_tournament=3):
        self.rng = rng
        self.local = LocalCost(problem)
        self.courses = problem["courses"]
        self.rooms = problem["rooms"]
        self.course_ids = list(self.courses)
        self.slot_ids = list(problem["timeslots"])
        self.guided_prob = guided_prob
        self.k_values = k_values
        self.soft_tournament = soft_tournament
        self.values = {c_id: [(r_id, t) for r_id, r in self.rooms.items()
                              if r["capacity"] >= c["enrollment"] for t in self.slot_ids]
                       for c_id, c in self.courses.items()}
        self.evaluated = 0                                    # candidate states scored

    # ---- delta of moving ONE course, given the current assignments ----
    def _delta_one(self, assign, c_id, new):
        ctx = self.local.context(assign, c_id)
        h0, s0 = self.local.cost(c_id, assign[c_id], ctx)
        h1, s1 = self.local.cost(c_id, new, ctx)
        return h1 - h0, s1 - s0

    def _pick_guided_course(self, assign, hard):
        if hard > 0:
            bad = conflicted_courses(assign, self.courses)
            if bad:
                return self.rng.choice(bad)
        # clash-free: worst of a few sampled courses by their own cost terms
        best_c, best_cost = None, -1
        for c_id in self.rng.sample(self.course_ids, self.soft_tournament):
            ctx = self.local.context(assign, c_id)
            h, s = self.local.cost(c_id, assign[c_id], ctx)
            cost = h * HARD_WEIGHT + s
            if cost > best_cost:
                best_c, best_cost = c_id, cost
        return best_c

    def _guided_move(self, assign, hard):
        c_id = self._pick_guided_course(assign, hard)
        old = assign[c_id]
        ctx = self.local.context(assign, c_id)
        h0, s0 = self.local.cost(c_id, old, ctx)
        options = self.values[c_id]
        candidates = self.rng.sample(options, min(self.k_values, len(options)))
        best, best_cost = [], None
        for v in candidates:
            if v == old:
                continue
            h, s = self.local.cost(c_id, v, ctx)
            self.evaluated += 1
            cost = h * HARD_WEIGHT + s
            if best_cost is None or cost < best_cost:
                best, best_cost = [(v, h, s)], cost
            elif cost == best_cost:
                best.append((v, h, s))
        if not best:
            return None
        v, h, s = self.rng.choice(best)
        return Move([(c_id, old, v)], h - h0, s - s0)

    def _random_reassign(self, assign):
        c_id = self.rng.choice(self.course_ids)
        old = assign[c_id]
        v = self.rng.choice(self.values[c_id])
        if v == old:
            return None
        dh, ds = self._delta_one(assign, c_id, v)
        self.evaluated += 1
        return Move([(c_id, old, v)], dh, ds)

    def _random_swap(self, assign):
        a, b = self.rng.sample(self.course_ids, 2)
        va, vb = assign[a], assign[b]
        if va == vb:
            return None
        if (self.rooms[vb[0]]["capacity"] < self.courses[a]["enrollment"]
                or self.rooms[va[0]]["capacity"] < self.courses[b]["enrollment"]):
            return None
        # exact delta: apply a's change, score b's change on top, then undo
        dh1, ds1 = self._delta_one(assign, a, vb)
        assign[a] = vb
        dh2, ds2 = self._delta_one(assign, b, va)
        assign[a] = va
        self.evaluated += 1
        return Move([(a, va, vb), (b, vb, va)], dh1 + dh2, ds1 + ds2)

    def sample(self, assign, hard):
        for _ in range(20):
            if self.rng.random() < self.guided_prob:
                m = self._guided_move(assign, hard)
            elif self.rng.random() < 0.5:
                m = self._random_reassign(assign)
            else:
                m = self._random_swap(assign)
            if m is not None:
                return m
        return None


def initial_temperature(assign, hard, neighborhood, samples=200, accept_prob=0.8):
    uphill = []
    for _ in range(samples):
        m = neighborhood.sample(assign, hard)
        if m is not None and m.delta > 0:
            uphill.append(m.delta)
    if not uphill:
        return 1.0
    return -(sum(uphill) / len(uphill)) / math.log(accept_prob)


def conflict_guided_sa(problem, seed=42, alpha=0.95, moves_per_course=20, t_min=0.01,
                       guided_prob=0.7, k_values=10, max_iters=2_000_000,
                       time_limit=300.0, history_every=500):
    start = time.perf_counter()
    state = create_initial_state(problem, seed=seed)      # same start as the interim model
    rng = random.Random(seed + 30_000)
    nb = ConflictGuidedNeighborhood(problem, rng, guided_prob=guided_prob, k_values=k_values)
    assign = state.assignments                              # edited in place

    total, hard, soft = state.evaluate()
    initial = (total, hard, soft)
    best = (total, hard, soft)
    best_assign = dict(assign)

    iters_per_temp = moves_per_course * len(problem["courses"])   # size-scaled cooling
    T = initial_temperature(assign, hard, nb)
    T0 = T
    iters = accepted = uphill_accepted = 0
    history = [(0, total, hard, soft, T)]
    stop_reason = "t_min"

    while T > t_min:
        for _ in range(iters_per_temp):
            m = nb.sample(assign, hard)
            iters += 1
            if m is not None:
                d = m.delta
                if d <= 0 or rng.random() < math.exp(-d / T):
                    for c_id, _, new in m.changes:
                        assign[c_id] = new
                    hard += m.d_hard
                    soft += m.d_soft
                    total = hard * HARD_WEIGHT + soft
                    accepted += 1
                    if d > 0:
                        uphill_accepted += 1
                    if total < best[0]:
                        best, best_assign = (total, hard, soft), dict(assign)
            if iters % history_every == 0:
                history.append((nb.evaluated, best[0], best[1], best[2], T))
            if iters >= max_iters:
                stop_reason = "max_iters"
                break
            if time.perf_counter() - start > time_limit:
                stop_reason = "time_limit"
                break
        if stop_reason != "t_min":
            break
        T *= alpha                                          # geometric cooling

    history.append((nb.evaluated, best[0], best[1], best[2], T))
    state.assignments = best_assign
    check = state.evaluate()                                # full re-score as a safety check
    assert check == best, f"delta cost drifted from evaluate(): {check} vs {best}"
    return {
        "best_total": best[0], "best_hard": best[1], "best_soft": best[2],
        "feasible": best[1] == 0,
        "initial_total": initial[0], "initial_hard": initial[1], "initial_soft": initial[2],
        "iterations": iters, "states_evaluated": nb.evaluated,
        "accepted": accepted, "uphill_accepted": uphill_accepted,
        "iters_per_temp": iters_per_temp, "T0": T0, "stop_reason": stop_reason,
        "runtime_s": time.perf_counter() - start, "history": history,
    }


def main():
    p = argparse.ArgumentParser(description="Conflict-guided simulated annealing (final model)")
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data"))
    p.add_argument("--out-dir", default=str(SCRIPT_DIR / "results"))
    p.add_argument("--scales", nargs="+", default=["small", "medium", "large"])
    p.add_argument("--runs", type=int, default=5, help="runs per instance (seeds 100, 101, ...)")
    p.add_argument("--alpha", type=float, default=0.95, help="geometric cooling rate")
    p.add_argument("--moves-per-course", type=int, default=20,
                   help="moves per temperature = this x number of courses")
    p.add_argument("--guided-prob", type=float, default=0.7,
                   help="share of moves that are conflict-guided (rest are random)")
    p.add_argument("--k-values", type=int, default=10, help="values sampled per guided move")
    p.add_argument("--t-min", type=float, default=0.01)
    p.add_argument("--time-limit", type=float, default=300.0, help="seconds per run")
    args = p.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for s in args.scales for f in data_dir.glob(f"{s}_seed*.json"))
    if not files:
        raise SystemExit(f"No instance files found in {data_dir}.")

    fields = ["instance", "scale", "run_seed", "initial_total", "initial_hard", "initial_soft",
              "best_total", "best_hard", "best_soft", "feasible", "iterations",
              "states_evaluated", "accepted", "uphill_accepted", "iters_per_temp", "T0",
              "stop_reason", "runtime_s"]
    rows, histories = [], {}
    for f in files:
        problem = load_instance(str(f))
        scale = problem["metadata"].get("scale", f.stem.split("_")[0])
        for run in range(args.runs):
            seed = 100 + run                                  # same seeds as the interim model
            r = conflict_guided_sa(problem, seed=seed, alpha=args.alpha,
                                   moves_per_course=args.moves_per_course, t_min=args.t_min,
                                   guided_prob=args.guided_prob, k_values=args.k_values,
                                   time_limit=args.time_limit)
            row = {k: r[k] for k in fields if k in r}
            row.update(instance=f.stem, scale=scale, run_seed=seed,
                       T0=round(r["T0"], 2), runtime_s=round(r["runtime_s"], 3))
            rows.append(row)
            histories[f"{f.stem}_run{seed}"] = r["history"]
            print(f"{f.stem:20s} seed={seed}  hard {r['initial_hard']:>3} -> {r['best_hard']:<3} "
                  f"soft {r['initial_soft']:>4} -> {r['best_soft']:<4} "
                  f"iters={r['iterations']:>7}  {r['runtime_s']:.1f}s  ({r['stop_reason']})")

    with open(out_dir / "cgsa_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "cgsa_history.json", "w") as fh:
        json.dump(histories, fh)

    print("\nSummary (mean over all instances and runs)")
    print(f"{'scale':8s} {'feasible %':>10s} {'soft':>7s} {'iters':>9s} {'time s':>8s}")
    for s in args.scales:
        rs = [r for r in rows if r["scale"] == s]
        if rs:
            n = len(rs)
            print(f"{s:8s} {100 * sum(r['feasible'] for r in rs) / n:10.0f} "
                  f"{sum(r['best_soft'] for r in rs) / n:7.1f} "
                  f"{sum(r['iterations'] for r in rs) / n:9.0f} "
                  f"{sum(r['runtime_s'] for r in rs) / n:8.2f}")
    print(f"\nWrote {out_dir / 'cgsa_results.csv'} and {out_dir / 'cgsa_history.json'}")


if __name__ == "__main__":
    main()
