"""Steepest hill climbing with exact, affected-constraint rescoring.

The original scheduler_core.py and hill_climbing.py are unchanged.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.scheduler_core import load_instance, create_initial_state

DATA_DIR = REPO_ROOT / 'data'


class LimitedScorer:
    def __init__(self, state, hardweight=10000):
        self.state = state
        self.hardweight = hardweight
        self.score = state.evaluate(hardweight)
        self.cohorts = defaultdict(list)
        self.instructors = defaultdict(list)
        for cid in state.assignments:
            course = state.problem['courses'][cid]
            self.cohorts[course['student_cohort']].append(cid)
            self.instructors[course['instructor_id']].append(cid)

    def affected(self, changes):
        """Count each affected pair once and rescore only affected groups."""
        state = self.state
        assignments = state.assignments
        courses, rooms, slots = (state.problem[k] for k in ('courses', 'rooms', 'timeslots'))
        changed = set(changes)
        hard = soft = 0
        seen = set()
        for cid in changes:
            room, slot = assignments[cid]
            course = courses[cid]
            hard += rooms[room]['capacity'] < course['enrollment']
            soft += 5 * (slot not in course['preferred_slots'])
            soft += 4 * (slots[slot]['day_group'] not in course['preferred_days'])
            soft += 3 * bool(slots[slot]['is_undesirable'])
            for other, (other_room, other_slot) in assignments.items():
                if other == cid:
                    continue
                if other in changed:
                    pair = frozenset((cid, other))
                    if pair in seen:
                        continue
                    seen.add(pair)
                if slot == other_slot:
                    hard += room == other_room
                    hard += course['instructor_id'] == courses[other]['instructor_id']
                    hard += course['student_cohort'] == courses[other]['student_cohort']
        for cohort in {courses[c]['student_cohort'] for c in changes}:
            for day in ('MWF', 'TR'):
                orders = sorted(slots[assignments[c][1]]['slot_order']
                                for c in self.cohorts[cohort]
                                if slots[assignments[c][1]]['day_group'] == day)
                soft += 5 * sum(b - a > 1 for a, b in zip(orders, orders[1:]))
        for instructor in {courses[c]['instructor_id'] for c in changes}:
            for day in ('MWF', 'TR'):
                buildings = {rooms[assignments[c][0]]['building']
                             for c in self.instructors[instructor]
                             if slots[assignments[c][1]]['day_group'] == day}
                soft += 4 * (len(buildings) > 1)
        return hard, soft

    def evaluate_move(self, changes):
        before_h, before_s = self.affected(changes)
        original = {c: self.state.assignments[c] for c in changes}
        try:
            self.state.assignments.update(changes)
            after_h, after_s = self.affected(changes)
        finally:
            self.state.assignments.update(original)
        hard = self.score[1] + after_h - before_h
        soft = self.score[2] + after_s - before_s
        return hard * self.hardweight + soft, hard, soft

    def apply(self, changes, score):
        self.state.assignments.update(changes)
        self.score = score


def iter_moves(state):
    """Yield the original neighborhood in the original order, without copies."""
    rooms = state.problem['rooms']
    courses = state.problem['courses']
    assignments = state.assignments
    occupied = set(assignments.values())
    for cid, current in assignments.items():
        for rid, room in rooms.items():
            if room['capacity'] < courses[cid]['enrollment']:
                continue
            for tid in state.problem['timeslots']:
                if (rid, tid) != current and (rid, tid) not in occupied:
                    yield {cid: (rid, tid)}
    ids = list(assignments)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if (rooms[assignments[b][0]]['capacity'] >= courses[a]['enrollment']
                    and rooms[assignments[a][0]]['capacity'] >= courses[b]['enrollment']):
                yield {a: assignments[b], b: assignments[a]}


def hill_climbing_limited(state, time_limit=300):
    start = time.perf_counter()
    state = state.copy()
    scorer = LimitedScorer(state)
    initial = scorer.score
    history = [initial[0]]
    checked = steps = 0
    reason = 'Time limit'
    while time.perf_counter() - start < time_limit:
        best_move = None
        best_score = scorer.score
        for changes in iter_moves(state):
            if time.perf_counter() - start >= time_limit:
                break
            score = scorer.evaluate_move(changes)
            checked += 1
            if score[0] < best_score[0]:
                best_move, best_score = changes, score
        if time.perf_counter() - start >= time_limit:
            break
        if best_move is None:
            reason = 'No better neighbor'
            break
        scorer.apply(best_move, best_score)
        steps += 1
        history.append(best_score[0])
    return state, dict(steps=steps, initial_score=initial[0], initial_hard=initial[1],
                       initial_soft=initial[2], is_feasible=scorer.score[1] == 0,
                       best_hard=scorer.score[1], best_soft=scorer.score[2],
                       neighbors_checked=checked, seconds=time.perf_counter() - start,
                       stop_reason=reason, cost_history=history)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance', type=Path, default=DATA_DIR / 'small_seed42.json')
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--time-limit', type=float, default=300)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'limited_result.json')
    args = parser.parse_args()
    state = create_initial_state(load_instance(args.instance), args.seed)
    final, results = hill_climbing_limited(state, args.time_limit)
    results.update(instance=str(args.instance), seed=args.seed, time_limit=args.time_limit)
    args.output.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))
