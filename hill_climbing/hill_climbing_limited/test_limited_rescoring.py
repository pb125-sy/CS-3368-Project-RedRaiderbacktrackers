import random
import unittest
from hill_climbing_limited import DATA_DIR, LimitedScorer, iter_moves, hill_climbing_limited
from src.scheduler_core import create_initial_state, load_instance


class LimitedRescoringTests(unittest.TestCase):
    def test_all_instances_and_accumulated_moves(self):
        rng = random.Random(51)
        for path in sorted(DATA_DIR.glob('*.json')):
            state = create_initial_state(load_instance(path), 100)
            scorer = LimitedScorer(state)
            # Sequential accepted moves expose stale totals or group membership.
            for _ in range(20):
                changes = rng.choice(list(iter_moves(state)))
                original = state.assignments.copy()
                score = scorer.evaluate_move(changes)
                self.assertEqual(state.assignments, original)
                candidate = state.copy()
                candidate.assignments.update(changes)
                self.assertEqual(score, candidate.evaluate(), (path.name, changes))
                scorer.apply(changes, score)
                self.assertEqual(scorer.score, state.evaluate())

    def test_entire_small_neighborhood_and_order(self):
        state = create_initial_state(load_instance(DATA_DIR / 'small_seed42.json'), 42)
        scorer = LimitedScorer(state)
        moves = list(iter_moves(state))
        neighbors = state.get_neighbors()
        self.assertEqual(len(moves), len(neighbors))
        for changes, (_, neighbor) in zip(moves, neighbors):
            expected = state.assignments | changes
            self.assertEqual(expected, neighbor.assignments)
            self.assertEqual(scorer.evaluate_move(changes), neighbor.evaluate())

    def test_capacity_and_custom_weight(self):
        state = create_initial_state(load_instance(DATA_DIR / 'small_seed42.json'), 42)
        scorer = LimitedScorer(state, 17)
        cid = next(iter(state.assignments))
        for rid in state.problem['rooms']:
            for tid in state.problem['timeslots']:
                changes = {cid: (rid, tid)}
                candidate = state.copy()
                candidate.assignments.update(changes)
                self.assertEqual(scorer.evaluate_move(changes), candidate.evaluate(17))



if __name__ == '__main__':
    unittest.main()
