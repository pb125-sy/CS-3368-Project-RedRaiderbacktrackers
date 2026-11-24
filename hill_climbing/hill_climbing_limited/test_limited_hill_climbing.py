"""Search tests; add --compare for timings, --full --time-limit 300 for all 75 pairs.
Uses Python 3.12+ to parse the unchanged GitHub baseline.
"""
import argparse
import ast
import json
import time
from pathlib import Path
from hill_climbing_limited import DATA_DIR, hill_climbing_limited
from src.scheduler_core import create_initial_state, load_instance
import unittest
import sys


def load_baseline():
    # Load the exact original function without its optional matplotlib import
    # or its main block (which writes the original result filenames).
    path = Path(__file__).resolve().parent.parent / 'hill_climbing.py'
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'hill_climbing')
    namespace = {'time': time}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['hill_climbing']


def compare_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--time-limit', type=float, default=3)
    parser.add_argument('--full', action='store_true', help='All 15 instances, search seeds 100–104 (75 pairs)')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('limited_comparison.json'))
    args = parser.parse_args()
    baseline = load_baseline()
    paths = sorted(DATA_DIR.glob('*.json')) if args.full else [DATA_DIR / f'{scale}_seed42.json' for scale in ('small', 'medium', 'large')]
    rows = []
    for path in paths:
        for seed in (range(100, 105) if args.full else [100]):
            start = create_initial_state(load_instance(path), seed)
            old_state, old = baseline(start.copy(), args.time_limit)
            new_state, new = hill_climbing_limited(start.copy(), args.time_limit)
            assert new_state.evaluate() == (new['cost_history'][-1], new['best_hard'], new['best_soft'])
            complete = old['stop_reason'] == new['stop_reason'] == 'No better neighbor'
            if complete:
                assert old['cost_history'] == new['cost_history']
                assert old_state.assignments == new_state.assignments
            rows.append(dict(instance=path.name, seed=seed, time_limit=args.time_limit,
                             baseline=old, limited=new, both_completed=complete))
            args.output.write_text(json.dumps(rows, indent=2) + '\n')
            print(f"{path.name} seed={seed}: baseline={old['cost_history'][-1]} ({old['seconds']:.3f}s), limited={new['cost_history'][-1]} ({new['seconds']:.3f}s), both_completed={complete}", flush=True)


class LimitedHillClimbingTests(unittest.TestCase):
    def test_complete_search_and_zero_time(self):
        state = create_initial_state(load_instance(DATA_DIR / 'small_seed42.json'), 42)
        original = state.assignments.copy()
        final, results = hill_climbing_limited(state, 30)
        self.assertEqual(state.assignments, original)
        self.assertEqual(final.evaluate(), (93, 0, 93))
        self.assertEqual(results['stop_reason'], 'No better neighbor')
        for _, neighbor in final.get_neighbors():
            self.assertGreaterEqual(neighbor.evaluate()[0], 93)
        final, results = hill_climbing_limited(state, 0)
        self.assertEqual(final.assignments, original)
        self.assertEqual(results['steps'], 0)
        self.assertEqual(results['stop_reason'], 'Time limit')

    def test_matches_github_baseline(self):
        state = create_initial_state(load_instance(DATA_DIR / 'small_seed42.json'), 100)
        old_state, old = load_baseline()(state.copy(), 30)
        new_state, new = hill_climbing_limited(state.copy(), 30)
        self.assertEqual(old['stop_reason'], 'No better neighbor')
        self.assertEqual(new['stop_reason'], 'No better neighbor')
        self.assertEqual(old['cost_history'], new['cost_history'])
        self.assertEqual(old_state.assignments, new_state.assignments)
        self.assertEqual(old['neighbors_checked'], new['neighbors_checked'])


if __name__ == '__main__':
    if '--compare' in sys.argv:
        sys.argv.remove('--compare')
        compare_main()
    else:
        unittest.main()
