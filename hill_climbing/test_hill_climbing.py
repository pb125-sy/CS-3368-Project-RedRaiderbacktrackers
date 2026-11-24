import unittest
import ast
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from src import scheduler_core
DATA_DIR = REPO_ROOT / 'data'

# Load the unchanged search function without importing optional plotting tools.
# Python 3.12+ is required to parse the original GitHub source.
source = Path(__file__).with_name('hill_climbing.py')
tree = ast.parse(source.read_text())
function = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == 'hill_climbing')
namespace = {'time': time}
exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
hill_climbing = namespace['hill_climbing']


class ExampleState:
    def __init__(self, name):
        self.name = name

    def evaluate(self):
        costs = {"start": 10, "okay": 8, "best": 2, "equal": 2}
        return costs[self.name], 0, 0

    def get_neighbors(self):
        if self.name == "start":
            return [(None, ExampleState("okay")), (None, ExampleState("best"))]
        if self.name == "best":
            return [(None, ExampleState("equal")), (None, ExampleState("start"))]
        return []


class TestHillClimbing(unittest.TestCase):
    def test_best_move(self):
        state, results = hill_climbing(ExampleState("start"))
        self.assertEqual(state.name, "best")
        self.assertEqual(results["steps"], 1)

    def test_equal_and_worse_moves(self):
        state, results = hill_climbing(ExampleState("best"))
        self.assertEqual(state.name, "best")
        self.assertEqual(results["steps"], 0)

    def test_time_limit(self):
        state, results = hill_climbing(ExampleState("start"), 0)
        self.assertEqual(state.name, "start")
        self.assertEqual(results["stop_reason"], "Time limit")

    def test_real_data(self):
        problem = scheduler_core.load_instance(DATA_DIR / "small_seed42.json")
        start = scheduler_core.create_initial_state(problem, seed=42)
        original = start.assignments.copy()
        state, results = hill_climbing(start, 30)
        self.assertEqual(start.assignments, original)
        self.assertEqual(set(state.assignments), set(problem["courses"]))
        self.assertEqual(state.evaluate(), (93, 0, 93))
        self.assertEqual(results["stop_reason"], "No better neighbor")
        history = results["cost_history"]
        for i in range(1, len(history)):
            self.assertLess(history[i], history[i - 1])
        for move, neighbor in state.get_neighbors():
            self.assertGreaterEqual(neighbor.evaluate()[0], 93)


if __name__ == "__main__":
    unittest.main()
