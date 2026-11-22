"""Minimal smoke test for the official ESA SpOC2 constellations evaluator.

Confirms that the official, unmodified evaluator (evaluator/constellations_udp.py)
can be imported and executed successfully in the current environment. This is a
sanity check only - it does not validate optimizer behavior and does not modify
the evaluator or the rover dataset in any way.

Run from the project root, with the `spoc2-constellations` conda environment's
Library\\bin on PATH (see docs/ENVIRONMENT_SETUP.md):

    python validation/test_evaluator.py
"""
import os
import sys

# Ensure the project root (parent of this validation/ folder) is on sys.path,
# regardless of how this script is invoked, so the evaluator package resolves.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from evaluator.constellations_udp import udp


def main():
    try:
        x = udp.example()
        f1, f2, c1, c2 = udp.pretty(x)
    except Exception as exc:
        print("RESULT: FAILURE - evaluator raised an exception during execution.")
        print(f"  {type(exc).__name__}: {exc}")
        return 1

    print("=" * 60)
    print("Objective 1 (average communications cost):      ", f1)
    print("Objective 2 (infrastructure cost):               ", f2)
    print("Constraint 1 (rover separation, feasible if <=0):", c1)
    print("Constraint 2 (satellite separation, feasible if <=0):", c2)
    print("=" * 60)

    feasible = (c1 <= 0) and (c2 <= 0)
    print(f"Example chromosome feasible: {feasible}")
    print("RESULT: SUCCESS - evaluator imported and executed without errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
