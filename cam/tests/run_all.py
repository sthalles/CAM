"""Run the full OT-CAM unit test suite with pytest when available, or stdlib discovery otherwise.

This ensures remote environments without pytest (e.g., Fox `pt2`) still execute every
`test_*` function across every `cam/tests/test_*.py` module rather than a hand-maintained subset.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import tempfile
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = Path(__file__).resolve().parent


def _run_with_stdlib() -> int:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    test_files = sorted(TESTS_DIR.glob("test_*.py"))
    passed = 0
    failed = 0

    for test_file in test_files:
        module_name = f"cam.tests.{test_file.stem}"
        module = importlib.import_module(module_name)
        test_fns = [
            (name, obj)
            for name, obj in inspect.getmembers(module, inspect.isfunction)
            if name.startswith("test_") and obj.__module__ == module.__name__
        ]
        for name, fn in test_fns:
            sig = inspect.signature(fn)
            try:
                if "tmp_path" in sig.parameters:
                    with tempfile.TemporaryDirectory(prefix=f"cam_test_{name}_") as td:
                        fn(Path(td))
                else:
                    fn()
                passed += 1
                print(f"PASS: {test_file.stem}::{name}")
            except Exception:
                failed += 1
                print(f"FAIL: {test_file.stem}::{name}", file=sys.stderr)
                traceback.print_exc()

    print(f"\nSummary: {passed} passed, {failed} failed across {len(test_files)} test modules.")
    return 1 if failed else 0


def main() -> int:
    try:
        import pytest  # type: ignore[import-not-found]
    except ImportError:
        return _run_with_stdlib()
    return int(pytest.main(["-q", str(TESTS_DIR)]))


if __name__ == "__main__":
    raise SystemExit(main())
