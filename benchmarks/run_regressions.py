"""Run tracked regression modules, excluding untracked historical adapter tests."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import unittest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=Path('regression-report.json'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'tests'))
    manifest = json.loads((Path(__file__).with_name('reference-tests.json')).read_text())
    suite = unittest.TestSuite()
    for module in manifest['modules']:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(module))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    report = dict(tests=result.testsRun, failures=[test.id() for test, _ in result.failures],
                  errors=[test.id() for test, _ in result.errors],
                  skipped=[dict(test=test.id(), reason=reason) for test, reason in result.skipped])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    return not result.wasSuccessful()

if __name__ == '__main__':
    raise SystemExit(main())
