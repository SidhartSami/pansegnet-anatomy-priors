"""Minimal test runner (pytest is not installed on the server). Usage: python run_all.py [module ...]
Prints PASS/FAIL per test, exits non-zero on any failure."""
import importlib
import sys
import time
import traceback

mods = sys.argv[1:] or ['test_partial_loss', 'test_sampling', 'test_renderer']
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
fails = 0
total = 0
for m in mods:
    mod = importlib.import_module(m)
    for name in sorted(n for n in dir(mod) if n.startswith('test_')):
        total += 1
        t0 = time.time()
        try:
            getattr(mod, name)()
            print(f'PASS {m}.{name} ({time.time() - t0:.1f}s)', flush=True)
        except Exception:
            fails += 1
            print(f'FAIL {m}.{name}', flush=True)
            traceback.print_exc()
print(f'\n{total - fails}/{total} tests passed', flush=True)
sys.exit(1 if fails else 0)
