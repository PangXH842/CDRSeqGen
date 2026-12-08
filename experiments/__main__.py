"""Entry point for `python -m experiments` (invoked by `experiments/run.sh`)."""
from .cli import main

if __name__ == '__main__':
    raise SystemExit(main())
