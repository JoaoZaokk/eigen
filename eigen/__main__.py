"""Allow invoking the Eigen Layer 0 gate via `python -m eigen`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
