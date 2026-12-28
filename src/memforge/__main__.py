"""Allow ``python -m memforge``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
