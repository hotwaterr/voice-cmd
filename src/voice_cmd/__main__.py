"""Module execution entry point for ``python -m voice_cmd``."""

import sys

from voice_cmd.cli import main

if __name__ == "__main__":
    sys.exit(main())
