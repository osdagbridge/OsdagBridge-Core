"""``python -m osdagbridge_core.cli.plate_girder`` entry point: calls :func:`.app.main` and exits with its code."""
import sys

from .app import main

if __name__ == "__main__":
    sys.exit(main())
