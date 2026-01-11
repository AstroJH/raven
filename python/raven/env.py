from pathlib import Path

RAVEN_ENV = {
    "datapath": Path.home() / ".raven"
}

__all__ = ["RAVEN_ENV"]