"""E019 (gate G20): runs one condition of the "where vs what" gates. The shared logic is in cuekeep.conditions.wherewhat and
the conditions are listed in config.gate.yaml. Start it with `./ck run E019`."""
from __future__ import annotations

from cuekeep.conditions.wherewhat import main  # noqa: F401
