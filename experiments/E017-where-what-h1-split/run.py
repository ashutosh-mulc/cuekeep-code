"""E017 (gate G18): runs one condition of the "where vs what" gates. The shared logic is in cuekeep.conditions.wherewhat and
the conditions are listed in config.gate.yaml. Start it with `./ck run E017`."""
from __future__ import annotations

from cuekeep.conditions.wherewhat import main  # noqa: F401
