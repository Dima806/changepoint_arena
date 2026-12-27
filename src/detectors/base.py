"""Common detector result type."""

from __future__ import annotations

from dataclasses import dataclass, field

from src._typing import FloatArray


@dataclass
class DetectionResult:
    """What every detector returns.

    alarms : time indices where an alarm fired (online) or estimated break
             locations (offline, e.g. PELT).
    stat   : the running statistic, kept for plotting (the CUSUM path, the smoothed
             line, the BOCPD change probability). None for purely offline methods.
    name   : a short label for plots and tables.
    """

    alarms: list[int] = field(default_factory=list)
    stat: FloatArray | None = None
    name: str = ""

    def first_alarm_from(self, start: int) -> int | None:
        """First alarm at or after ``start`` (used to measure detection delay)."""
        for a in self.alarms:
            if a >= start:
                return a
        return None
