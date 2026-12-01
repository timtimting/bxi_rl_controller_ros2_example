"""A Mod-local repeat session shared by dance and the real normal state."""

from __future__ import annotations

from collections.abc import Callable
import math
import time


class DanceRepeatSession:
    """Track complete plays and a normal-state dwell without owning a policy.

    Lifecycle callbacks run on the controller thread. ``begin`` arms a new
    request; only ``enter_dance`` starts a play. Returning transitions never
    count towards the dwell: ``start_settling`` must be called from normal's
    ``on_enter`` after the transition has finished. A cancelled session cannot
    be resumed by a stale enter, completion or dwell callback.
    """

    def __init__(
        self,
        settle_sec: float = 2.0,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if (
            isinstance(settle_sec, bool)
            or not isinstance(settle_sec, (int, float))
            or not math.isfinite(settle_sec)
            or settle_sec < 0.0
        ):
            raise ValueError("settle_sec must be a finite non-negative number")
        self.settle_sec = float(settle_sec)
        self._clock = time.monotonic if clock is None else clock
        self.cancel()

    @property
    def active(self) -> bool:
        return self.phase != "idle"

    @property
    def hold_zero_velocity(self) -> bool:
        """Keep normal stationary through return, dwell and repeat preparation."""
        return self.phase in {"returning", "settling", "restarting"}

    @property
    def has_more(self) -> bool:
        return self.active and (
            self.repetitions is None or self.completed < self.repetitions
        )

    def begin(
        self,
        target_state: str,
        repetitions: int | None,
        *,
        settle_sec: float | None = None,
    ) -> None:
        """Arm an explicitly requested mode before its entry transition."""
        if not isinstance(target_state, str) or not target_state.strip():
            raise ValueError("target_state must be a non-empty state name")
        if repetitions is not None and (
            isinstance(repetitions, bool)
            or not isinstance(repetitions, int)
            or repetitions <= 0
        ):
            raise ValueError("repetitions must be a positive integer or None")
        if settle_sec is not None:
            if (
                isinstance(settle_sec, bool)
                or not isinstance(settle_sec, (int, float))
                or not math.isfinite(settle_sec)
                or settle_sec < 0.0
            ):
                raise ValueError("settle_sec must be a finite non-negative number")
            self.settle_sec = float(settle_sec)
        self.target_state = target_state
        self.repetitions = repetitions
        self.completed = 0
        self.phase = "starting"
        self._settling_started_at = None
        self._normal_prepared = False
        self._dance_prepared = True

    def prepare_dance(self, target_state: str) -> bool:
        """Confirm that resources are ready and the restart is being prepared."""
        if self.target_state != target_state or self.phase != "restarting":
            return False
        self._dance_prepared = True
        return True

    def enter_dance(self, target_state: str) -> bool:
        """Start only an armed first play or the prepared automatic repeat."""
        if (
            self.target_state != target_state
            or self.phase not in {"starting", "restarting"}
            or not self._dance_prepared
        ):
            return False
        self.phase = "dancing"
        self._dance_prepared = False
        self._settling_started_at = None
        return True

    def complete_dance(self, target_state: str) -> bool:
        """Count a play exactly once and arm its return to normal.

        The caller requests the normal transition only when this returns true.
        If that request fails, it must call ``cancel`` rather than leave a
        return armed for an unrelated later normal entry.
        """
        if self.target_state != target_state or self.phase != "dancing":
            return False
        self.completed += 1
        self.phase = "returning"
        self._normal_prepared = False
        return True

    def normal_prepare(self, from_state_name: str) -> bool:
        """Confirm that the prepared return belongs to the finishing dance."""
        if self.phase == "returning" and from_state_name == self.target_state:
            self._normal_prepared = True
            return True
        self.cancel()
        return False

    def dance_exit(self, target_state: str) -> bool:
        """Preserve only a confirmed return or a newly prepared repeat mode."""
        if (
            self.phase == "returning"
            and self.target_state == target_state
            and self._normal_prepared
        ):
            return True
        if self.phase == "starting" and self.target_state != target_state:
            # A different repeat mode can be explicitly selected mid-play.
            # Its on_prepare has already replaced the former session.
            return True
        self.cancel()
        return False

    def start_settling(self) -> bool:
        """Start the dwell after normal entry, or finish a finite sequence."""
        if self.phase != "returning" or not self._normal_prepared:
            return False
        if not self.has_more:
            self.cancel()
            return False
        self.phase = "settling"
        self._normal_prepared = False
        self._settling_started_at = self._clock()
        return True

    def ready_to_repeat(self) -> bool:
        return (
            self.phase == "settling"
            and self.has_more
            and self._settling_started_at is not None
            and self._clock() - self._settling_started_at >= self.settle_sec
        )

    def prepare_repeat(self) -> bool:
        """Mark an automatic normal-to-dance transition before requesting it."""
        if not self.ready_to_repeat():
            return False
        self.phase = "restarting"
        self._settling_started_at = None
        self._dance_prepared = False
        return True

    def normal_exit(self) -> bool:
        """Preserve an armed repeat entry; cancel any unrelated normal exit."""
        if self.phase in {"starting", "restarting"} and self._dance_prepared:
            return True
        self.cancel()
        return False

    def cancel(self) -> None:
        """Clear all repeat intent, including a pending automatic re-entry."""
        self.target_state: str | None = None
        self.repetitions: int | None = None
        self.completed = 0
        self.phase = "idle"
        self._settling_started_at: float | None = None
        self._normal_prepared = False
        self._dance_prepared = False


__all__ = ["DanceRepeatSession"]
