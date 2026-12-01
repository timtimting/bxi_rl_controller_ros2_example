"""Dance modes that return to the real normal state between complete plays."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .dance_repeat_session import DanceRepeatSession
from .dance_state import DanceState

if TYPE_CHECKING:
    from bxi_example_py_elf3.framework.mod_api import (
        ResourceHandle, RobotControlContext, StateBehavior,
    )


NORMAL_STATE = "com.bxi.basic_actions/normal"


class RepeatedDanceState(DanceState):
    def __init__(
        self,
        name: str,
        state_id: int,
        policy: ResourceHandle,
        normal_policy: ResourceHandle,
        session: DanceRepeatSession,
        *,
        start_frame: int,
        repetitions: int | None,
        interval_sec: float = 2.0,
        return_blend_sec: float = 0.5,
    ) -> None:
        if isinstance(start_frame, bool) or not isinstance(start_frame, int) or start_frame < 0:
            raise ValueError(f"state '{name}' start_frame must be a non-negative integer")
        if repetitions is not None and (
            isinstance(repetitions, bool)
            or not isinstance(repetitions, int)
            or repetitions <= 0
        ):
            raise ValueError(f"state '{name}' repetitions must be a positive integer or None")
        for key, value in (("interval_sec", interval_sec), ("return_blend_sec", return_blend_sec)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0.0
            ):
                raise ValueError(f"state '{name}' {key} must be a finite non-negative number")
        super().__init__(name, state_id, policy, start_frame=start_frame)
        # Both policies must be ready before dancing, including the return path.
        self._required_resources = (policy, normal_policy)
        self._repeat_session = session
        self._repetitions = repetitions
        self._interval_sec = float(interval_sec)
        self._return_blend_sec = float(return_blend_sec)
        self._finished_counted = False

    def on_prepare(self, ctx: RobotControlContext, from_state: StateBehavior) -> None:
        session = self._repeat_session
        if session.target_state != self.name or session.phase != "restarting":
            session.begin(self.name, self._repetitions, settle_sec=self._interval_sec)
        else:
            session.prepare_dance(self.name)
        self._finished_counted = False
        try:
            super().on_prepare(ctx, from_state)
        except Exception:
            session.cancel()
            raise

    def on_prepare_cancel(self, ctx: RobotControlContext, from_state: StateBehavior) -> None:
        self._repeat_session.cancel()

    def on_enter(self, ctx: RobotControlContext) -> None:
        super().on_enter(ctx)
        self._repeat_session.enter_dance(self.name)

    def on_exit(self, ctx: RobotControlContext) -> None:
        self._repeat_session.dance_exit(self.name)

    def _return_to_normal(self, ctx: RobotControlContext, trigger: str) -> bool:
        return ctx.request_state(
            NORMAL_STATE,
            trigger=trigger,
            transition={
                "profile": "dual_running_blend",
                "duration": self._return_blend_sec,
                "sample_from": False,
            },
        )

    def on_update(self, ctx: RobotControlContext, dt: float) -> None:
        session = self._repeat_session
        # Protection also wins at the exact end of a replay.
        if ctx.is_orientation_unsafe(ctx.current_quat_xyzw):
            session.cancel()
            ctx.request_state("com.bxi.basic_actions/zero_torque", trigger="safety")
            return
        if self.policy.finished():
            if not self._finished_counted:
                self._finished_counted = True
                if session.complete_dance(self.name):
                    total = "无限" if self._repetitions is None else str(self._repetitions)
                    self.logger.info(
                        f"循环舞蹈已完成第 {session.completed}/{total} 次，返回 normal"
                    )
            if not self._return_to_normal(ctx, "dance_repeat_finished"):
                session.cancel()
                self.logger.error("循环舞蹈无法返回 normal，已取消后续循环")
                self._apply_frame(ctx, self._motor_frame_from_target(ctx, self.policy.output.joints))
            return
        self._apply_frame(ctx, self.sample_running_frame(ctx, dt, advance=True))

    def on_action(self, ctx: RobotControlContext, action_name: str) -> bool:
        if action_name == "cancel_dance_repeat":
            self._repeat_session.cancel()
            self.logger.info("已取消循环舞蹈，切换到 normal")
            self._return_to_normal(ctx, "manual_normal")
            return True
        return super().on_action(ctx, action_name)
