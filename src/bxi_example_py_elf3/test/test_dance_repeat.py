"""Exercise repeat dances through the real transition engine without hardware."""

from copy import deepcopy
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from bxi_example_py_elf3.framework.joints import JointLayout, JointTargetBuffer
from bxi_example_py_elf3.framework.mod_api import ModLoadContext, RobotControlState
from bxi_example_py_elf3.framework.mod_api.transition import (
    EntryFrameProvider,
    MotorFrame,
    RunningFrameProvider,
)
from bxi_example_py_elf3.framework.runtime.state_machine import RobotStateMachine
from bxi_example_py_elf3.framework.runtime.state_builder import build_robot_states


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MOD_ROOT = PACKAGE_ROOT / "mods/com.bxi.basic_actions"
PREFIX = "com.bxi.basic_actions/"
NORMAL = PREFIX + "normal"
FIVE = PREFIX + "dance_five"
FOREVER = PREFIX + "dance_forever"
ZERO = PREFIX + "zero_torque"


def _mod_module(name):
    namespace = "_dance_repeat_behavior_test"
    if namespace not in sys.modules:
        package = ModuleType(namespace)
        package.__path__ = [str(MOD_ROOT)]
        sys.modules[namespace] = package
    return importlib.import_module(f"{namespace}.{name}")


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class Policy:
    def __init__(self, layout):
        self.target = JointTargetBuffer(layout)
        self.target.update([0.0] * layout.dof_num, [20.0] * layout.dof_num,
                           [1.0] * layout.dof_num)
        self.output = SimpleNamespace(joints=self.target.view)
        self.done = False
        self.steps = []
        self.configured_starts = []

    def configure_range(self, *, start_frame):
        self.configured_starts.append(start_frame)
        self.done = False

    def reset(self, _frame):
        self.done = False

    def finished(self):
        return self.done

    def step(self, _frame, dt, *, advance, **kwargs):
        self.steps.append((dt, advance, kwargs))
        return self.output


class Handle:
    status = "ready"
    error = None

    def __init__(self, policy, name):
        self.policy = policy
        self.key = SimpleNamespace(id=name)

    def get(self):
        return self.policy

    def request(self):
        pass


class Resources:
    """Use the real Mod factories without executing any model loader."""

    def __init__(self, layout):
        self.layout = layout
        self.handles = {}

    def register(self, key, **_kwargs):
        self.handles[key.id] = Handle(Policy(self.layout), key.id)

    def handle(self, key):
        return self.handles[key.id]


class FrameState(RobotControlState, EntryFrameProvider, RunningFrameProvider):
    def get_entry_frame(self, ctx):
        return ctx.last_motor_frame

    def sample_running_frame(self, ctx, dt, *, advance):
        return ctx.last_motor_frame

    def on_update(self, ctx, dt):
        self._apply_frame(ctx, ctx.last_motor_frame)


class Context:
    def __init__(self, layout):
        self.robot_layout = layout
        self.inference_frame = object()
        self.current_quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0])
        self.current_raw_cmd_vel = np.array([0.8, 0.2, 0.5], dtype=np.float32)
        self.current_cmd_vel = np.zeros(3, dtype=np.float32)
        self.last_motor_frame = MotorFrame.create(layout, [0.0, 0.0], [20, 20], [1, 1])
        self.speed_profiles = {"normal": {"vx_scale": 1.0, "vy_scale": 1.0,
                                          "yaw_scale": 1.0}}
        self.unsafe = False
        self.requests = []
        self.reject_target = None

    def is_orientation_unsafe(self, _quat):
        return self.unsafe

    def preheat_model(self, policy, command=None):
        policy.reset(self.inference_frame)

    def set_motor_target(self, frame):
        self.last_motor_frame = MotorFrame.create(
            frame.layout, frame.qpos, frame.kp, frame.kd,
            vel=frame.vel, torque=frame.torque,
        )

    def resolve_motor_frame(self, frame, output):
        assert frame.layout == output.layout
        return output.update(frame.qpos, frame.kp, frame.kd,
                             vel=frame.vel, torque=frame.torque)

    def request_state(self, target, *, trigger, transition=None, delay=0.0, force=False):
        self.requests.append((target, trigger))
        if target == self.reject_target:
            return False
        return self.machine.request_transition(
            target, trigger=trigger, transition=transition, delay=delay, force=force,
        )


class Harness:
    def __init__(self, *, params=None):
        self.clock = Clock()
        self.layout = JointLayout.create(["left_test_joint", "right_test_joint"])
        self.ctx = Context(self.layout)
        manifest = yaml.safe_load((MOD_ROOT / "mod.yaml").read_text())
        for state_name, overrides in (params or {}).items():
            manifest["states"][state_name].setdefault("params", {}).update(overrides)
        config = yaml.safe_load((PACKAGE_ROOT / "config/elf3_state_machine.yaml").read_text())
        config["initial_state"] = NORMAL
        config["graph"] = {"validate": False}
        config["states"] = {PREFIX + name: deepcopy(value)
                            for name, value in manifest["states"].items()}
        config["remote_events"] = {PREFIX + name: value
                                  for name, value in manifest["events"].items()}
        for kind in ("routes", "actions"):
            for rule in manifest.get(kind, []):
                source = PREFIX + rule["from"]
                event = PREFIX + rule["event"]
                output = {key: value for key, value in rule.items()
                          if key in {"transition", "delay", "action"}}
                if "to" in rule:
                    output["to"] = PREFIX + rule["to"]
                config["states"][source].setdefault("transitions", {}).setdefault(
                    "on_event", {}
                )[event] = output
        self.states = {name: FrameState(name, i + 10)
                       for i, name in enumerate(config["states"])}
        resources = Resources(self.layout)
        plugin = _mod_module("plugin")
        definition = plugin.create_mod(ModLoadContext(PREFIX[:-1], MOD_ROOT, resources))
        configured = build_robot_states(
            {"states": {name: config["states"][name] for name in (NORMAL, FIVE, FOREVER)}},
            {PREFIX + name: factory for name, factory in definition.state_factories.items()},
        )
        self.states.update(configured)
        self.normal, self.five, self.forever = (self.states[name] for name in (NORMAL, FIVE, FOREVER))
        self.session = self.normal._repeat_session
        assert self.session is self.five._repeat_session is self.forever._repeat_session
        self.session._clock = self.clock
        self.dance_policy = self.five.policy
        self.normal_policy = self.normal._policy.get()
        self.five.on_enter = Mock(wraps=self.five.on_enter)
        self.forever.on_enter = Mock(wraps=self.forever.on_enter)
        for state in self.states.values():
            state._bind_logger(Mock())
        self.machine = RobotStateMachine(
            self.ctx, config, self.states, logger=Mock(),
        )
        self.ctx.machine = self.machine

    def tick(self, seconds=0.02, event=None):
        self.clock.now += seconds
        self.machine.update(seconds, [] if event is None else [PREFIX + event])
        self.machine.update_current_state(seconds)

    def finish_transition(self):
        for _ in range(100):
            if not self.machine.in_transition:
                return
            self.tick(0.01)
        raise AssertionError("transition did not finish")

    def start(self, event="dance_five"):
        self.tick(event=event)
        self.finish_transition()
        assert self.machine.current_state_name == PREFIX + event
        assert self.session.phase == "dancing"

    def finish_dance(self):
        self.dance_policy.done = True
        self.tick()
        self.finish_transition()
        assert self.machine.current_state_name == NORMAL

    def repeat_after_dwell(self):
        self.tick(self.session.settle_sec + 0.01)
        self.finish_transition()


@pytest.fixture
def harness():
    return Harness()


def test_normal_dwell_starts_after_return_transition_and_commands_zero(harness):
    h = harness
    h.start()
    h.dance_policy.done = True
    h.tick()
    assert h.machine.in_transition
    assert h.machine.current_state_name == FIVE
    assert h.session.phase == "returning"
    h.tick(0.49)
    assert h.machine.current_state_name == FIVE
    h.finish_transition()
    assert h.machine.current_state_name == NORMAL
    assert h.session.phase == "settling"
    entered = h.clock.now
    h.tick(1.99)
    assert h.clock.now - entered < 2.0
    assert h.machine.current_state_name == NORMAL
    assert not h.machine.in_transition
    assert h.normal_policy.steps
    np.testing.assert_array_equal(h.ctx.current_cmd_vel, [0.0, 0.0, 0.0])
    h.repeat_after_dwell()
    assert h.machine.current_state_name == FIVE
    assert h.five.on_enter.call_count == 2
    assert h.session.completed == 1


def test_five_plays_finish_in_normal_without_a_sixth(harness):
    h = harness
    h.start()
    for count in range(1, 6):
        h.finish_dance()
        if count < 5:
            assert h.session.completed == count
            h.repeat_after_dwell()
            assert h.five.on_enter.call_count == count + 1
        else:
            assert not h.session.active
    h.tick(20.0)
    assert h.machine.current_state_name == NORMAL
    assert h.five.on_enter.call_count == 5
    assert h.dance_policy.configured_starts == [100] * 5


def test_forever_preserves_count_across_more_than_five_plays(harness):
    h = harness
    h.start("dance_forever")
    for count in range(1, 8):
        h.finish_dance()
        assert h.session.completed == count
        h.repeat_after_dwell()
        assert h.machine.current_state_name == FOREVER
    assert h.session.active
    assert h.forever.on_enter.call_count == 8


@pytest.mark.parametrize("phase", ["entry", "dancing", "returning", "settling", "restart"])
def test_normal_button_cancels_dance_in_every_phase_without_revival(harness, phase):
    h = harness
    if phase == "entry":
        h.tick(0.0, "dance_forever")
        assert h.machine.in_transition
    else:
        h.start("dance_forever")
        if phase in {"returning", "settling", "restart"}:
            h.dance_policy.done = True
            h.tick()
            assert h.machine.in_transition
        if phase in {"settling", "restart"}:
            h.finish_transition()
        if phase == "restart":
            h.tick(2.01)
            assert h.machine.in_transition
    h.tick(0.0, "normal")
    h.finish_transition()
    assert h.machine.current_state_name == NORMAL
    assert not h.session.active
    entered = h.forever.on_enter.call_count
    h.tick(20.0)
    assert h.machine.current_state_name == NORMAL
    assert h.forever.on_enter.call_count == entered
    np.testing.assert_allclose(h.ctx.current_cmd_vel, h.ctx.current_raw_cmd_vel)


@pytest.mark.parametrize("phase", ["dancing", "settling"])
def test_orientation_safety_cancels_repeat_even_at_dance_end(harness, phase):
    h = harness
    h.start()
    if phase == "settling":
        h.finish_dance()
    h.dance_policy.done = True
    h.ctx.unsafe = True
    h.tick()
    assert h.machine.current_state_name == ZERO
    assert not h.session.active
    assert h.ctx.requests[-1] == (ZERO, "safety")


def test_rejected_automatic_restart_cancels_and_keeps_normal(harness):
    h = harness
    h.start()
    h.finish_dance()
    h.ctx.reject_target = FIVE
    h.tick(2.01)
    assert h.machine.current_state_name == NORMAL
    assert not h.session.active
    request_count = len(h.ctx.requests)
    h.tick(20.0)
    assert len(h.ctx.requests) == request_count


@pytest.mark.parametrize("phase", ["dancing", "returning", "settling", "restart"])
def test_zero_torque_button_cancels_sequence(harness, phase):
    h = harness
    h.start()
    if phase != "dancing":
        h.dance_policy.done = True
        h.tick()
    if phase in {"settling", "restart"}:
        h.finish_transition()
    if phase == "restart":
        h.tick(2.01)
    h.tick(event="zero_torque")
    assert h.machine.current_state_name == ZERO
    assert not h.session.active
    h.machine.request_transition(NORMAL, transition="instant")
    h.tick(20.0)
    assert h.machine.current_state_name == NORMAL
    assert not h.session.active


@pytest.mark.parametrize("repeat_entry", [False, True], ids=["first", "automatic"])
def test_normal_cancels_resource_wait_before_or_between_plays(harness, repeat_entry):
    h = harness
    if repeat_entry:
        h.start()
        h.finish_dance()
    h.five._policy.status = "loading"
    if repeat_entry:
        h.tick(2.01)
    else:
        h.tick(event="dance_five")
    assert h.machine.current_state_name == NORMAL
    assert h.machine.snapshot()["preparing"] is not None
    h.tick(event="normal")
    assert h.machine.snapshot()["preparing"] is None
    assert not h.session.active
    entered = h.five.on_enter.call_count
    h.five._policy.status = "ready"
    h.tick(20.0)
    assert h.machine.current_state_name == NORMAL
    assert h.five.on_enter.call_count == entered


def test_zero_torque_cancels_queued_automatic_restart_without_revival(harness):
    h = harness
    h.start()
    h.finish_dance()
    h.five._policy.status = "loading"
    h.tick(2.01)
    assert h.machine.current_state_name == NORMAL
    assert h.machine.snapshot()["preparing"] is not None
    assert h.session.phase == "restarting"
    h.tick(event="zero_torque")
    assert h.machine.current_state_name == ZERO
    assert not h.session.active
    assert h.machine.snapshot()["preparing"] is None
    entered = h.five.on_enter.call_count
    h.five._policy.status = "ready"
    h.machine.request_transition(NORMAL, transition="instant")
    h.tick(20.0)
    assert h.machine.current_state_name == NORMAL
    assert h.five.on_enter.call_count == entered
    assert not h.session.active


def test_normal_navigation_commands_cannot_move_the_settling_robot(harness):
    h = harness
    h.start()
    h.finish_dance()
    h.normal._navigation_control = True
    h.normal._navigation_command[:] = [0.7, -0.2, -0.4]
    np.testing.assert_array_equal(h.normal.get_cmd_vel(h.ctx), [0.0, 0.0, 0.0])
    h.tick(0.5)
    np.testing.assert_array_equal(h.ctx.current_cmd_vel, [0.0, 0.0, 0.0])


def test_pause_keeps_dance_support_and_does_not_increment_completed_count(harness):
    h = harness
    h.start()
    h.tick(event="toggle_pause")
    assert not h.five.playing
    assert h.dance_policy.steps[-1][1] is True
    assert h.dance_policy.steps[-1][2]["advance_motion"] is False
    assert h.session.completed == 0
    h.tick(event="toggle_pause")
    assert h.five.playing
    assert h.dance_policy.steps[-1][2]["advance_motion"] is True
    assert h.session.completed == 0


def test_shared_session_counts_once_and_cancelled_callbacks_cannot_rearm():
    Session = _mod_module("dance_repeat_session").DanceRepeatSession
    clock = Clock()
    session = Session(clock=clock)
    session.begin(FIVE, 5)
    assert session.enter_dance(FIVE)
    assert session.complete_dance(FIVE)
    assert not session.complete_dance(FIVE)
    assert session.completed == 1
    assert session.normal_prepare(FIVE)
    assert session.dance_exit(FIVE)
    assert session.start_settling()
    clock.now += 1.99
    assert not session.ready_to_repeat()
    session.cancel()
    clock.now += 100.0
    assert not session.start_settling()
    assert not session.enter_dance(FIVE)
    assert not session.complete_dance(FIVE)
    assert not session.prepare_repeat()
    assert not session.active


def test_new_buttons_are_distinct_and_preserve_original_dance_mapping():
    manifest = yaml.safe_load((MOD_ROOT / "mod.yaml").read_text())
    assert manifest["events"]["dance_five"] == {"slot": "btn_10", "value": 16}
    assert manifest["events"]["dance_forever"] == {"slot": "btn_10", "value": 20}
    assert manifest["events"]["dance"] == {"slot": "btn_5", "value": 1}
    assert manifest["states"]["dance_five"]["params"]["start_frame"] == manifest["states"]["dance"]["params"]["start_frame"]
    assert manifest["states"]["dance_forever"]["params"]["start_frame"] == manifest["states"]["dance"]["params"]["start_frame"]
    slots = [(event["slot"], event["value"]) for event in manifest["events"].values()]
    assert len(slots) == len(set(slots))
    remote = yaml.safe_load((PACKAGE_ROOT.parent / "remote_controller/config/xbox_default.yaml").read_text())
    level = remote["outputs"]["level"]
    for output, trigger in [("btn_10=16", "trigger.left_event"),
                            ("btn_10=20", "trigger.right_event")]:
        rule = next(item for item in level if item["output"] == output)
        assert "shoulder.left_event" in rule["when"]
        assert "button.b_event" in rule["when"]
        assert trigger in rule["when"]


def test_yaml_parameters_control_play_count_dwell_blend_and_start_frame():
    h = Harness(params={"dance_five": {
        "repeat_count": 3,
        "interval_sec": 3.0,
        "return_blend_sec": 0.8,
        "start_frame": 42,
    }})
    h.start()
    assert h.dance_policy.configured_starts == [42]
    h.dance_policy.done = True
    h.tick()
    h.tick(0.79)
    assert h.machine.current_state_name == FIVE
    assert h.machine.in_transition
    h.finish_transition()
    assert h.machine.current_state_name == NORMAL
    assert h.session.settle_sec == 3.0
    h.tick(2.99)
    assert h.machine.current_state_name == NORMAL
    assert not h.machine.in_transition
    h.tick(0.02)
    h.finish_transition()
    assert h.five.on_enter.call_count == 2
    h.finish_dance()
    h.repeat_after_dwell()
    assert h.five.on_enter.call_count == 3
    h.finish_dance()
    h.tick(20.0)
    assert h.machine.current_state_name == NORMAL
    assert not h.session.active
    assert h.five.on_enter.call_count == 3
    assert h.dance_policy.configured_starts == [42] * 3


@pytest.mark.parametrize("mode", ["dance_five", "dance_forever"])
def test_zero_count_means_unlimited_and_zero_time_parameters_are_valid(mode):
    h = Harness(params={mode: {
        "repeat_count": 0, "interval_sec": 0, "return_blend_sec": 0,
    }})
    h.start(mode)
    state = h.five if mode == "dance_five" else h.forever
    for count in range(1, 8):
        h.finish_dance()
        assert h.session.completed == count
        assert h.session.settle_sec == 0.0
        h.tick(0.0)
        h.finish_transition()
        assert h.machine.current_state_name == PREFIX + mode
    assert state.on_enter.call_count == 8
    assert h.session.active


def test_each_mode_applies_its_own_interval_after_manual_switch():
    h = Harness(params={
        "dance_five": {"interval_sec": 3.0},
        "dance_forever": {"interval_sec": 0.25},
    })
    h.start()
    h.finish_dance()
    assert h.session.settle_sec == 3.0
    h.tick(event="normal")
    h.start("dance_forever")
    h.finish_dance()
    assert h.session.settle_sec == 0.25
    h.tick(0.24)
    assert h.machine.current_state_name == NORMAL
    assert not h.machine.in_transition
    h.tick(0.02)
    h.finish_transition()
    assert h.machine.current_state_name == FOREVER


def test_manual_normal_uses_configured_return_blend():
    h = Harness(params={"dance_five": {"return_blend_sec": 0.8}})
    h.start()
    h.tick(0.0, "normal")
    assert not h.session.active
    h.tick(0.79)
    assert h.machine.current_state_name == FIVE
    assert h.machine.in_transition
    h.finish_transition()
    assert h.machine.current_state_name == NORMAL


@pytest.mark.parametrize("field,value", [
    ("repeat_count", -1), ("repeat_count", 1.5),
    ("repeat_count", True), ("repeat_count", None),
    ("repeat_count", "3"),
    ("interval_sec", -0.01), ("interval_sec", float("nan")),
    ("interval_sec", float("inf")), ("interval_sec", True),
    ("interval_sec", None), ("interval_sec", "2"),
    ("return_blend_sec", -0.01), ("return_blend_sec", float("nan")),
    ("return_blend_sec", float("inf")), ("return_blend_sec", True),
    ("return_blend_sec", None), ("return_blend_sec", "0.5"),
    ("start_frame", -1), ("start_frame", 1.5),
    ("start_frame", True), ("start_frame", None),
])
def test_invalid_dance_parameters_fail_during_state_construction(field, value):
    with pytest.raises(ValueError, match=field):
        Harness(params={"dance_five": {field: value}})


def test_misspelled_parameter_is_not_silently_ignored():
    with pytest.raises(ValueError, match="intervel_sec"):
        Harness(params={"dance_forever": {"intervel_sec": 3.0}})


def test_both_mode_defaults_are_explicit_in_the_single_mod_config():
    manifest = yaml.safe_load((MOD_ROOT / "mod.yaml").read_text())
    for mode, count in [("dance_five", 5), ("dance_forever", 0)]:
        assert manifest["states"][mode]["params"] == {
            "repeat_count": count,
            "interval_sec": 2.0,
            "return_blend_sec": 0.5,
            "start_frame": 100,
        }
