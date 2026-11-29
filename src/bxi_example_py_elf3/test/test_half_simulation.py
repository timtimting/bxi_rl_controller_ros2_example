from pathlib import Path
from threading import Event, Lock
import time
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest

from bxi_example_py_elf3.framework.mod_api.hardware_launch import (
    DEFAULT_EXTRA_MOTOR_DISABLE_MASK,
)
from bxi_example_py_elf3.policies.joints import ELF3_POLICY_JOINTS


XML_PATH = (
    Path(__file__).resolve().parents[1]
    / "data/mujoco_simulation/elf3_half.xml"
)
HARDWARE_JOINTS = tuple(
    name
    for index, name in enumerate(ELF3_POLICY_JOINTS.names)
    if not DEFAULT_EXTRA_MOTOR_DISABLE_MASK & (1 << index)
)
EXPECTED_JOINTS = tuple(
    f"{side}_{axis}_joint"
    for side in ("l", "r")
    for axis in ("shoulder_y", "shoulder_x", "shoulder_z", "elbow_y", "wrist_x", "wrist_y", "wrist_z")
)


def test_half_model_has_only_torso_and_arms():
    root = ElementTree.parse(XML_PATH).getroot()
    assert root.get("model") == "elf3"
    joints = tuple(
        joint.get("name")
        for joint in root.findall(".//worldbody//joint")
        if joint.get("name") != "world_joint"
    )
    motors = tuple(motor.get("name") for motor in root.findall(".//actuator/motor"))
    assert joints == motors == EXPECTED_JOINTS
    bodies = {body.get("name") for body in root.findall(".//worldbody//body")}
    assert bodies == {"torso_link"} | {name.replace("_joint", "_link") for name in joints}
    assert root.find(".//site[@name='imu_in_torso']") is not None
    assert root.find(".//weld[@body1='torso_link']") is not None
    assert not any(elem.get("file").startswith("sensors/") for elem in root.iter("include"))


def test_half_model_compiles_with_mujoco():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(XML_PATH.resolve()))
    assert model.nu == len(EXPECTED_JOINTS)
    assert model.njnt == len(EXPECTED_JOINTS) + 1  # Base free joint.
    assert tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index)
        for index in range(model.nu)
    ) == EXPECTED_JOINTS


def test_motor_commands_match_each_platform(monkeypatch):
    pytest.importorskip("rclpy")
    pytest.importorskip("communication.msg")
    from builtin_interfaces.msg import Time

    from bxi_example_py_elf3.framework.joints import JointLayout
    from bxi_example_py_elf3.framework.platform import cpu_affinity

    monkeypatch.setattr(cpu_affinity, "bootstrap_process_scheduling", lambda: None)
    from bxi_example_py_elf3 import bxi_example_demo

    assert ElementTree.parse(XML_PATH).getroot().get("model") == bxi_example_demo.robot_name

    names = ELF3_POLICY_JOINTS.names + ("head_z_joint", "head_y_joint")
    positions = np.linspace(-0.01, 0.01, len(names), dtype=np.float32)
    frame = SimpleNamespace(
        layout=JointLayout.create(names),
        qpos=positions,
        vel=positions,
        torque=positions,
        kp=positions,
        kd=positions,
    )
    messages = []
    platform = SimpleNamespace(
        _shutting_down=Event(),
        context=SimpleNamespace(ok=lambda: True),
        topic_prefix="simulation/",
        runtime=SimpleNamespace(
            framework=SimpleNamespace(
                current_state_name="com.bxi.basic_actions/pd_brake"
            )
        ),
        motor_override_allow_in_zero_torque=False,
        _motor_override=SimpleNamespace(apply=lambda frame, **_: frame),
        _motor_guard=None,
        lock_in=Lock(),
        get_clock=lambda: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=lambda: Time())
        ),
        act_pub=SimpleNamespace(publish=messages.append),
    )

    bxi_example_demo.BxiExample.publish_motor_frame(platform, frame)
    assert tuple(messages[-1].actuators_name) == EXPECTED_JOINTS

    for field in ("pos", "vel", "torque", "kp", "kd"):
        np.testing.assert_array_equal(
            getattr(messages[-1], field), positions[[names.index(name) for name in EXPECTED_JOINTS]]
        )

    assert HARDWARE_JOINTS == EXPECTED_JOINTS
    positions[:] = np.linspace(0.001, 0.031, len(names), dtype=np.float32)
    platform.topic_prefix = "hardware/"
    from bxi_example_py_elf3.motor_safety import HardwareMotorGuard

    platform._motor_guard = HardwareMotorGuard()
    platform._motor_guard.verify_mask(DEFAULT_EXTRA_MOTOR_DISABLE_MASK)
    platform._motor_guard.observe_feedback(
        HARDWARE_JOINTS,
        [0.0] * len(EXPECTED_JOINTS),
        [0.0] * len(EXPECTED_JOINTS),
        [0.0] * len(EXPECTED_JOINTS),
        now=time.monotonic(),
    )
    def publish_checked(msg):
        assert platform.lock_in.locked()
        messages.append(msg)

    platform.act_pub.publish = publish_checked
    bxi_example_demo.BxiExample.publish_motor_frame(platform, frame)
    assert len(messages) == 2
    assert tuple(messages[-1].actuators_name) == EXPECTED_JOINTS
    for field in ("pos", "vel", "torque", "kp", "kd"):
        np.testing.assert_array_equal(getattr(messages[-1], field), positions[15:29])
