from types import SimpleNamespace
from threading import Event, Lock
from unittest.mock import Mock

import pytest

from bxi_example_py_elf3.imu_freshness import ImuStampObserver


def stamp(ns):
    return SimpleNamespace(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def test_transport_stamp_diagnostics():
    observer = ImuStampObserver(stale_sec=0.1, future_sec=0.1)
    assert observer.observe(stamp(0), 2_000_000_000) == ("missing", None)
    assert observer.observe(stamp(2_000_000_000), 2_001_000_000)[0] == "fresh"
    assert observer.observe(stamp(2_000_000_000), 2_002_000_000)[0] == "repeated"
    assert observer.observe(stamp(1_999_000_000), 2_003_000_000)[0] == "reversed"
    assert observer.observe(stamp(2_010_000_000), 2_200_000_000)[0] == "stale"
    assert observer.observe(stamp(2_500_000_000), 2_300_000_000)[0] == "future"


def test_ntp_step_is_diagnostic_and_timeout_uses_monotonic_time(monkeypatch):
    pytest.importorskip("rclpy")
    pytest.importorskip("communication.msg")
    from sensor_msgs.msg import Imu
    from bxi_example_py_elf3.framework.platform import cpu_affinity

    monkeypatch.setattr(cpu_affinity, "bootstrap_process_scheduling", lambda: None)
    from bxi_example_py_elf3 import bxi_example_demo as demo

    logger, runtime = Mock(), Mock()
    runtime.current_state_name = "com.bxi.basic_actions/zero_torque"
    runtime.request_state.return_value = True
    platform = SimpleNamespace(
        _shutting_down=Event(), context=SimpleNamespace(ok=lambda: True),
        lock_in=Lock(), imu_required=True, imu_runtime_timeout_sec=1.0,
        _imu_received=False, _imu_last_received_at=None,
        _imu_protection_latched=False, _imu_diagnostics=Mock(),
        _imu_stamp_observer=ImuStampObserver(), _imu_stamp_warning_count=0,
        _next_imu_stamp_warning=0.0, topic_prefix="hardware/",
        runtime=runtime, get_logger=lambda: logger,
    )
    platform._imu_diagnostics.snapshot.return_value = {}
    msg = Imu()
    msg.orientation.w = 1.0
    clock = {"steady": 10.0, "wall_ns": 2_000_000_000}
    monkeypatch.setattr(demo.time, "monotonic", lambda: clock["steady"])
    monkeypatch.setattr(demo.time, "time_ns", lambda: clock["wall_ns"])
    msg.header.stamp.sec = 2
    demo.BxiExample.imu_callback(platform, msg)

    # The next valid sample follows a 1.036-second wall-clock step backwards.
    clock.update(steady=10.02, wall_ns=964_000_000)
    msg.header.stamp.sec = 0
    msg.header.stamp.nanosec = 964_000_000
    demo.BxiExample.imu_callback(platform, msg)
    assert platform._imu_last_received_at == 10.02
    assert platform._imu_stamp_warning_count == 1
    assert "status=reversed" in logger.warning.call_args.args[0]

    # A large forward wall-clock step must not make the frame time out early.
    clock.update(steady=10.5, wall_ns=100_000_000_000)
    demo.BxiExample._check_imu_runtime_safety(platform)
    assert not platform._imu_protection_latched
    runtime.request_state.assert_not_called()

    clock["steady"] = 11.03
    demo.BxiExample._check_imu_runtime_safety(platform)
    assert platform._imu_protection_latched
    runtime.request_state.assert_called_once_with(
        "com.bxi.basic_actions/imu_protection", trigger="imu_timeout", force=True,
    )
