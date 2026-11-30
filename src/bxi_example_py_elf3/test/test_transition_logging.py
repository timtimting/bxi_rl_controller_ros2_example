from unittest.mock import Mock
from pathlib import Path

import pytest

from bxi_example_py_elf3.framework.mod_api.state import StateBehavior
from bxi_example_py_elf3.framework.runtime.state_machine import RobotStateMachine


@pytest.mark.parametrize("blocked", ["dot", "mermaid"])
def test_graph_export_permission_error_allows_startup_and_other_export(tmp_path, monkeypatch, blocked):
    paths = {"dot": tmp_path / "states.dot", "mermaid": tmp_path / "states.mmd"}
    real_open = open

    def open_graph(path, *args, **kwargs):
        if Path(path) == paths[blocked]:
            raise PermissionError("read-only graph file")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(
        "bxi_example_py_elf3.framework.runtime.state_machine.open", open_graph, raising=False
    )
    state = StateBehavior("zero_torque", 0)
    logger = Mock()
    machine = RobotStateMachine(
        Mock(),
        {
            "initial_state": state.name,
            "default_transition": "instant",
            "transition_profiles": {"instant": {"type": "instant"}},
            "graph": {"export": {key: str(path) for key, path in paths.items()}},
        },
        {state.name: state},
        logger=logger,
    )

    assert machine.current_state_name == state.name
    assert any(str(paths[blocked]) in c.args[0] for c in logger.warning.call_args_list)
    other = "mermaid" if blocked == "dot" else "dot"
    assert state.name in paths[other].read_text()


def test_transition_logs_have_aligned_borders_and_keep_context():
    source = StateBehavior("com.bxi.basic_actions/zero_torque", 0)
    target = StateBehavior("com.bxi.basic_actions/pd_brake", 1)
    logger = Mock()
    machine = RobotStateMachine(
        Mock(),
        {
            "initial_state": source.name,
            "default_transition": "instant",
            "transition_profiles": {"instant": {"type": "instant"}},
        },
        {source.name: source, target.name: target},
        logger=logger,
    )
    logger.reset_mock()

    assert machine.request_transition(target.name, trigger=target.name)
    assert machine.current_state_name == target.name
    messages = [call.args[0] for call in logger.info.call_args_list]
    assert len(messages) == 2
    assert messages[0].splitlines()[2] == "state transition started"
    assert messages[1].splitlines()[2] == "state transition complete"
    for message in messages:
        lines = message.splitlines()
        assert lines[0] == ""  # Keep the ROS log prefix above the whole block.
        assert len(lines) == 6
        assert lines[1] == lines[-1] == "=" * max(map(len, lines[2:-1]))
        assert lines[3] == f"{source.name} ──────▶ {target.name}"
        assert lines[4] == f"plan=instant, trigger={target.name}"
