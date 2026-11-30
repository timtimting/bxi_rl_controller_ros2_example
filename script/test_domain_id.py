#!/usr/bin/env python3
"""Check generated configs and entry-point preflight without changing the system."""

import os
from pathlib import Path
import subprocess

import pytest


SCRIPTS = Path(__file__).resolve().parent
CASES = [
    ("elf3-000", 232),
    ("elf3-001", 31),
    ("elf3-arm-08.local", 38),
    ("elf3-124", 154),
    ("elf3-202", 232),
    ("elf3-203", 31),
    ("elf3-204", 32),
    ("elf3-232", 60),
    ("elf3-233", 61),
    ("elf3-255", 83),
    ("elf3-434", 60),
    ("elf3-435", 61),
    ("elf3-436", 62),
    ("elf3-999", 221),
]


@pytest.fixture
def config_env(tmp_path):
    hostname = tmp_path / "hostname"
    hostname.write_text('#!/bin/sh\nprintf "%s\\n" "$TEST_HOSTNAME"\n')
    hostname.chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "BXI_ROBOT_CONFIG_FILE": str(tmp_path / "robot_config.yaml"),
    }


@pytest.mark.parametrize("hostname, domain", CASES)
def test_generated_configs_agree(config_env, hostname, domain):
    config_env["TEST_HOSTNAME"] = hostname
    subprocess.run(
        ["bash", str(SCRIPTS / "generate_robot_config.sh")],
        env=config_env, capture_output=True, text=True, check=True,
    )
    config = Path(config_env["BXI_ROBOT_CONFIG_FILE"]).read_text()
    assert f"ros_domain_id: {domain}" in config.splitlines()
    assert f"robot_id: '{hostname.split('.')[0].split('-')[-1]}'" in config.splitlines()
    service = subprocess.run(
        ["bash", str(SCRIPTS / "generate_ros_config.sh")],
        env=config_env, capture_output=True, text=True, check=True,
    )
    assert f"Environment=ROS_DOMAIN_ID={domain}" in service.stdout.splitlines()


@pytest.mark.parametrize("hostname, domain", CASES)
def test_sourced_deployment_preflight(config_env, hostname, domain, tmp_path):
    config_env["TEST_HOSTNAME"] = hostname
    service = tmp_path / "preflight.service"
    result = subprocess.run(
        ["bash", "-euc", 'source "$1"; generate_ros_config > "$2"; echo "$domain"',
         "preflight", str(SCRIPTS / "generate_ros_config.sh"), str(service)],
        env=config_env, capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == str(domain)
    assert f"Environment=ROS_DOMAIN_ID={domain}" in service.read_text().splitlines()


@pytest.mark.parametrize("hostname", ["elf", "elf3-invalid", "elf3-1000", "bad host-203"])
def test_invalid_hostname_preserves_config(config_env, hostname):
    config_env["TEST_HOSTNAME"] = hostname
    output = Path(config_env["BXI_ROBOT_CONFIG_FILE"])
    output.write_text("existing config\n")
    result = subprocess.run(
        ["bash", str(SCRIPTS / "generate_robot_config.sh")],
        env=config_env, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert output.read_text() == "existing config\n"


@pytest.mark.parametrize("domain", ["0", "000", "233", "255", "-1", "abc"])
def test_explicit_domain_arguments_are_rejected(domain):
    result = subprocess.run(
        ["bash", str(SCRIPTS / "generate_ros_config.sh"),
         str(SCRIPTS / "ros_elf_launch.service"), domain],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert not result.stdout


@pytest.mark.parametrize("entrypoint", ["usr_pro.sh", "test_pro.sh"])
@pytest.mark.parametrize("interface", ["function", "positional"])
def test_package_preflight_supports_both_generator_interfaces(tmp_path, entrypoint, interface):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "robot_config.yaml").write_text("ros_domain_id: 38\n")
    (scripts / "ros_elf_launch.service").write_text("[Service]\nEnvironment=ROS_DOMAIN_ID=XX\n")
    generator = scripts / "generate_ros_config.sh"
    if interface == "function":
        generator.write_text(
            "generate_ros_config() { printf 'Environment=ROS_DOMAIN_ID=38\\n'; }\n"
            "[[ $# == 0 ]] || exit 2\n"
            "generate_ros_config\n"
        )
    else:
        generator.write_text(
            "[[ $# == 2 && $1 == \"${0%/*}/ros_elf_launch.service\" && $2 == 38 ]] || exit 2\n"
            "printf 'Environment=ROS_DOMAIN_ID=%s\\n' \"$2\"\n"
        )
    source = (SCRIPTS / entrypoint).read_text()
    start = source.index("# 从包内生成的YAML取Domain")
    block = source[start:source.index("SYSTEMD_UNIT_PATH=", start)]
    result = subprocess.run(
        ["bash", "-euc", 'scripts="$1"; stage="$2"; ' + block,
         "preflight", str(scripts), str(stage)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (stage / "ros-elf-preflight.service").read_text() == "Environment=ROS_DOMAIN_ID=38\n"


@pytest.mark.parametrize("entrypoint", ["usr_pro.sh", "test_pro.sh"])
def test_package_preflight_rejects_domain_mismatch(tmp_path, entrypoint):
    (tmp_path / "robot_config.yaml").write_text("ros_domain_id: 38\n")
    (tmp_path / "generate_ros_config.sh").write_text(
        "generate_ros_config() { printf 'Environment=ROS_DOMAIN_ID=39\\n'; }\n"
        "generate_ros_config\n"
    )
    source = (SCRIPTS / entrypoint).read_text()
    start = source.index("# 从包内生成的YAML取Domain")
    block = source[start:source.index("SYSTEMD_UNIT_PATH=", start)]
    result = subprocess.run(
        ["bash", "-euc", 'scripts="$1"; stage="$1"; ' + block,
         "preflight", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "ROS_DOMAIN_ID differ" in result.stderr
