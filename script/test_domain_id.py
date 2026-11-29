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
