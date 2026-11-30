from pathlib import Path


# The two SONIC suites import their optional Mod during collection.
collect_ignore = []
if not (Path(__file__).resolve().parents[1] / "mods/com.bxi.sonic").is_dir():
    collect_ignore = ["test_sonic_ordered_playout.py", "test_sonic_python_runtime.py"]
