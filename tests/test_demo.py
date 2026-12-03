import os
import subprocess
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_demo(tmp_path, *args, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ("TELEGRAM_TOKEN", "DEMO")}
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "main.py"), *args],
        cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=300,
    )


def test_demo_flag_runs_offline_and_writes_out_jpg(tmp_path):
    res = run_demo(tmp_path, "--demo")
    assert res.returncode == 0, res.stdout + res.stderr
    assert "Green mass:" in res.stdout
    assert "Plants/Leaves:" in res.stdout
    out = cv2.imread(str(tmp_path / "out.jpg"))
    assert out is not None and out.shape[0] > 0
    assert (tmp_path / "demo_metrics.db").exists()
    assert not (tmp_path / "plant_metrics.db").exists()


def test_demo_env_variable(tmp_path):
    res = run_demo(tmp_path, env_extra={"DEMO": "1"})
    assert res.returncode == 0, res.stdout + res.stderr
    assert (tmp_path / "out.jpg").exists()


def test_normal_mode_still_requires_token(tmp_path):
    res = run_demo(tmp_path)
    assert res.returncode == 1
    assert "TELEGRAM_TOKEN not set" in res.stdout


def test_sample_generator_is_deterministic(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "sample"))
    import make_sample
    a = cv2.imread(make_sample.make_sample(str(tmp_path / "a.jpg")))
    b = cv2.imread(make_sample.make_sample(str(tmp_path / "b.jpg")))
    assert (a == b).all()
