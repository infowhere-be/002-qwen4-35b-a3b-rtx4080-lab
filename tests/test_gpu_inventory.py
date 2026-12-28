"""NVML inventory is fail-closed (C02): a failing query or any foreign process means the GPU is busy."""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "remote", "gpu_inventory.sh")


def run(tmp_path, nvsmi_body, own=""):
    mock = tmp_path / "bin"; mock.mkdir(exist_ok=True)
    f = mock / "nvidia-smi"; f.write_text("#!/usr/bin/env bash\n" + nvsmi_body + "\n"); f.chmod(0o755)
    env = dict(os.environ, PATH=f"{mock}:{os.environ['PATH']}")
    r = subprocess.run(["bash", "-c", f'. "{LIB}"; gpu_foreign "{own}"; echo "rc=$?"'], env=env, capture_output=True, text=True)
    return r.stdout


def test_free_when_no_process(tmp_path):
    assert run(tmp_path, "exit 0").strip() == "rc=1"


def test_busy_when_foreign_process(tmp_path):
    out = run(tmp_path, 'echo "4242, python3, 5130"')
    assert "4242, python3, 5130" in out and out.strip().endswith("rc=0")


def test_own_pid_is_not_foreign(tmp_path):
    assert run(tmp_path, 'echo "100, llama-server, 14000"', own="100 7").strip() == "rc=1"
    out = run(tmp_path, 'printf "100, llama-server, 14000\\n4242, x, 5130\\n"', own="100")
    assert "4242" in out and "llama-server" not in out and out.strip().endswith("rc=0")


def test_fail_closed_when_query_fails(tmp_path):
    out = run(tmp_path, "echo 'Failed to initialize NVML' >&2; exit 9")
    assert "fail-closed" in out and out.strip().endswith("rc=0")


def test_fail_closed_when_output_is_not_a_table(tmp_path):
    out = run(tmp_path, "echo 'No devices were found'; exit 0")
    assert "fail-closed" in out and out.strip().endswith("rc=0")
