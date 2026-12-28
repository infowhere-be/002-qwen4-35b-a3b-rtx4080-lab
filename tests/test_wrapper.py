"""Wrapper behaviour with a mocked ssh/scp (no server): QWEN3 unset / empty / set (C04), suite text (C11), and that
qwen4-lab-stop.sh stops only the run recorded in LAST."""
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MOCK_SSH = r'''#!/usr/bin/env bash
# mock ssh: drops options and the host, then runs the command text through bash like a remote login shell would
while [ "$1" = -o ]; do shift 2; done
shift   # host
cmd="$*"
echo "$cmd" >> "$MOCK_DIR/ssh.log"
case "$cmd" in
  *MemAvailable*) echo 64 ;;
  *"df -BG"*) echo 500 ;;
  *nohup*|*qwen4.run*) bash -c "$cmd" ;;      # only what the test inspects runs; diagnosis, prepare... are no-ops
esac
'''
MOCK_NOHUP = r'''#!/usr/bin/env bash
: > "$MOCK_DIR/nohup.args"; for a in "$@"; do printf '%s\0' "$a" >> "$MOCK_DIR/nohup.args"; done
'''


def env_for(tmp_path, **extra):
    mock = tmp_path / "bin"; mock.mkdir(exist_ok=True)
    for name, body in (("ssh", MOCK_SSH), ("nohup", MOCK_NOHUP), ("scp", "#!/usr/bin/env bash\nexit 0\n")):
        f = mock / name; f.write_text(body); f.chmod(0o755)
    home = tmp_path / "home"; home.mkdir(exist_ok=True)
    env = dict(os.environ, PATH=f"{mock}:{os.environ['PATH']}", HOME=str(home), MOCK_DIR=str(tmp_path), QWEN4_HOST="u@h",
               CONFIRM="y", START_AT="now", NO_COLOR="1")
    for k in ("QWEN3", "SUITE", "SCENARIOS", "OLLAMA_CTX_HEADROOM"):
        env.pop(k, None)
    env.update(extra)
    return env


def bench_args(tmp_path):
    for _ in range(100):                      # the remote command is backgrounded with &
        if (tmp_path / "nohup.args").exists() and (tmp_path / "nohup.args").stat().st_size:
            break
        time.sleep(0.05)
    raw = (tmp_path / "nohup.args").read_bytes().split(b"\0")[:-1]
    args = [a.decode() for a in raw]
    i = args.index("_")
    return args[i + 1:]          # RUN_ID REMOTE_DIR DELAY LAB_TZ SPEED_ONLY SUITE DEADLINE WAIT_MAX HEADROOM TAG SCEN CTXS RUNS MEM QWEN3


def run_wrapper(tmp_path, **extra):
    r = subprocess.run(["bash", os.path.join(ROOT, "qwen4-lab.sh")], env=env_for(tmp_path, **extra), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r


def test_qwen3_unset_uses_default(tmp_path):
    run_wrapper(tmp_path)
    assert bench_args(tmp_path)[-1] == "qwen3:14b"


def test_qwen3_empty_disables_the_phase(tmp_path):
    run_wrapper(tmp_path, QWEN3="")
    a = bench_args(tmp_path)
    assert a[-1] == "" and len(a) == 15


def test_qwen3_set(tmp_path):
    run_wrapper(tmp_path, QWEN3="phi4:14b")
    assert bench_args(tmp_path)[-1] == "phi4:14b"


def test_values_with_spaces_arrive_as_single_arguments(tmp_path):
    run_wrapper(tmp_path, SCENARIOS="B D OLLAMA", CONTEXTS="8192 16384", SUITE="hard", OLLAMA_CTX_HEADROOM="1.5")
    a = bench_args(tmp_path)
    assert a[5] == "hard" and a[8] == "1.5" and a[10] == "B D OLLAMA" and a[11] == "8192 16384"


def test_confirmation_text_follows_the_suite(tmp_path):
    hard = run_wrapper(tmp_path, SUITE="hard").stdout
    easy = run_wrapper(tmp_path, SUITE="easy").stdout
    assert "24 questions" in hard and "10 invented facts" not in hard
    assert "10 invented facts" in easy and "24 questions" not in easy


def test_stop_only_kills_the_run_in_last(tmp_path):
    env = env_for(tmp_path)
    home = tmp_path / "home"
    runs = home / "qwen4-bench" / "runs"; (runs / "RUN_A").mkdir(parents=True); (runs / "RUN_B").mkdir(parents=True)
    mine = subprocess.Popen(["bash", "-c", "sleep 60; :", "_", "RUN_A"], start_new_session=True)
    other = subprocess.Popen(["bash", "-c", "sleep 60; :", "_", "RUN_B"], start_new_session=True)
    (runs / "RUN_A" / "lab.pgid").write_text(str(mine.pid)); (runs / "RUN_B" / "lab.pgid").write_text(str(other.pid))
    (runs / "LAST").write_text(str(runs / "RUN_A"))
    state = tmp_path / "containers"; state.write_text("c1\n")
    docker = tmp_path / "bin" / "docker"
    docker.write_text(f'''#!/usr/bin/env bash
echo "$*" >> "{tmp_path}/docker.log"
case "$*" in
  *"label=qwen4.run=RUN_A"*"-aq"*|*"-aq"*"label=qwen4.run=RUN_A"*) cat "{state}" ;;
  "rm -f c1") : > "{state}" ;;
esac
''')
    docker.chmod(0o755)
    try:
        r = subprocess.run(["bash", os.path.join(ROOT, "qwen4-lab-stop.sh")], env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0 and "PASS-stopped" in r.stdout, r.stdout + r.stderr
        mine.wait(timeout=10)
        assert mine.returncode is not None and other.poll() is None          # the other run is untouched
        log = (tmp_path / "docker.log").read_text()
        assert "rm -f c1" in log and "name=" not in log                      # by label only, never by name prefix
        assert "pkill" not in open(os.path.join(ROOT, "qwen4-lab-stop.sh")).read().replace("`pkill -f`", "")
    finally:
        for p in (mine, other):
            try: os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError): pass
