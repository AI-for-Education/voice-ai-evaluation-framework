from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
LAUNCHER = REPOSITORY / "scripts/B_infer/run_onnxruntime_emulator_inference.sh"
BACKEND = "inference.runtimes.onnxruntime.android.emulator_infer"


@pytest.fixture(scope="module")
def bash() -> Path:
    """Prefer Git Bash over Windows' unrelated WSL launcher."""
    candidates: list[Path] = []
    if os.name == "nt" and (git := shutil.which("git")):
        install = Path(git).resolve().parent.parent
        candidates.extend([install / "bin/bash.exe", install / "usr/bin/bash.exe"])
    if found := shutil.which("bash"):
        candidates.append(Path(found))
    errors = []
    for candidate in dict.fromkeys(candidates):
        if not candidate.is_file():
            continue
        try:
            result = subprocess.run(
                [str(candidate), "--noprofile", "--norc", "-c", "printf ready"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(str(exc))
            continue
        if result.returncode == 0 and result.stdout == "ready":
            return candidate
        errors.append(result.stderr.strip())
    pytest.skip("A runnable Bash is unavailable: " + "; ".join(errors))


@pytest.fixture
def host(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    tools = tmp_path / "user selected tools"
    tools.mkdir()
    interpreter = tools / "mock python.sh"
    interpreter.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        "if [[ ${1:-} == -c ]]; then\n"
        "  printf '%s\\n' \"${HOST_PATH_SEPARATOR:-:}\"\n"
        "  exit 0\n"
        "fi\n"
        "printf '%s\\0' \"$@\" > \"$HOST_CAPTURE\"\n"
        "printf '%s\\0%s\\0' \"$PWD\" \"$PYTHONPATH\" > \"$HOST_ENV_CAPTURE\"\n"
        'printf \'%s\' "${MSYS_NO_PATHCONV-unset}" > "$HOST_ENV_CAPTURE.native-policy"\n'
        "exit \"${HOST_EXIT_CODE:-0}\"\n",
        encoding="utf-8",
        newline="\n",
    )
    interpreter.chmod(0o755)
    caller = tmp_path / "unrelated caller directory"
    caller.mkdir()
    env = os.environ.copy()
    for name in ("VOICE_EVAL_PYTHON", "VOICE_EVAL_REPOSITORY_ROOT", "PYTHONPATH"):
        env.pop(name, None)
    env.pop("MSYS_NO_PATHCONV", None)
    env["HOST_CAPTURE"] = (tmp_path / "arguments.bin").as_posix()
    env["HOST_ENV_CAPTURE"] = (tmp_path / "environment.bin").as_posix()
    return interpreter, caller, env


def run_launcher(
    bash: Path,
    caller: Path,
    env: dict[str, str],
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            str(bash),
            "--noprofile",
            "--norc",
            LAUNCHER.as_posix(),
            *arguments,
        ],
        cwd=caller,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def nul_values(path: str) -> list[str]:
    return Path(path).read_bytes().decode("utf-8").rstrip("\0").split("\0")


@pytest.mark.parametrize("assignment", [False, True])
def test_explicit_host_python_preserves_backend_arguments(
    bash: Path, host: tuple[Path, Path, dict[str, str]], assignment: bool
) -> None:
    interpreter, caller, env = host
    env["VOICE_EVAL_PYTHON"] = "an-unavailable-environment-interpreter"
    selector = (
        ["--python=" + interpreter.as_posix()]
        if assignment
        else ["--python", interpreter.as_posix()]
    )
    arguments = [
        "--sdk_root",
        "C:/user chosen SDK/Android",
        "--java_home",
        "D:/user chosen JDK",
        "--avd_home",
        "C:/user chosen phone registry",
        "--avd_name",
        "User's phone $(touch should-not-exist)",
        "--emulator_port=5558",
        "--input",
        "input with spaces; $(echo untouched).jsonl",
        "--",
        "--python",
        "preserved backend argument",
        "",
        "--help",
    ]
    result = run_launcher(bash, caller, env, *selector, *arguments)
    assert result.returncode == 0, result.stderr
    assert Path(env["HOST_ENV_CAPTURE"] + ".native-policy").read_text() == "unset"
    assert nul_values(env["HOST_CAPTURE"]) == [
        "-m",
        BACKEND,
        *arguments[: arguments.index("--")],
        *arguments[arguments.index("--") + 1 :],
    ]
    working_directory, python_path = nul_values(env["HOST_ENV_CAPTURE"])
    assert working_directory.replace("\\", "/").lower().endswith(
        "/" + REPOSITORY.name.lower()
    )
    assert "/src" in python_path.replace("\\", "/")
    assert not (caller / "should-not-exist").exists()


def test_environment_interpreter_and_exit_status_are_respected(
    bash: Path, host: tuple[Path, Path, dict[str, str]]
) -> None:
    interpreter, caller, env = host
    env["VOICE_EVAL_PYTHON"] = interpreter.as_posix()
    env["HOST_EXIT_CODE"] = "37"
    result = run_launcher(bash, caller, env, "--stage", "status")
    assert result.returncode == 37, result.stderr
    assert nul_values(env["HOST_CAPTURE"]) == [
        "-m", BACKEND, "--stage", "status"
    ]


def test_relative_interpreter_is_resolved_from_callers_directory(
    bash: Path, host: tuple[Path, Path, dict[str, str]]
) -> None:
    interpreter, caller, env = host
    relative = os.path.relpath(interpreter, caller).replace("\\", "/")
    result = run_launcher(bash, caller, env, "--python", relative, "--stage=status")
    assert result.returncode == 0, result.stderr
    assert nul_values(env["HOST_CAPTURE"]) == ["-m", BACKEND, "--stage=status"]


def test_python3_on_path_is_used_when_no_interpreter_is_selected(
    bash: Path, host: tuple[Path, Path, dict[str, str]]
) -> None:
    interpreter, caller, env = host
    python3 = interpreter.with_name("python3")
    python3.write_bytes(interpreter.read_bytes())
    python3.chmod(0o755)
    env["PATH"] = str(python3.parent) + os.pathsep + env["PATH"]
    result = run_launcher(bash, caller, env, "--stage", "status")
    assert result.returncode == 0, result.stderr
    assert nul_values(env["HOST_CAPTURE"]) == ["-m", BACKEND, "--stage", "status"]


def test_repository_override_selects_a_different_checkout_with_spaces(
    bash: Path, host: tuple[Path, Path, dict[str, str]], tmp_path: Path
) -> None:
    interpreter, caller, env = host
    alternate = tmp_path / "alternate user selected checkout"
    (alternate / "src").mkdir(parents=True)
    (alternate / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    env["VOICE_EVAL_REPOSITORY_ROOT"] = alternate.as_posix()
    result = run_launcher(bash, caller, env, "--python", interpreter.as_posix())
    assert result.returncode == 0, result.stderr
    working_directory, python_path = nul_values(env["HOST_ENV_CAPTURE"])
    assert working_directory.endswith("/" + alternate.name)
    assert alternate.name + "/src" in python_path


def test_invalid_repository_override_fails_before_backend_invocation(
    bash: Path, host: tuple[Path, Path, dict[str, str]]
) -> None:
    interpreter, caller, env = host
    env["VOICE_EVAL_REPOSITORY_ROOT"] = "missing user checkout"
    result = run_launcher(bash, caller, env, "--python", interpreter.as_posix())
    assert result.returncode != 0
    assert "repository" in result.stderr.lower()
    assert not Path(env["HOST_CAPTURE"]).exists()


def test_invalid_interpreter_probe_is_rejected(
    bash: Path, host: tuple[Path, Path, dict[str, str]]
) -> None:
    interpreter, caller, env = host
    env["HOST_PATH_SEPARATOR"] = "invalid separator"
    result = run_launcher(bash, caller, env, "--python", interpreter.as_posix())
    assert result.returncode != 0
    assert "--python" in result.stderr
    assert not Path(env["HOST_CAPTURE"]).exists()


@pytest.mark.parametrize("arguments", [["--python"], ["--python="], ["--python", ""]])
def test_missing_python_value_fails_before_backend_invocation(
    bash: Path,
    host: tuple[Path, Path, dict[str, str]],
    arguments: list[str],
) -> None:
    _, caller, env = host
    result = run_launcher(bash, caller, env, *arguments)
    assert result.returncode != 0
    assert "--python" in result.stderr
    assert not Path(env["HOST_CAPTURE"]).exists()


def test_help_needs_no_host_interpreter_or_android_installation(
    bash: Path, host: tuple[Path, Path, dict[str, str]]
) -> None:
    _, caller, env = host
    env["VOICE_EVAL_PYTHON"] = "an-unavailable-interpreter"
    result = run_launcher(bash, caller, env, "--help")
    assert result.returncode == 0, result.stderr
    assert "--python" in result.stdout
    assert "--sdk_root" in result.stdout
    assert not Path(env["HOST_CAPTURE"]).exists()


def test_repository_override_and_existing_pythonpath_reach_native_python(
    bash: Path, host: tuple[Path, Path, dict[str, str]], tmp_path: Path
) -> None:
    _, caller, env = host
    probe = tmp_path / "existing python imports"
    probe.mkdir()
    (probe / "sitecustomize.py").write_text(
        "import json, os, sys\n"
        "if sys.argv and sys.argv[0] == '-m':\n"
        "    with open(os.environ['HOST_NATIVE_CAPTURE'], 'w', encoding='utf-8') as f:\n"
        "        json.dump({'cwd': os.getcwd(), 'sys_path': sys.path, 'argv': sys.argv}, f)\n"
        "    os._exit(0)\n",
        encoding="utf-8",
    )
    capture = tmp_path / "native python.json"
    env["PYTHONPATH"] = str(probe)
    env["VOICE_EVAL_REPOSITORY_ROOT"] = str(REPOSITORY)
    env["HOST_NATIVE_CAPTURE"] = str(capture)
    result = run_launcher(
        bash, caller, env, "--python", sys.executable.replace("\\", "/"), "--", "--help"
    )
    assert result.returncode == 0, result.stderr
    assert capture.is_file(), "The existing PYTHONPATH did not reach the host interpreter"
    evidence = json.loads(capture.read_text(encoding="utf-8"))
    assert Path(evidence["cwd"]).resolve() == REPOSITORY
    paths = {Path(path).resolve() for path in evidence["sys_path"] if path}
    assert REPOSITORY / "src" in paths
    assert REPOSITORY in paths
    assert probe in paths
    assert evidence["argv"] == ["-m", "--help"]
