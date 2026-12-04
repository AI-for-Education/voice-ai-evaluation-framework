"""External tool selectors use supplied executables without installation guesses."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MATRIX = "scripts/B_infer/run_bookbot_zipformer_matrix.sh"
BOOKBOT_DOWNLOAD = "scripts/B_infer/download_bookbot_zipformer_models.sh"


@pytest.fixture
def bash():
    candidates = []
    if os.name == "nt" and (git := shutil.which("git")):
        install = Path(git).resolve().parent.parent
        candidates.extend([install / "bin/bash.exe", install / "usr/bin/bash.exe"])
    if found := shutil.which("bash"):
        candidates.append(Path(found))
    for executable in dict.fromkeys(candidates):
        if not executable.is_file():
            continue
        try:
            result = subprocess.run(
                [str(executable), "--noprofile", "--norc", "-c", "printf ready"],
                capture_output=True, text=True, timeout=15, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0 and result.stdout == "ready":
            return str(executable)
    pytest.skip("A runnable Bash is required for shell launcher checks")


@pytest.fixture
def checkout(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    return tmp_path


def _copy(checkout, relative):
    target = checkout / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / relative, target)
    if target.suffix == ".sh" and target.parent.name != "shared":
        for helper in (ROOT / "scripts/shared").glob("*.sh"):
            shared = checkout / "scripts/shared" / helper.name
            shared.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(helper, shared)
    return target


def _tool(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + source, encoding="utf-8", newline="\n")
    path.chmod(0o755)
    return path.as_posix()


def _environment(checkout, **overrides):
    env = dict(os.environ)
    for key in ("VOICE_EVAL_DOCKER_BIN", "VOICE_EVAL_HF_BIN", "HF_HUB_CACHE", "HF_HOME"):
        env.pop(key, None)
    env.update(
        VOICE_EVAL_REPOSITORY_ROOT=checkout.as_posix(),
        TEST_TOOL_LOG=(checkout / "tool-calls.txt").as_posix(),
        **overrides,
    )
    return env


def _run(bash, script, arguments, env):
    return subprocess.run(
        [bash, str(script), *arguments], env=env, capture_output=True, text=True,
        timeout=30, check=False,
    )


LOG_ARGUMENTS = 'printf "%s\\t" "$@" >> "$TEST_TOOL_LOG"\nprintf "\\n" >> "$TEST_TOOL_LOG"\n'

DOCKER_ARGUMENTS = LOG_ARGUMENTS + r"""
if [[ "${1:-}" == compose && "${2:-}" == config ]]; then
  [[ "${MOCK_CONFIG_UNAVAILABLE:-0}" == 0 ]] || exit 1
  printf '%s\r\n' 'selected/compose-override:review'
fi
"""


def _synthetic_checksums(checkout, payload):
    relative = "src/inference/evidence/bookbot_zipformer_artifacts.sha256"
    digest = hashlib.sha256(payload).hexdigest()
    rows = []
    for line in (ROOT / relative).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            _, path = line.split(maxsplit=1)
            rows.append(f"{digest}  {path}\n")
    destination = checkout / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(rows), encoding="utf-8", newline="\n")


DOCKER_INFERENCE_WRAPPERS = {
    "run_nemo_inference.sh",
    "run_transformers_inference.sh",
    "run_sherpa_onnx_inference.sh",
    "run_torch_inference.sh",
    "run_onnxruntime_inference.sh",
    "run_onnxruntime_android_inference.sh",
    "run_multimodal_inference.sh",
    "run_phi4_multimodal_inference.sh",
    "run_qwen_omni_inference.sh",
    "run_omnilingual_inference.sh",
    "run_openrouter_inference.sh",
}


def test_docker_inference_wrapper_inventory_is_complete():
    launchers = ROOT / "scripts/B_infer"
    discovered = {
        path.name for path in launchers.glob("*.sh")
        if "pipeline_execution_environment_docker_args" in path.read_text(encoding="utf-8")
    }
    assert discovered == DOCKER_INFERENCE_WRAPPERS


@pytest.mark.parametrize("relative", sorted(
    str(path.relative_to(ROOT)).replace("\\", "/")
    for path in (ROOT / "scripts/B_infer").glob("*.sh")
    if "pipeline_execution_environment_docker_args" in path.read_text(encoding="utf-8")
))
def test_inference_wrappers_use_selected_docker_for_inspection_and_run(bash, checkout, relative):
    launcher = _copy(checkout, relative)
    docker = _tool(checkout / "external tools/custom docker", DOCKER_ARGUMENTS)
    result = _run(bash, launcher, ["--audio_manifest", "input with spaces.jsonl"],
                  _environment(checkout, VOICE_EVAL_DOCKER_BIN=docker))
    assert result.returncode == 0, result.stderr
    calls = (checkout / "tool-calls.txt").read_text(encoding="utf-8").splitlines()
    assert calls[0].startswith("compose\tconfig\t--images\t")
    assert sum(line.startswith("image\tinspect\t") for line in calls) == 2
    assert len(calls) == 4
    assert all("selected/compose-override:review" in line for line in calls[1:])
    assert "PIPELINE_IMAGE_REFERENCE=selected/compose-override:review\t" in calls[-1]
    service = calls[0].rstrip("\t").split("\t")[-1]
    run = calls[-1].rstrip("\t").split("\t")
    assert run[run.index("python3") - 1] == service
    assert f"PIPELINE_COMPOSE_SERVICE={service}" in run
    assert f"PIPELINE_LAUNCHER={relative}" in run
    assert "compose\t" in calls[-1] and "run\t" in calls[-1]
    assert "--audio_manifest\tinput with spaces.jsonl\t" in calls[-1]


def test_unavailable_image_identity_does_not_block_the_launcher(bash, checkout):
    launcher = _copy(checkout, "scripts/B_infer/run_torch_inference.sh")
    docker = _tool(checkout / "selected docker", DOCKER_ARGUMENTS)
    result = _run(bash, launcher, ["--help"], _environment(
        checkout, VOICE_EVAL_DOCKER_BIN=docker, MOCK_CONFIG_UNAVAILABLE="1",
    ))
    assert result.returncode == 0, result.stderr
    calls = (checkout / "tool-calls.txt").read_text(encoding="utf-8").splitlines()
    assert len(calls) == 2
    assert calls[0].startswith("compose\tconfig\t")
    assert calls[1].startswith("compose\trun\t")
    assert "PIPELINE_IMAGE_REFERENCE=\t" in calls[1]


@pytest.mark.parametrize("platform", ["Windows_NT", "Linux"])
@pytest.mark.parametrize("relative,arguments,expected_calls", [
    ("scripts/A_prepare/run_make_ref_manifest.sh", [
        "--dataset_root", "dataset with spaces",
        "--passages_csv", "passages with spaces.csv",
        "--output_jsonl", "output with spaces/reference.jsonl",
    ], 1),
    ("scripts/A_prepare/run_build_reference_views.sh", [
        "--dataset_root", "dataset with spaces",
        "--manifest_in", "reference with spaces.jsonl",
        "--g2p-tool", "africa_g2p",
    ], 1),
    ("scripts/A_prepare/run_segment.sh", [
        "--textgrid_root", "textgrids with spaces",
        "--manifest_in", "reference input.jsonl",
        "--manifest_out", "reference output.jsonl",
        "--segments_out_root", "segments with spaces",
    ], 1),
    ("scripts/C_evaluate/run_nemo_offline_eval.sh", [
        "--dataset_root", "dataset with spaces",
        "--nemo_hyp_manifest", "predictions with spaces.jsonl",
        "--output_dir", "scoring outputs with spaces",
    ], 3),
])
def test_prepare_and_nemo_wrappers_use_platform_appropriate_user(
    bash, checkout, platform, relative, arguments, expected_calls,
):
    launcher = _copy(checkout, relative)
    docker = _tool(checkout / "external tools/selected docker", LOG_ARGUMENTS)
    result = _run(
        bash, launcher, arguments,
        _environment(checkout, OS=platform, VOICE_EVAL_DOCKER_BIN=docker),
    )
    assert result.returncode == 0, result.stderr
    calls = [
        line.rstrip("\t").split("\t")
        for line in (checkout / "tool-calls.txt").read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls) == expected_calls
    for call in calls:
        assert call[:2] == ["compose", "run"]
        assert ("--user" in call) is (platform != "Windows_NT")
        if "--user" in call:
            assert re.fullmatch(r"[0-9]+:[0-9]+", call[call.index("--user") + 1])


def test_html_launcher_forwards_arguments_to_the_supported_module(bash, checkout):
    launcher = _copy(checkout, "scripts/C_evaluate/run_leaderboard_html.sh")
    docker = _tool(checkout / "external tools/selected docker", LOG_ARGUMENTS)
    arguments = [
        "--leaderboards-root", "leaderboards with spaces",
        "--g2p-system-id", "synthetic-system",
        "--output", "exports with spaces/leaderboard.html",
    ]

    result = _run(
        bash, launcher, arguments,
        _environment(checkout, VOICE_EVAL_DOCKER_BIN=docker),
    )

    assert result.returncode == 0, result.stderr
    calls = (checkout / "tool-calls.txt").read_text(encoding="utf-8").splitlines()
    assert len(calls) == 1
    forwarded = calls[0].rstrip("\t").split("\t")
    assert forwarded[:2] == ["compose", "run"]
    assert forwarded[forwarded.index("--entrypoint") + 1] == "python3"
    module_index = forwarded.index("-m")
    assert forwarded[module_index - 1] == "egra-eval"
    assert forwarded[module_index + 1] == "evaluate.reporting.build_leaderboard_html"
    assert forwarded[module_index + 2:] == arguments


def test_matrix_cli_docker_selector_reaches_build_and_all_child_launchers(bash, checkout):
    launcher = _copy(checkout, MATRIX)
    for relative in (
        "scripts/shared/execution_environment_identity.sh",
        "scripts/shared/runtime_environment.sh",
        "scripts/B_infer/run_torch_inference.sh",
        "scripts/B_infer/run_sherpa_onnx_inference.sh",
    ):
        _copy(checkout, relative)
    manifest = "manifest with spaces.jsonl"
    required = launcher.read_text(encoding="utf-8").split("required_files=(", 1)[1].split("\n)", 1)[0]
    profiles = launcher.read_text(encoding="utf-8").split("profiles=(", 1)[1].split("\n)", 1)[0]
    paths = re.findall(r'"([^"\n]+)"', required) + re.findall(r'"[^"|]+\|([^"|]+)\|', profiles)
    for relative in paths:
        target = checkout / relative.replace("$MANIFEST", manifest)
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("synthetic fixture\n", encoding="utf-8", newline="\n")
    tools = checkout / "fake tools"
    _synthetic_checksums(checkout, b"synthetic fixture\n")
    checksum = checkout / "src/inference/evidence/bookbot_zipformer_artifacts.sha256"
    for row in checksum.read_text(encoding="utf-8").splitlines():
        target = checkout / row.split(maxsplit=1)[1]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"synthetic fixture\n")
    docker = _tool(tools / "selected docker", DOCKER_ARGUMENTS)
    env = _environment(checkout, VOICE_EVAL_DOCKER_BIN="missing-environment-docker")
    result = _run(bash, launcher, ["--audio-manifest", manifest, "--docker-bin", docker], env)
    assert result.returncode == 0, result.stderr
    calls = (checkout / "tool-calls.txt").read_text(encoding="utf-8").splitlines()
    assert calls[0] == "info\t"
    assert "compose\tbuild\ttorch-asr\t" in calls
    runs = [line for line in calls if line.startswith("compose\trun\t")]
    assert len(runs) == 6
    assert sum("inference.runtimes.torch.infer" in line for line in runs) == 2
    assert sum("inference.runtimes.sherpa_onnx.infer" in line for line in runs) == 4
    assert all(f"--audio_manifest\t{manifest}\t" in line for line in runs)


@pytest.mark.parametrize("selection", ["argument", "environment"])
def test_bookbot_hf_selector_runs_selected_cli_and_preserves_quoted_paths(bash, checkout, selection):
    launcher = _copy(checkout, BOOKBOT_DOWNLOAD)
    tools = checkout / "external tools"
    hf = _tool(tools / "selected hf", LOG_ARGUMENTS + r'''
printf '%s' "${MSYS_NO_PATHCONV-unset}" > "$TEST_TOOL_LOG.native-policy"
[[ "$1" == download ]]
shift 2
files=()
while [[ $# -gt 0 && "$1" != --revision ]]; do files+=("$1"); shift; done
shift 2
[[ "$1" == --local-dir ]]
destination="$2"
for relative in "${files[@]}"; do
  mkdir -p "$(dirname "$destination/$relative")"
  printf 'synthetic model fixture' > "$destination/$relative"
done
''')
    _synthetic_checksums(checkout, b"synthetic model fixture")
    env = _environment(checkout, VOICE_EVAL_HF_BIN=hf if selection == "environment" else "missing-default-hf")
    env.pop("MSYS_NO_PATHCONV", None)
    result = _run(bash, launcher, ["--hf-bin", hf] if selection == "argument" else [], env)
    assert result.returncode == 0, result.stderr
    calls = (checkout / "tool-calls.txt").read_text(encoding="utf-8").splitlines()
    assert len(calls) == 3
    assert all(line.startswith("download\tbookbot/") for line in calls)
    assert (checkout / "tool-calls.txt.native-policy").read_text() == "unset"
    assert not list(checkout.glob(".bookbot-download.*"))


@pytest.mark.parametrize("relative,option", [
    (MATRIX, "--docker-bin"), (BOOKBOT_DOWNLOAD, "--hf-bin"),
])
def test_missing_external_selector_value_fails_without_starting_tools(bash, checkout, relative, option):
    result = _run(bash, _copy(checkout, relative), [option], _environment(checkout))
    assert result.returncode == 2
    assert f"{option} requires" in result.stderr
    assert not (checkout / "tool-calls.txt").exists()


ROOT_LAUNCHERS = sorted(
    path.relative_to(ROOT).as_posix()
    for path in (ROOT / "scripts").glob("[ABC]_*/*.sh")
    if path.name != "run_onnxruntime_emulator_inference.sh"
)


def test_stage_launcher_inventory_is_not_empty():
    assert ROOT_LAUNCHERS


@pytest.mark.parametrize("relative", ROOT_LAUNCHERS)
@pytest.mark.parametrize("root_style", ["posix_absolute", "windows_absolute", "relative"])
def test_invalid_repository_override_is_rejected_without_starting_tools(
    bash, checkout, relative, root_style,
):
    launcher = _copy(checkout, relative)
    tool = _tool(checkout / "external tools/must not start", LOG_ARGUMENTS)
    invalid_roots = {
        "posix_absolute": "/unavailable-checkout-" + checkout.name,
        "windows_absolute": "Z:" + chr(92) + "unavailable-checkout-" + checkout.name,
        "relative": "missing checkout",
    }
    env = _environment(checkout, VOICE_EVAL_DOCKER_BIN=tool, VOICE_EVAL_HF_BIN=tool)
    env["VOICE_EVAL_REPOSITORY_ROOT"] = invalid_roots[root_style]
    result = subprocess.run(
        [bash, "--noprofile", "--norc", launcher.as_posix(), "--help"],
        cwd=checkout, env=env, capture_output=True, text=True,
        timeout=5, check=False,
    )
    assert result.returncode != 0
    assert "VOICE_EVAL_REPOSITORY_ROOT" in result.stderr
    assert "docker-compose.yml and src/" in result.stderr
    assert not (checkout / "tool-calls.txt").exists()


def test_inference_launcher_discovers_relocated_checkout_from_unrelated_cwd(
    bash, checkout, tmp_path,
):
    relocated = checkout / "relocated checkout with spaces"
    (relocated / "src").mkdir(parents=True)
    (relocated / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")
    _copy(relocated, "scripts/shared/execution_environment_identity.sh")
    _copy(relocated, "scripts/shared/runtime_environment.sh")
    launcher = _copy(relocated, "scripts/B_infer/run_torch_inference.sh")
    docker = _tool(relocated / "external tools/custom docker", DOCKER_ARGUMENTS)
    caller = tmp_path / "unrelated caller directory"
    caller.mkdir()
    env = _environment(relocated, VOICE_EVAL_DOCKER_BIN=docker)
    env.pop("VOICE_EVAL_REPOSITORY_ROOT")
    result = subprocess.run(
        [bash, "--noprofile", "--norc", launcher.as_posix(), "--help"],
        cwd=caller, env=env, capture_output=True, text=True,
        timeout=5, check=False,
    )
    assert result.returncode == 0, result.stderr
    calls = (relocated / "tool-calls.txt").read_text(encoding="utf-8").splitlines()
    assert len(calls) == 4
    assert "compose" in calls[-1]
