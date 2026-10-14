"""Run the pinned Kotlin ASR engine on an Android virtual device via ADB.

Python orchestrates transport and the existing output contract; it never executes
the model. The default limit is a 24-recording pilot, not the complete dataset.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from uuid import uuid4
import wave

import yaml

from inference.contracts import TranscriptionResult
from inference.onnxruntime.android_backend import (
    ANDROID_MODEL_SHA256, ANDROID_REFERENCE_REVISION, verify_android_bundle,
)
from inference.profile import load_profile, resolve_model_path
from inference.provenance import file_identity, sha256_file
from inference.runner import run_backend

REPOSITORY = Path(__file__).resolve().parents[2]
PACKAGE = "com.example.nemoasrdemo"
LABEL = "Virtual Android — real app test"
CONFIG_KEYS = {
    "schema_version", "display_name", "sdk_root", "java_home", "workspace",
    "avd_name", "emulator_port", "api_level", "abi", "system_image", "ram_mb",
    "reference_repository", "reference_revision", "app_id", "onnxruntime_version",
    "boot_timeout_seconds", "test_timeout_seconds",
}


def load_emulator_config(path: str | Path) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != CONFIG_KEYS:
        raise ValueError("Emulator config must define exactly the documented keys")
    if data["schema_version"] != 1:
        raise ValueError("Unsupported emulator config schema")
    for key in ("sdk_root", "java_home", "workspace", "avd_name", "system_image"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"Emulator {key} must be a non-empty string")
    for key in ("api_level", "ram_mb", "boot_timeout_seconds", "test_timeout_seconds"):
        if type(data[key]) is not int or data[key] <= 0:
            raise ValueError(f"Emulator {key} must be a positive integer")
    port = data["emulator_port"]
    if type(port) is not int or port % 2 or not 5554 <= port <= 5682:
        raise ValueError("emulator_port must be an even port between 5554 and 5682")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", data["avd_name"]):
        raise ValueError("avd_name must contain only letters, numbers, _ and -")
    if data["abi"] != "x86_64" or data["system_image"] != f"system-images;android-{data['api_level']};google_apis;x86_64":
        raise ValueError("Expected a Google APIs x86_64 image matching api_level")
    if (data["reference_revision"] != ANDROID_REFERENCE_REVISION
            or data["reference_repository"] != "https://github.com/AI-for-Education/nemoasr-android.git"
            or data["app_id"] != PACKAGE or data["onnxruntime_version"] != "1.22.0"
            or data["display_name"] != LABEL):
        raise ValueError("This adapter requires the pinned Android demo and runtime")
    workspace = (REPOSITORY / data["workspace"]).resolve()
    if not workspace.is_relative_to(REPOSITORY / "input_output_data" / "output"):
        raise ValueError("Emulator workspace must be below input_output_data/output")
    return data


def run_command(args: list[str], *, timeout: int = 120, env=None, cwd=None, input=None, check=True):
    result = subprocess.run(args, input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=timeout, env=env, cwd=cwd)
    if check and result.returncode:
        diagnostic = result.stderr if input is not None else result.stdout + result.stderr
        detail = diagnostic.decode("utf-8", errors="replace")[-6000:]
        raise RuntimeError(f"Command failed: {args[0]}\n{detail}")
    return result


def validate_android_evidence(evidence: dict, config: dict, vocab_sha256: str) -> None:
    expected = {
        "android_app_executed": True, "physical_device_validated": False,
        "api_level": config["api_level"], "app_id": PACKAGE,
        "onnxruntime_version": config["onnxruntime_version"],
        "model_sha256": ANDROID_MODEL_SHA256, "vocab_sha256": vocab_sha256,
        "intra_op_threads": 1, "inter_op_threads": 1,
    }
    for key, value in expected.items():
        if key not in evidence or type(evidence[key]) is not type(value) or evidence[key] != value:
            raise RuntimeError(f"Android execution evidence mismatch: {key}")
    if not evidence.get("supported_abis") or evidence["supported_abis"][0] != config["abi"]:
        raise RuntimeError("Android ABI does not match the requested virtual device")


def validate_results(rows: list[dict], items: list[dict]) -> list[TranscriptionResult]:
    if len(rows) != len(items):
        raise RuntimeError("Android returned incomplete results")
    results = []
    for row, item in zip(rows, items):
        if row.get("audio_filepath") != item["audio_filepath"] or row.get("audio_sha256") != item["audio_sha256"]:
            raise RuntimeError("Android result order or WAV identity mismatch")
        if not isinstance(row.get("pred_text"), str):
            raise RuntimeError("Android returned invalid pred_text")
        results.append(TranscriptionResult(item["audio_filepath"], item["duration"],
                                            row["pred_text"], row.get("error")))
    return results


class AndroidEmulatorBackend:
    def __init__(self, profile, model_path: Path, config_path: str | Path):
        if profile.adapter != "android_app" or profile.decoding.strategy != "greedy":
            raise ValueError("Emulator inference requires the android_app/greedy profile")
        if profile.pipeline_contract.execution_stack != "android_app_on_emulator":
            raise ValueError("Emulator inference requires its own execution contract")
        self.config_path = Path(config_path)
        self.config = load_emulator_config(config_path)
        self.model_path = Path(model_path)
        self.verified = verify_android_bundle(self.model_path)
        self.vocab_sha256 = self.verified["vocab_sha256"]
        self.workspace = (REPOSITORY / self.config["workspace"]).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.source = self.workspace / "source"
        self.project = self.source / "android" / "NemoAsrDemo"
        self.sdk = Path(os.environ.get("ANDROID_SDK_ROOT", self.config["sdk_root"]))
        self.java = Path(os.environ.get("JAVA_HOME", self.config["java_home"]))
        self.serial = f"emulator-{self.config['emulator_port']}"
        suffix = ".exe" if os.name == "nt" else ""
        self.adb = str(self.sdk / "platform-tools" / f"adb{suffix}")
        self.emulator = str(self.sdk / "emulator" / f"emulator{suffix}")
        self.apk = self.project / "app/build/outputs/apk/debug/app-debug.apk"
        self.test_apk = self.project / "app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk"
        self.android_observations = []
        self.timings = []
        self.device_observations = {}
        self.apk_sha256 = None
        self.ready = False

    def adb_command(self, *args, **kwargs):
        return run_command([self.adb, "-s", self.serial, *args], **kwargs)

    def write_device_file(self, remote: str, contents: bytes) -> None:
        # Use ADB's file-sync protocol: stdin-based shell writes can truncate
        # binary files on Windows despite reporting a successful exit.
        staging = "/data/local/tmp/evaluation_transfer_" + uuid4().hex
        with tempfile.NamedTemporaryFile(dir=self.workspace, suffix=".bin", delete=False) as handle:
            local = Path(handle.name)
            handle.write(contents)
        try:
            self.adb_command("push", str(local), staging)
            self.adb_command("shell", "run-as", PACKAGE, "cp", staging, remote)
            observed = self.adb_command("shell", "run-as", PACKAGE, "sha256sum", remote).stdout.decode().split()
            if not observed or observed[0] != hashlib.sha256(contents).hexdigest():
                raise RuntimeError("ADB file transfer checksum mismatch")
        finally:
            local.unlink(missing_ok=True)
            try:
                self.adb_command("shell", "rm", "-f", staging, check=False, timeout=30)
            except (OSError, subprocess.SubprocessError):
                pass

    def build(self, test_wav: Path) -> None:
        if not (self.source / ".git").is_dir():
            run_command(["git", "clone", "--no-checkout", self.config["reference_repository"], str(self.source)])
            run_command(["git", "-C", str(self.source), "checkout", "--detach", ANDROID_REFERENCE_REVISION])
        head = run_command(["git", "-C", str(self.source), "rev-parse", "HEAD"]).stdout.decode().strip()
        if head != ANDROID_REFERENCE_REVISION:
            raise RuntimeError("Android source checkout is not the pinned revision")
        run_command(["git", "-C", str(self.source), "diff", "--exit-code", "HEAD", "--",
                     "android/NemoAsrDemo/app/src/main/java", "android/NemoAsrDemo/app/build.gradle.kts",
                     "android/NemoAsrDemo/gradle/libs.versions.toml"])
        assets = self.project / "app/src/main/assets/asr"
        assets.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.model_path, assets / "model.int8.onnx")
        shutil.copyfile(self.model_path.parent / "vocab.txt", assets / "tokens.txt")
        shutil.copyfile(test_wav, assets / "test.wav")
        test = self.project / "app/src/androidTest/java/com/example/nemoasrdemo/EmulatorInferenceTest.kt"
        test.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).with_name(test.name), test)
        (self.project / "local.properties").write_text(f"sdk.dir={self.sdk.as_posix()}\n", encoding="utf-8")
        env = os.environ.copy()
        env.update(JAVA_HOME=str(self.java), ANDROID_HOME=str(self.sdk),
                   GRADLE_USER_HOME=str(self.workspace / "gradle_cache"))
        wrapper = self.project / ("gradlew.bat" if os.name == "nt" else "gradlew")
        print("[INFO] Building the pinned Android app and instrumentation APK", flush=True)
        result = run_command([str(wrapper), "--no-daemon", "assembleDebug", "assembleDebugAndroidTest"],
                             timeout=1200, env=env, cwd=self.project, check=False)
        (self.workspace / "build.log").write_bytes(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f"Android build failed; see {self.workspace / 'build.log'}\n"
                               + (result.stdout + result.stderr).decode(errors="replace")[-5000:])
        identity = {
            "source_revision": head,
            "model_sha256": self.verified["model_sha256"],
            "vocab_sha256": self.vocab_sha256,
            "test_bridge_sha256": sha256_file(Path(__file__).with_name("EmulatorInferenceTest.kt")),
            "apk_sha256": sha256_file(self.apk),
            "test_apk_sha256": sha256_file(self.test_apk),
            "kotlin_sources": {
                name: sha256_file(self.project / "app/src/main/java/com/example/nemoasrdemo" / name)
                for name in ("OnnxAsrEngine.kt", "SimpleWaveReader.kt")
            },
        }
        (self.workspace / "build_identity.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")

    def ensure_device(self) -> None:
        state = self.adb_command("get-state", check=False).stdout.decode().strip()
        if state != "device":
            avds = run_command([self.emulator, "-list-avds"]).stdout.decode().splitlines()
            if self.config["avd_name"] not in avds:
                raise RuntimeError("Configured AVD is missing; create it with avdmanager as documented")
            log = (self.workspace / "emulator.log").open("ab")
            try:
                subprocess.Popen([self.emulator, "-avd", self.config["avd_name"], "-port",
                                  str(self.config["emulator_port"]), "-no-window", "-no-snapshot",
                                  "-no-audio", "-gpu", "auto", "-memory", str(self.config["ram_mb"])],
                                 stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            finally:
                log.close()
        deadline = time.monotonic() + self.config["boot_timeout_seconds"]
        while time.monotonic() < deadline:
            boot = self.adb_command("shell", "getprop", "sys.boot_completed", check=False, timeout=15)
            if boot.stdout.decode().strip() == "1":
                break
            time.sleep(2)
        else:
            raise RuntimeError("Emulator did not finish booting; see emulator.log")
        name = self.adb_command("emu", "avd", "name").stdout.decode().splitlines()[0]
        properties = {}
        for key in ("ro.kernel.qemu", "ro.boot.qemu", "ro.build.version.sdk", "ro.product.cpu.abi"):
            properties[key] = self.adb_command("shell", "getprop", key).stdout.decode().strip()
        if name != self.config["avd_name"] or "1" not in (properties["ro.kernel.qemu"], properties["ro.boot.qemu"]):
            raise RuntimeError("ADB target is not the configured Android virtual device")
        if properties["ro.build.version.sdk"] != str(self.config["api_level"]) or properties["ro.product.cpu.abi"] != self.config["abi"]:
            raise RuntimeError("Observed Android API or ABI does not match emulator configuration")
        self.device_observations = {"serial": self.serial, "avd_name": name, "properties": properties}

    def install(self) -> None:
        if not self.apk.is_file() or not self.test_apk.is_file():
            raise RuntimeError("APK is missing; run with --build first")
        identity_path = self.workspace / "build_identity.json"
        if not identity_path.is_file():
            raise RuntimeError("Verified build identity is missing; run with --build first")
        self.build_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        for key, expected in {
            "source_revision": ANDROID_REFERENCE_REVISION,
            "model_sha256": self.verified["model_sha256"],
            "vocab_sha256": self.vocab_sha256,
            "test_bridge_sha256": sha256_file(Path(__file__).with_name("EmulatorInferenceTest.kt")),
            "apk_sha256": sha256_file(self.apk), "test_apk_sha256": sha256_file(self.test_apk),
        }.items():
            if self.build_identity.get(key) != expected:
                raise RuntimeError(f"Build identity changed: {key}; run with --build first")
        self.ensure_device()
        self.adb_command("install", "-r", "-t", str(self.apk), timeout=240)
        self.adb_command("install", "-r", "-t", str(self.test_apk), timeout=120)
        installed_path = self.adb_command("shell", "pm", "path", PACKAGE).stdout.decode().strip()
        if not installed_path.startswith("package:") or "\n" in installed_path:
            raise RuntimeError("Unexpected installed APK paths")
        installed_hash = self.adb_command("shell", "sha256sum", installed_path[8:]).stdout.decode().split()[0]
        self.apk_sha256 = sha256_file(self.apk)
        if installed_hash != self.apk_sha256:
            raise RuntimeError("Installed APK checksum differs from the built app")
        self.ready = True

    def transcribe_batch(self, audio_paths):
        if not self.ready:
            self.install()
        name = "evaluation_" + uuid4().hex
        remote = f"files/{name}"
        self.adb_command("shell", "run-as", PACKAGE, "mkdir", "-p", remote)
        items = []
        for index, path in enumerate(audio_paths):
            with wave.open(path, "rb") as wav:
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                    raise ValueError("Android requires mono PCM16 WAV")
                duration = wav.getnframes() / wav.getframerate()
            filename = f"{index:05d}.wav"
            contents = Path(path).read_bytes()
            item = {"audio_filepath": path, "filename": filename, "duration": duration,
                    "audio_sha256": sha256_file(path)}
            items.append(item)
            self.write_device_file(f"{remote}/{filename}", contents)
        manifest = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items).encode("utf-8")
        self.write_device_file(f"{remote}/manifest.jsonl", manifest)
        result = self.adb_command("shell", "am", "instrument", "-w", "-r", "-e", "class",
                                  PACKAGE + ".EmulatorInferenceTest", "-e", "run_name", name,
                                  PACKAGE + ".test/androidx.test.runner.AndroidJUnitRunner",
                                  timeout=self.config["test_timeout_seconds"])
        output = result.stdout.decode("utf-8", errors="replace")
        (self.workspace / f"{name}.log").write_text(output, encoding="utf-8")
        if "OK (1 test)" not in output or "FAILURES!!!" in output or "INSTRUMENTATION_FAILED" in output:
            raise RuntimeError(f"Android instrumentation failed:\n{output[-5000:]}")
        evidence = json.loads(self.adb_command("exec-out", "run-as", PACKAGE, "cat",
                                               f"{remote}/android_metadata.json").stdout)
        validate_android_evidence(evidence, self.config, self.vocab_sha256)
        rows = [json.loads(line) for line in self.adb_command("exec-out", "run-as", PACKAGE, "cat",
                f"{remote}/results.jsonl").stdout.decode("utf-8").splitlines() if line.strip()]
        results = validate_results(rows, items)
        self.android_observations.append(evidence)
        self.timings.extend({"audio_filepath": row["audio_filepath"],
                             "android_inference_ms": row["android_inference_ms"]} for row in rows)
        return results

    def metadata(self):
        return {
            "inference_library": "onnxruntime", "adapter": "android_app", "device": "cpu",
            "provider": "CPUExecutionProvider", "display_name": LABEL,
            "execution_platform": "android_emulator", "execution_architecture": self.config["abi"],
            "mobile_hardware_emulated": True, "physical_device_validated": False,
            "android_app_executed": bool(self.android_observations),
            "validation_scope": "real_android_app_on_virtual_device",
            "artifact_target": "packaged_android_reference", "quantization": "int8",
            "selected_artifact": self.model_path.name, "selected_artifact_files": [self.model_path.name, "vocab.txt", "config.json"],
            "selected_artifact_sha256": self.verified["model_sha256"],
            "decoding_strategy": "android_greedy_ctc", "resampling": "android_linear",
            "frontend": "pinned_kotlin_android_engine", "frontend_reference_revision": ANDROID_REFERENCE_REVISION,
            "sample_rate": 16000, "features_size": 80, "num_threads": 1,
            "session_options_evidence": "explicit settings in the pinned Kotlin source; not queried from a live session",
            "onnxruntime_version_required": self.config["onnxruntime_version"],
            "onnxruntime_version": self.android_observations[-1]["onnxruntime_version"] if self.android_observations else None,
            "emulator_config": {"identity": file_identity(self.config_path), "requested": self.config},
            "android_device": self.device_observations, "android_execution": self.android_observations,
            "apk_sha256": self.apk_sha256, "android_timings": self.timings,
            "build_identity": getattr(self, "build_identity", None),
            "timing_scope": "Android WAV read, frontend, model execution and decoding; excludes ADB transfer and model loading",
            "input_selection": getattr(self, "input_selection", None),
            "host_role": "ADB orchestration and output collection only",
            "test_bridge_sha256": sha256_file(Path(__file__).with_name("EmulatorInferenceTest.kt")),
        }

    def close(self):
        # Keep the virtual phone available for inspection and subsequent pilot runs.
        pass


def task_group(path: str) -> str:
    """Use the seven audio-type categories defined by egra_eval2.evaluate."""
    audio_type = Path(path).stem.split("_", 3)[-1].lower()
    groups = {
        "letters_isolated": ("iso_letter", "iso_random_letters", "letters_isolated"),
        "letters_grid": ("letters_grid", "letter_grid", "full_letter_grid"),
        "nonwords_isolated": ("iso_non_word", "iso_random_nw", "nonwords_isolated"),
        "nonwords_grid": ("non_words_grid", "non_word_grid", "nonword_grid", "full_nonword", "nonwords_grid"),
        "syllables_isolated": ("iso_syllable", "random_syl", "syllables_isolated"),
        "syllables_grid": ("syllables_grid", "full_syllable"),
        "passage_passage": ("passage",),
    }
    return next((key for key, patterns in groups.items() if any(pattern in audio_type for pattern in patterns)), "other")


def select_pilot(rows: list[dict], limit: int, baseline: dict[str, str]) -> list[dict]:
    if limit < 1:
        raise ValueError("--max_items must be positive")
    groups = defaultdict(list)
    for row in rows:
        path = row.get("audio_filepath")
        if not isinstance(path, str) or not Path(path).is_file():
            raise ValueError(f"Audio is missing: {path}")
        groups[task_group(path)].append(row)
    if limit >= len(rows):
        return list(rows)
    # Short, previously non-empty recordings make the first test informative.
    for group in groups.values():
        group.sort(key=lambda row: (not bool(baseline.get(row["audio_filepath"].replace("\\", "/"))), float(row.get("duration", 0)), row["audio_filepath"]))
    selected = []
    while groups and len(selected) < limit:
        for key in sorted(list(groups)):
            selected.append(groups[key].pop(0))
            if not groups[key]:
                del groups[key]
            if len(selected) == limit:
                break
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=LABEL)
    parser.add_argument("--inference_profile", default="inference/onnxruntime/profiles/swahili-exp41-ctc-android-emulator-int8.yaml")
    parser.add_argument("--emulator_config", default="inference/onnxruntime/emulator.yaml")
    parser.add_argument("--audio_manifest", required=True)
    parser.add_argument("--comparison_transcripts")
    parser.add_argument("--max_items", type=int, default=24)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--resume_run", help="Resume an interrupted shared-runner checkpoint")
    parser.add_argument("--output_root", default="input_output_data/output")
    args = parser.parse_args(argv)
    baseline = {}
    if args.comparison_transcripts:
        baseline = {row["audio_filepath"].replace("\\", "/"): row["pred_text"] for row in
                    (json.loads(line) for line in Path(args.comparison_transcripts).read_text(encoding="utf-8").splitlines() if line.strip())}
    rows = [json.loads(line) for line in Path(args.audio_manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = select_pilot(rows, 1 if args.smoke_test else args.max_items, baseline)
    profile = load_profile(args.inference_profile, expected_inference_library="onnxruntime")
    backend = AndroidEmulatorBackend(profile, resolve_model_path(profile), args.emulator_config)
    limited = len(selected) < len(rows)
    backend.input_selection = {
        "source_manifest_identity": file_identity(args.audio_manifest),
        "available_items": len(rows), "selected_items": len(selected),
        "requested_max_items": 1 if args.smoke_test else args.max_items,
        "validation_stage": "single_recording_smoke" if args.smoke_test else "representative_pilot" if limited else "dataset_run",
        "selection_policy": "round_robin_tasks_short_first_prefer_nonempty_saved_proxy" if limited else "original_manifest_order",
        "excluded_from_full_run_leaderboards": args.smoke_test or limited,
        "task_counts": {key: sum(task_group(row["audio_filepath"]) == key for row in selected)
                        for key in sorted({task_group(row["audio_filepath"]) for row in selected})},
    }
    pilot = backend.workspace / ("pilot_" + uuid4().hex + ".jsonl")
    pilot.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    if args.build:
        backend.build(Path(selected[0]["audio_filepath"]))
    result = run_backend(backend=backend, profile=profile, profile_path=args.inference_profile,
                         model_path=str(backend.model_path), root_audio_dir=None, audio_manifest=str(pilot),
                         output_root=args.output_root, batch_size=min(24, len(selected)), smoke_test=args.smoke_test or limited,
                         fail_on_error=True, checkpoint=not limited or bool(args.resume_run), resume_run=args.resume_run)
    if args.comparison_transcripts:
        predictions = [json.loads(line) for line in result.read_text(encoding="utf-8").splitlines()]
        comparison = []
        for row in predictions:
            key = row["audio_filepath"].replace("\\", "/")
            comparison.append({"audio_filepath": row["audio_filepath"], "paired": key in baseline,
                               "pc_proxy_text": baseline.get(key), "android_text": row["pred_text"],
                               "exact_match": key in baseline and baseline[key] == row["pred_text"]})
        summary = {"display_name": LABEL, "items": len(comparison), "paired_items": sum(row["paired"] for row in comparison),
                   "exact_matches": sum(row["exact_match"] for row in comparison), "items_compared": comparison,
                   "comparison_transcripts_identity": file_identity(args.comparison_transcripts)}
        (result.parent / "pc_proxy_comparison.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[INFO] Paired exact matches: {summary['exact_matches']}/{summary['paired_items']}")
    return result


if __name__ == "__main__":
    main()
