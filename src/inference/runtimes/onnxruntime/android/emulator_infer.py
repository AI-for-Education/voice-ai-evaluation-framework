"""Run the pinned Kotlin ASR engine on an Android virtual device via ADB.

Python orchestrates transport and the existing output contract; it never executes
the model. The default limit is a 24-recording pilot, not the complete dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import yaml

from contracts.identity import file_identity, sha256_file
from contracts.output_paths import (
    DEFAULT_OUTPUT_ROOT,
    resolve_output_path,
)
from contracts.paths import repository_root
from inference.contracts import TranscriptionResult
from inference.profile import load_profile, resolve_model_path
from inference.runner import run_backend
from inference.runtimes.onnxruntime.android.android_backend import (
    ANDROID_MODEL_SHA256,
    ANDROID_REFERENCE_REVISION,
    EXPECTED_ORT_VERSION,
    verify_android_bundle,
)
from inference.runtimes.onnxruntime.android.storage import (
    DEFAULT_ENVIRONMENT_ROOT,
    AndroidStoragePaths,
)

REPOSITORY = repository_root()
PACKAGE = "com.example.nemoasrdemo"
LABEL = "Virtual Android — real app test"
CONFIG_KEYS = {
    "schema_version", "display_name", "sdk_root", "java_home", "avd_home", "workspace", "environment_root",
    "avd_name", "emulator_port", "api_level", "abi", "system_image", "ram_mb",
    "reference_repository", "reference_revision", "app_id", "onnxruntime_version",
    "boot_timeout_seconds", "test_timeout_seconds",
}


def _synthetic_test_wav() -> bytes:
    """Create the demo's required asset without reading evaluation inputs."""
    synthetic = BytesIO()
    with wave.open(synthetic, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000)
    return synthetic.getvalue()


def _emulator_workspace(configured: str) -> Path:
    return AndroidStoragePaths(REPOSITORY, workspace=configured).workspace


def load_emulator_config(path: str | Path) -> dict:
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        # Existing custom emulator configs keep working; build assets now use
        # the model store even when the output workspace is customized.
        data.setdefault("environment_root", str(DEFAULT_ENVIRONMENT_ROOT))
        data.setdefault("avd_home", None)
    if not isinstance(data, dict) or set(data) != CONFIG_KEYS:
        raise ValueError("Emulator config must define exactly the documented keys")
    if data["schema_version"] != 1:
        raise ValueError("Unsupported emulator config schema")
    for key in ("workspace", "environment_root", "system_image"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"Emulator {key} must be a non-empty string")
    for key in ("sdk_root", "java_home", "avd_home", "avd_name"):
        if data[key] is not None and not isinstance(data[key], str):
            raise ValueError(f"Emulator {key} must be a string or null")
    for key in ("api_level", "ram_mb", "boot_timeout_seconds", "test_timeout_seconds"):
        if type(data[key]) is not int or data[key] <= 0:
            raise ValueError(f"Emulator {key} must be a positive integer")
    port = data["emulator_port"]
    if type(port) is not int or port % 2 or not 5554 <= port <= 5682:
        raise ValueError("emulator_port must be an even port between 5554 and 5682")
    if data["avd_name"] and (data["avd_name"] in {".", ".."}
                             or not re.fullmatch(r"[A-Za-z0-9._-]+", data["avd_name"])):
        raise ValueError("avd_name must contain only letters, numbers, ., _ and -")
    if data["abi"] != "x86_64" or data["system_image"] != f"system-images;android-{data['api_level']};google_apis;x86_64":
        raise ValueError("Expected a Google APIs x86_64 image matching api_level")
    if (data["reference_revision"] != ANDROID_REFERENCE_REVISION
            or data["reference_repository"] != "https://github.com/AI-for-Education/nemoasr-android.git"
            or data["app_id"] != PACKAGE or data["onnxruntime_version"] != EXPECTED_ORT_VERSION
            or data["display_name"] != LABEL):
        raise ValueError("This adapter requires the pinned Android demo and runtime")
    AndroidStoragePaths(
        REPOSITORY, data["environment_root"], data["workspace"]
    ).validate()
    return data


def _host_value(config: dict, key: str, override, environment: tuple[str, ...]) -> str:
    configured = config.get(key)
    if override is not None:
        selected = override
    elif configured is not None and str(configured).casefold() != "auto":
        selected = configured
    else:
        selected = next((os.environ[name] for name in environment
                         if os.environ.get(name, "").strip()), None)
    sources = ", ".join(environment)
    if selected is None:
        raise ValueError(f"Android {key} is not configured; pass --{key}, set {key} in "
                         f"--emulator_config, or set {sources}")
    if not isinstance(selected, (str, os.PathLike)) or not str(selected).strip():
        raise ValueError(f"--{key} must be a non-empty value")
    selected = os.fspath(selected)
    # Expansion is performed for paths below; names cannot contain variables.
    if key == "avd_name" and (
        selected.casefold() == "auto" or re.search(r"[<>]|\$\{?[A-Za-z_]|%[^%]+%", selected)
    ):
        raise ValueError(f"--{key} must name an existing AVD, not a placeholder")
    return selected


def _external_path(value: str, key: str) -> Path:
    expanded = os.path.expandvars(value)
    if expanded.casefold() == "auto" or re.search(r"[<>]|\$\{?[A-Za-z_]|%[^%]+%", expanded):
        raise ValueError(f"--{key} contains an unresolved placeholder; supply an existing path")
    try:
        return Path(expanded).expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"--{key} cannot be expanded to an existing path: {value}") from exc


def _installation_root(config: dict, key: str, override, environment: tuple[str, ...],
                       required: tuple[str, ...]) -> Path:
    root = _external_path(_host_value(config, key, override, environment), key)
    suffix = ".exe" if os.name == "nt" else ""
    missing = [name + suffix for name in required if not (root / (name + suffix)).is_file()]
    if missing:
        raise FileNotFoundError(f"--{key} at {root} is missing {', '.join(missing)}; "
                                f"supply an existing installation with --{key}")
    return root


def resolve_android_tools(config: dict, project: Path | None = None, *,
                          sdk_root=None, java_home=None) -> tuple[Path, Path]:
    """Use supplied installations; never inspect cached or guessed PC locations."""
    sdk = _installation_root(config, "sdk_root", sdk_root, ("ANDROID_SDK_ROOT", "ANDROID_HOME"),
                             ("platform-tools/adb", "emulator/emulator"))
    java = _installation_root(config, "java_home", java_home, ("JAVA_HOME",), ("bin/java", "bin/javac"))
    return sdk, java


def resolve_android_host(config: dict, *, sdk_root=None, java_home=None, avd_home=None,
                         avd_name=None, emulator_port=None) -> dict:
    """Validate effective host settings without creating tools, phones or output."""
    sdk, java = resolve_android_tools(config, sdk_root=sdk_root, java_home=java_home)
    registry = _external_path(_host_value(config, "avd_home", avd_home, ("ANDROID_AVD_HOME",)), "avd_home")
    if not registry.is_dir():
        raise FileNotFoundError(f"--avd_home is not an existing AVD registry: {registry}")
    name = _host_value(config, "avd_name", avd_name, ("VOICE_EVAL_ANDROID_AVD_NAME",))
    if name in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise ValueError("--avd_name must contain only letters, numbers, ., _ and -")
    descriptor = registry / f"{name}.ini"
    if not descriptor.is_file():
        raise FileNotFoundError(f"--avd_name {name} is not registered in --avd_home {registry}; "
                                "select an existing AVD")
    settings = {}
    for line in descriptor.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            settings[key.strip()] = value.strip()
    relative = (registry.parent / settings["path.rel"]).resolve() if settings.get("path.rel") else None
    directory = (relative if relative is not None and relative.is_dir() else
                 _external_path(settings["path"], "avd_home") if settings.get("path") else
                 registry / f"{name}.avd")
    if not directory.is_dir() or not (directory / "config.ini").is_file():
        raise FileNotFoundError(f"--avd_name {name} has no existing AVD directory/config.ini at {directory}; "
                                "select an existing AVD without creating or resetting it")
    port = config["emulator_port"] if emulator_port is None else emulator_port
    if type(port) is not int or port % 2 or not 5554 <= port <= 5682:
        raise ValueError("--emulator_port must be an even port between 5554 and 5682")
    return {**config, "sdk_root": str(sdk), "java_home": str(java), "avd_home": str(registry),
            "avd_name": name, "emulator_port": port}


def run_command(args: list[str], *, timeout: int = 120, env=None, cwd=None, input=None, check=True):
    result = subprocess.run(args, input=input, capture_output=True, check=False,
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
            raise RuntimeError("Android returned invalid pred_text")  # noqa: TRY004 - malformed remote results
        results.append(TranscriptionResult(item["audio_filepath"], item["duration"],
                                            row["pred_text"], row.get("error")))
    return results


class AndroidEmulatorBackend:
    def __init__(self, profile, model_path: Path, config_path: str | Path, *, sdk_root=None,
                 java_home=None, avd_home=None, avd_name=None, emulator_port=None):
        if profile.adapter != "android_app" or profile.decoding.strategy != "greedy":
            raise ValueError("Emulator inference requires the android_app/greedy profile")
        if profile.pipeline_contract.execution_stack != "android_app_on_emulator":
            raise ValueError("Emulator inference requires its own execution contract")
        self.config_path = Path(config_path)
        self.requested_config = load_emulator_config(config_path)
        self.config = resolve_android_host(self.requested_config, sdk_root=sdk_root, java_home=java_home,
                                           avd_home=avd_home, avd_name=avd_name, emulator_port=emulator_port)
        self.sdk, self.java = Path(self.config["sdk_root"]), Path(self.config["java_home"])
        self.avd_home = Path(self.config["avd_home"])
        self.model_path = Path(model_path)
        self.verified = verify_android_bundle(self.model_path)
        self.vocab_sha256 = self.verified["vocab_sha256"]
        self.storage = AndroidStoragePaths(
            REPOSITORY, self.config["environment_root"], self.config["workspace"]
        )
        self.storage.create()
        self.workspace = self.storage.workspace
        self.environment_root = self.storage.environment_root
        self.source = self.storage.source
        self.project = self.storage.project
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
        kwargs["env"] = self.host_environment()
        return run_command([self.adb, "-s", self.serial, *args], **kwargs)

    def host_environment(self):
        env = os.environ.copy()
        env.update(ANDROID_SDK_ROOT=str(self.sdk), ANDROID_HOME=str(self.sdk),
                   JAVA_HOME=str(self.java), ANDROID_AVD_HOME=str(self.avd_home))
        return env

    def write_device_file(self, remote: str, contents: bytes | Path) -> None:
        # Use ADB's file-sync protocol: stdin-based shell writes can truncate
        # binary files on Windows despite reporting a successful exit. Push
        # source audio directly so transport never creates a second host copy.
        staging = "/data/local/tmp/evaluation_transfer_" + uuid4().hex
        local = None
        try:
            self.storage.validate()
            if isinstance(contents, Path):
                source = contents
                expected_hash = sha256_file(source)
            else:
                expected_hash = hashlib.sha256(contents).hexdigest()
                with tempfile.NamedTemporaryFile(dir=self.workspace, suffix=".bin", delete=False) as handle:
                    local = Path(handle.name)
                    handle.write(contents)
                source = local
            self.adb_command("push", str(source), staging)
            self.adb_command("shell", "run-as", PACKAGE, "cp", staging, remote)
            observed = self.adb_command("shell", "run-as", PACKAGE, "sha256sum", remote).stdout.decode().split()
            if not observed or observed[0] != expected_hash:
                raise RuntimeError("ADB file transfer checksum mismatch")
        finally:
            try:
                if local is not None:
                    local.unlink(missing_ok=True)
            finally:
                self.adb_command("shell", "rm", "-f", staging, timeout=30)

    def cleanup_stale_transfers(self) -> None:
        """Retry removal of our orphaned transfers after a device reconnect."""
        staging_names = self.adb_command(
            "shell", "ls", "-1", "/data/local/tmp", timeout=30
        ).stdout.decode("utf-8", errors="strict").splitlines()
        for name in staging_names:
            if re.fullmatch(r"evaluation_transfer_[a-f0-9]{32}", name):
                self.adb_command(
                    "shell", "rm", "-f", f"/data/local/tmp/{name}", timeout=30
                )

        # A newly installed app may not have created its files directory yet.
        self.adb_command("shell", "run-as", PACKAGE, "mkdir", "-p", "files", timeout=30)
        run_names = self.adb_command(
            "shell", "run-as", PACKAGE, "ls", "-1", "files", timeout=30
        ).stdout.decode("utf-8", errors="strict").splitlines()
        for name in run_names:
            if re.fullmatch(r"evaluation_[a-f0-9]{32}", name):
                self.adb_command(
                    "shell", "run-as", PACKAGE, "rm", "-rf", f"files/{name}", timeout=30
                )

    def build(self) -> None:
        self.storage.validate(self.apk, self.test_apk)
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
        self.storage.validate(
            assets / "model.int8.onnx", assets / "tokens.txt", assets / "test.wav",
            self.project / "local.properties",
        )
        assets.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.model_path, assets / "model.int8.onnx")
        shutil.copyfile(self.model_path.parent / "vocab.txt", assets / "tokens.txt")
        # The demo requires this bundled asset. Evaluation recordings must never
        # enter source assets, Gradle intermediates, or the installed APK.
        synthetic = _synthetic_test_wav()
        (assets / "test.wav").write_bytes(synthetic)
        test = self.project / "app/src/androidTest/java/com/example/nemoasrdemo/EmulatorInferenceTest.kt"
        self.storage.validate(test)
        test.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).with_name(test.name), test)
        (self.project / "local.properties").write_text(f"sdk.dir={self.sdk.as_posix()}\n", encoding="utf-8")
        env = self.host_environment()
        env["GRADLE_USER_HOME"] = str(self.storage.gradle_cache)
        wrapper = self.project / ("gradlew.bat" if os.name == "nt" else "gradlew")
        print("[INFO] Building the pinned Android app and instrumentation APK", flush=True)
        result = run_command([str(wrapper), "--no-daemon", "assembleDebug", "assembleDebugAndroidTest"],
                             timeout=1200, env=env, cwd=self.project, check=False)
        self.storage.validate(self.workspace / "build.log")
        (self.workspace / "build.log").write_bytes(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f"Android build failed; see {self.workspace / 'build.log'}\n"
                               + (result.stdout + result.stderr).decode(errors="replace")[-5000:])
        identity = {
            "source_revision": head,
            "model_sha256": self.verified["model_sha256"],
            "vocab_sha256": self.vocab_sha256,
            "bundled_test_audio_sha256": hashlib.sha256(synthetic).hexdigest(),
            "test_bridge_sha256": sha256_file(Path(__file__).with_name("EmulatorInferenceTest.kt")),
            "apk_sha256": sha256_file(self.apk),
            "test_apk_sha256": sha256_file(self.test_apk),
            "kotlin_sources": {
                name: sha256_file(self.project / "app/src/main/java/com/example/nemoasrdemo" / name)
                for name in ("OnnxAsrEngine.kt", "SimpleWaveReader.kt")
            },
        }
        self.storage.validate(self.storage.build_identity)
        self.storage.build_identity.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")

    def ensure_device(self) -> None:
        self.storage.validate(self.workspace / "emulator.log")
        state = self.adb_command("get-state", check=False).stdout.decode().strip()
        if state != "device":
            env = self.host_environment()
            avds = run_command([self.emulator, "-list-avds"], env=env).stdout.decode().splitlines()
            if self.config["avd_name"] not in avds:
                raise RuntimeError("Configured AVD is missing from --avd_home; select an existing --avd_name")
            log = (self.workspace / "emulator.log").open("ab")
            try:
                subprocess.Popen([self.emulator, "-avd", self.config["avd_name"], "-port",
                                  str(self.config["emulator_port"]), "-no-window", "-no-snapshot",
                                  "-no-audio", "-gpu", "auto", "-memory", str(self.config["ram_mb"])],
                                 stdout=log, stderr=subprocess.STDOUT, env=env,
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
        self.storage.validate(self.apk, self.test_apk, self.storage.build_identity)
        if not self.apk.is_file() or not self.test_apk.is_file():
            raise RuntimeError("APK is missing; run with --build first")
        identity_path = self.storage.build_identity
        if not identity_path.is_file():
            raise RuntimeError("Verified build identity is missing; run with --build first")
        self.build_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        for key, expected in {
            "source_revision": ANDROID_REFERENCE_REVISION,
            "model_sha256": self.verified["model_sha256"],
            "vocab_sha256": self.vocab_sha256,
            "bundled_test_audio_sha256": hashlib.sha256(_synthetic_test_wav()).hexdigest(),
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
        self.cleanup_stale_transfers()
        self.ready = True

    def transcribe_batch(self, audio_paths):
        if not self.ready:
            self.install()
        name = "evaluation_" + uuid4().hex
        remote = f"files/{name}"
        try:
            self.adb_command("shell", "run-as", PACKAGE, "mkdir", "-p", remote)
            items = []
            for index, path in enumerate(audio_paths):
                source = resolve_output_path(path)
                with wave.open(str(source), "rb") as wav:
                    if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                        raise ValueError("Android requires mono PCM16 WAV")
                    duration = wav.getnframes() / wav.getframerate()
                filename = f"{index:05d}.wav"
                item = {"audio_filepath": path, "filename": filename, "duration": duration,
                        "audio_sha256": sha256_file(path)}
                items.append(item)
                self.write_device_file(f"{remote}/{filename}", source)
            manifest = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items).encode("utf-8")
            self.write_device_file(f"{remote}/manifest.jsonl", manifest)
            result = self.adb_command("shell", "am", "instrument", "-w", "-r", "-e", "class",
                                      PACKAGE + ".EmulatorInferenceTest", "-e", "run_name", name,
                                      PACKAGE + ".test/androidx.test.runner.AndroidJUnitRunner",
                                      timeout=self.config["test_timeout_seconds"])
            output = result.stdout.decode("utf-8", errors="replace")
            self.storage.validate(self.workspace / f"{name}.log")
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
        finally:
            # Include partial transfers and interrupted instrumentation. A failed
            # cleanup must fail the run visibly instead of retaining recordings.
            self.adb_command("shell", "run-as", PACKAGE, "rm", "-rf", remote, timeout=30)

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
            "emulator_config": {"identity": file_identity(self.config_path),
                                "requested": getattr(self, "requested_config", self.config),
                                "effective_host": {key: self.config[key] for key in
                                                   ("sdk_root", "java_home", "avd_home", "avd_name", "emulator_port")}},
            "android_device": self.device_observations, "android_execution": self.android_observations,
            "apk_sha256": self.apk_sha256, "android_timings": self.timings,
            "build_identity": getattr(self, "build_identity", None),
            "timing_scope": "Android WAV read, frontend, model execution and decoding; excludes ADB transfer and model loading",
            "input_selection": getattr(self, "input_selection", None),
            "host_role": "ADB orchestration and output collection only",
            "storage": {
                "environment_root": str(self.environment_root),
                "workspace": str(self.workspace),
                "virtual_device": "externally_managed",
            },
            "test_bridge_sha256": sha256_file(Path(__file__).with_name("EmulatorInferenceTest.kt")),
        }

    def close(self):
        # Keep the virtual phone available for inspection and subsequent pilot runs.
        pass


def task_group(path: str) -> str:
    """Use the seven audio-type categories defined by evaluate.scoring.evaluate."""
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
        if not isinstance(path, str) or not resolve_output_path(path).is_file():
            raise ValueError(f"Audio is missing: {path}")
        groups[task_group(path)].append(row)
    if limit >= len(rows):
        return list(rows)
    # Short, previously non-empty recordings make the first test informative.
    for group in groups.values():
        group.sort(key=lambda row: (not bool(baseline.get(row["audio_filepath"].replace("\\", "/"))), float(row.get("duration", 0)), row["audio_filepath"]))
    selected = []
    while groups and len(selected) < limit:
        for key in sorted(groups):
            selected.append(groups[key].pop(0))
            if not groups[key]:
                del groups[key]
            if len(selected) == limit:
                break
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=LABEL)
    parser.add_argument("--inference_profile", default=str(Path(__file__).resolve().parents[1] / "profiles/swahili-exp41-ctc-android-emulator-int8.yaml"))
    parser.add_argument("--emulator_config", default=str(Path(__file__).with_name("emulator.yaml")))
    parser.add_argument("--sdk_root", "--sdk-root", help="Existing Android SDK directory")
    parser.add_argument("--java_home", "--java-home", help="Existing Java JDK directory")
    parser.add_argument("--avd_home", "--avd-home", help="Existing AVD registry directory")
    parser.add_argument("--avd_name", "--avd-name", help="Existing registered AVD name")
    parser.add_argument("--emulator_port", "--emulator-port", type=int, help="Even emulator port, 5554–5682")
    parser.add_argument("--audio_manifest", required=True)
    parser.add_argument("--comparison_transcripts")
    parser.add_argument("--max_items", type=int, default=24)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--resume_run", help="Resume an interrupted shared-runner checkpoint")
    parser.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT.as_posix(),
                        help="Output base for 01_infer/transcripts and 90_checks/smoke_tests runs.")
    args = parser.parse_args(argv)
    host_overrides = {key: getattr(args, key) for key in
                      ("sdk_root", "java_home", "avd_home", "avd_name", "emulator_port")}
    # Report missing host settings before accessing model or private audio data.
    resolve_android_host(load_emulator_config(args.emulator_config), **host_overrides)
    profile = load_profile(args.inference_profile, expected_inference_library="onnxruntime")
    backend = AndroidEmulatorBackend(
        profile, resolve_model_path(profile), args.emulator_config, **host_overrides,
    )
    baseline = {}
    if args.comparison_transcripts:
        baseline = {row["audio_filepath"].replace("\\", "/"): row["pred_text"] for row in
                    (json.loads(line) for line in resolve_output_path(args.comparison_transcripts).read_text(encoding="utf-8").splitlines() if line.strip())}
    rows = [json.loads(line) for line in resolve_output_path(args.audio_manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = select_pilot(rows, 1 if args.smoke_test else args.max_items, baseline)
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
    backend.storage.validate(pilot)
    pilot.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    if args.build:
        backend.build()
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
