import hashlib
import json
import wave
from copy import deepcopy
from pathlib import Path
from subprocess import CompletedProcess

import pytest
import yaml

from contracts.output_paths import canonical_output_path
from evaluate.reporting.leaderboard_context import (
    execution_stack_context,
    execution_target_label,
)
from inference.profile import load_profile
from inference.runtimes.onnxruntime.android import emulator_infer
from inference.runtimes.onnxruntime.android.emulator_infer import (
    ANDROID_MODEL_SHA256,
    LABEL,
    AndroidEmulatorBackend,
    load_emulator_config,
    select_pilot,
    task_group,
    validate_android_evidence,
    validate_results,
)
from inference.runtimes.onnxruntime.android.storage import AndroidStoragePaths

ROOT = Path(__file__).resolve().parents[1]


def config():
    return load_emulator_config(ROOT / "src/inference/runtimes/onnxruntime/android/emulator.yaml")


def backend_with_storage(tmp_path):
    backend = object.__new__(AndroidEmulatorBackend)
    backend.storage = AndroidStoragePaths(tmp_path)
    backend.storage.create()
    backend.workspace = backend.storage.workspace
    backend.environment_root = backend.storage.environment_root
    backend.source = backend.storage.source
    backend.project = backend.storage.project
    backend.avd_home = tmp_path / "externally supplied AVD registry"
    return backend


@pytest.fixture
def android_host(tmp_path, monkeypatch):
    for name in ("ANDROID_SDK_ROOT", "ANDROID_HOME", "JAVA_HOME", "ANDROID_AVD_HOME",
                 "VOICE_EVAL_ANDROID_AVD_NAME", "LOCALAPPDATA", "ProgramFiles", "ProgramFiles(x86)"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(emulator_infer.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(emulator_infer.shutil, "which", lambda name: None)
    return tmp_path / "project"


def host_tools(directory, sdk_name="Sdk"):
    suffix = ".exe" if emulator_infer.os.name == "nt" else ""
    sdk, java = directory / sdk_name, directory / "Android Studio/jbr"
    for root, names in ((sdk, ("platform-tools/adb", "emulator/emulator")),
                        (java, ("bin/java", "bin/javac"))):
        for name in names:
            tool = root / (name + suffix)
            tool.parent.mkdir(parents=True, exist_ok=True)
            tool.write_bytes(b"fixture")
    return sdk.resolve(), java.resolve()


def host_avd(directory, name="Fixture_API36"):
    registry = directory / "AVD registry with spaces"
    phone = registry / f"{name}.avd"
    phone.mkdir(parents=True)
    (phone / "config.ini").write_text(f"AvdId={name}\n", encoding="utf-8")
    (registry / f"{name}.ini").write_text(f"path={phone.as_posix()}\n", encoding="utf-8")
    return registry.resolve(), name


def test_explicit_config_precedes_environment_and_android_home(android_host, tmp_path, monkeypatch):
    environment_sdk, environment_java = host_tools(tmp_path / "environment")
    expected_sdk, expected_java = host_tools(tmp_path / "configured")
    values = {**config(), "sdk_root": str(expected_sdk), "java_home": str(expected_java)}
    monkeypatch.setenv("ANDROID_SDK_ROOT", str(environment_sdk))
    monkeypatch.setenv("ANDROID_HOME", str(environment_sdk))
    monkeypatch.setenv("JAVA_HOME", str(environment_java))
    assert emulator_infer.resolve_android_tools(values, android_host) == (expected_sdk, expected_java)


def test_cli_installations_precede_config_and_environment(android_host, tmp_path, monkeypatch):
    sdk, java = host_tools(tmp_path / "CLI tools with spaces")
    other_sdk, other_java = host_tools(tmp_path / "configured")
    values = {**config(), "sdk_root": str(other_sdk), "java_home": str(other_java)}
    monkeypatch.setenv("ANDROID_SDK_ROOT", str(tmp_path / "invalid inherited SDK"))
    monkeypatch.setenv("JAVA_HOME", str(tmp_path / "invalid inherited JDK"))
    assert emulator_infer.resolve_android_tools(values, android_host, sdk_root=sdk, java_home=java) == (sdk, java)


def test_android_home_and_custom_java_paths_still_work(android_host, tmp_path, monkeypatch):
    sdk, java = host_tools(tmp_path)
    monkeypatch.setenv("ANDROID_HOME", str(sdk))
    assert emulator_infer.resolve_android_tools({**config(), "java_home": str(java)}, android_host) == (sdk, java)


def test_custom_config_precedes_cached_sdk(android_host, tmp_path):
    sdk, java = host_tools(tmp_path / "configured")
    cached_sdk, _ = host_tools(tmp_path / "cached")
    android_host.mkdir()
    (android_host / "local.properties").write_text(f"sdk.dir={cached_sdk.as_posix()}\n", encoding="utf-8")
    values = {**config(), "sdk_root": str(sdk), "java_home": str(java)}
    assert emulator_infer.resolve_android_tools(values, android_host) == (sdk, java)


def test_cached_sdk_and_adjacent_jdk_are_never_guessed(android_host, tmp_path):
    sdk, _java = host_tools(tmp_path / "custom installation")
    android_host.mkdir()
    escaped = str(sdk).replace("\\", "\\\\").replace(":", "\\:")
    (android_host / "local.properties").write_text(f"sdk.dir={escaped}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="--sdk_root"):
        emulator_infer.resolve_android_tools(config(), android_host)
    with pytest.raises(ValueError, match="--java_home"):
        emulator_infer.resolve_android_tools(config(), android_host, sdk_root=sdk)


def test_relocated_workspace_does_not_treat_cached_sdk_as_a_user_setting(android_host, tmp_path, monkeypatch):
    sdk, _java = host_tools(tmp_path / "custom installation")
    monkeypatch.setattr(emulator_infer, "REPOSITORY", tmp_path)
    recorded_workspace = tmp_path / "input_output_data/output/android_emulator"
    physical_workspace = canonical_output_path(recorded_workspace)
    recorded_project = recorded_workspace / "source/android/NemoAsrDemo"
    physical_project = physical_workspace / "source/android/NemoAsrDemo"
    physical_project.mkdir(parents=True)
    (physical_project / "local.properties").write_text(f"sdk.dir={sdk.as_posix()}\n", encoding="utf-8")
    values = {**config(), "workspace": "input_output_data/output/android_emulator"}
    path = tmp_path / "emulator.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    assert load_emulator_config(path)["workspace"] == values["workspace"]
    assert emulator_infer._emulator_workspace(values["workspace"]) == physical_workspace
    with pytest.raises(ValueError, match="--sdk_root"):
        emulator_infer.resolve_android_tools(values, recorded_project)


def test_legacy_emulator_config_defaults_to_separate_model_assets(tmp_path, monkeypatch):
    values = config()
    values.pop("environment_root")
    monkeypatch.setattr(emulator_infer, "REPOSITORY", tmp_path)
    path = tmp_path / "emulator.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    assert load_emulator_config(path)["environment_root"] == emulator_infer.DEFAULT_ENVIRONMENT_ROOT
    assert not (tmp_path / "input_output_data").exists()


@pytest.mark.parametrize("field,value", [
    ("environment_root", "../outside"),
    ("environment_root", "input_output_data/inference_models/onnxruntime/models"),
    ("workspace", "input_output_data/inference_models/onnxruntime/android"),
])
def test_config_rejects_mixed_or_escaping_storage_before_any_writes(tmp_path, monkeypatch, field, value):
    values = {**config(), field: value}
    monkeypatch.setattr(emulator_infer, "REPOSITORY", tmp_path)
    path = tmp_path / "emulator.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError):
        load_emulator_config(path)
    assert not (tmp_path / "input_output_data").exists()


def test_backend_routes_app_assets_and_outputs_without_creating_virtual_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(emulator_infer, "REPOSITORY", tmp_path)
    monkeypatch.setattr(emulator_infer, "verify_android_bundle", lambda path: {"vocab_sha256": "vocab"})
    sdk, java = host_tools(tmp_path / "supplied tools")
    avd_home, avd_name = host_avd(tmp_path / "external Android")
    profile = load_profile(ROOT / "src/inference/runtimes/onnxruntime/profiles/swahili-exp41-ctc-android-emulator-int8.yaml")
    backend = AndroidEmulatorBackend(
        profile, tmp_path / "model.int8.onnx", ROOT / "src/inference/runtimes/onnxruntime/android/emulator.yaml",
        sdk_root=sdk, java_home=java, avd_home=avd_home, avd_name=avd_name,
    )
    assert backend.source.is_relative_to(tmp_path / "input_output_data/inference_models/onnxruntime/android")
    assert backend.workspace == tmp_path / "input_output_data/output/98_support/android_emulator"
    assert backend.storage.build_identity.parent == backend.environment_root
    assert not (tmp_path / ".android").exists()
    assert not list((tmp_path / "input_output_data").rglob("*.img"))


@pytest.mark.parametrize("source", ["config", "environment"])
def test_supplied_installation_paths_are_not_silently_rebased(android_host, tmp_path, monkeypatch, source):
    recorded = tmp_path / "input_output_data/output/installers/android"
    sdk, java = host_tools(canonical_output_path(recorded))
    old_sdk = recorded / "Sdk"
    old_java = recorded / "Android Studio/jbr"
    values = config()
    if source == "config":
        values = {**values, "sdk_root": str(old_sdk), "java_home": str(old_java)}
    else:
        monkeypatch.setenv("ANDROID_SDK_ROOT", str(old_sdk))
        monkeypatch.setenv("JAVA_HOME", str(old_java))
    with pytest.raises(FileNotFoundError, match="--sdk_root"):
        emulator_infer.resolve_android_tools(values, android_host)
    assert emulator_infer.resolve_android_tools(values, android_host, sdk_root=sdk, java_home=java) == (sdk, java)


def test_android_proxy_reads_relocated_audio(tmp_path):
    from inference.runtimes.onnxruntime.android.android_backend import _load_android_wav

    recorded = tmp_path / "input_output_data/output/experiments/dataset/audio_segments/sample.wav"
    physical = canonical_output_path(recorded)
    physical.parent.mkdir(parents=True)
    with wave.open(str(physical), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16)
    samples, sample_rate, duration = _load_android_wav(str(recorded))
    assert sample_rate == 16000
    assert len(samples) == 16
    assert duration == pytest.approx(0.001)


@pytest.mark.parametrize("sdk_location", ["localappdata", "linux_home", "mac_home"])
def test_standard_sdk_locations_are_not_guessed(android_host, tmp_path, monkeypatch, sdk_location):
    roots = {"localappdata": tmp_path / "AppData/Android", "linux_home": tmp_path / "home/Android",
             "mac_home": tmp_path / "home/Library/Android"}
    host_tools(roots[sdk_location], sdk_name="sdk" if sdk_location == "mac_home" else "Sdk")
    if sdk_location == "localappdata":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData"))
    with pytest.raises(ValueError, match="--sdk_root"):
        emulator_infer.resolve_android_tools(config(), android_host)


def test_path_tools_are_not_used_to_guess_sdk_or_jdk(android_host, tmp_path, monkeypatch):
    sdk, java = host_tools(tmp_path / "tools")
    # A standalone JDK need not be beside Android Studio or the SDK.
    independent_java = tmp_path / "standalone-jdk"
    java.rename(independent_java)
    java = independent_java.resolve()
    suffix = ".exe" if emulator_infer.os.name == "nt" else ""
    paths = {"adb": sdk / ("platform-tools/adb" + suffix), "javac": java / ("bin/javac" + suffix)}
    monkeypatch.setattr(emulator_infer.shutil, "which", lambda name: str(paths[name]) if name in paths else None)
    with pytest.raises(ValueError, match="--sdk_root"):
        emulator_infer.resolve_android_tools(config(), android_host)


@pytest.mark.parametrize("setting", ["ANDROID_SDK_ROOT", "sdk_root", "JAVA_HOME", "java_home"])
def test_invalid_explicit_tool_paths_fail_instead_of_silently_falling_back(
    android_host, tmp_path, monkeypatch, setting
):
    sdk, java = host_tools(tmp_path / "valid")
    values = {**config(), "sdk_root": str(sdk), "java_home": str(java)}
    invalid = str(tmp_path / "missing")
    if setting.isupper():
        values["sdk_root" if setting == "ANDROID_SDK_ROOT" else "java_home"] = None
        monkeypatch.setenv(setting, invalid)
    else:
        values[setting] = invalid
    with pytest.raises(FileNotFoundError, match="is missing"):
        emulator_infer.resolve_android_tools(values, android_host)


def test_incomplete_sdk_and_missing_jdk_have_actionable_errors(android_host, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="--sdk_root"):
        emulator_infer.resolve_android_tools(config(), android_host)
    sdk, java = host_tools(tmp_path / "tools")
    suffix = ".exe" if emulator_infer.os.name == "nt" else ""
    (sdk / ("emulator/emulator" + suffix)).unlink()
    monkeypatch.setenv("ANDROID_SDK_ROOT", str(sdk))
    with pytest.raises(FileNotFoundError, match="emulator/emulator"):
        emulator_infer.resolve_android_tools(config(), android_host)
    (sdk / ("emulator/emulator" + suffix)).write_bytes(b"fixture")
    (java / ("bin/javac" + suffix)).unlink()
    with pytest.raises(ValueError, match="--java_home"):
        emulator_infer.resolve_android_tools(config(), android_host)


def test_shipped_host_placeholders_can_be_read_without_creating_a_phone(tmp_path, monkeypatch):
    monkeypatch.setattr(emulator_infer, "REPOSITORY", tmp_path)
    values = config()
    assert all(values[key] is None for key in ("sdk_root", "java_home", "avd_home", "avd_name"))
    assert not list(tmp_path.iterdir())


def test_effective_host_settings_prefer_cli_then_config_then_environment(android_host, tmp_path, monkeypatch):
    sdk, java = host_tools(tmp_path / "chosen configuration")
    avd_home, avd_name = host_avd(tmp_path / "chosen configuration", "Config_API36")
    env_sdk, env_java = host_tools(tmp_path / "environment")
    env_avd_home, env_avd_name = host_avd(tmp_path / "environment", "Env_API36")
    monkeypatch.setenv("ANDROID_SDK_ROOT", str(env_sdk))
    monkeypatch.setenv("ANDROID_HOME", str(tmp_path / "ignored Android home"))
    monkeypatch.setenv("JAVA_HOME", str(env_java))
    monkeypatch.setenv("ANDROID_AVD_HOME", str(env_avd_home))
    monkeypatch.setenv("VOICE_EVAL_ANDROID_AVD_NAME", env_avd_name)
    values = {**config(), "sdk_root": str(sdk), "java_home": str(java),
              "avd_home": str(avd_home), "avd_name": avd_name}
    original = deepcopy(values)
    configured = emulator_infer.resolve_android_host(values)
    assert [configured[key] for key in ("sdk_root", "java_home", "avd_home", "avd_name")] == [
        str(sdk), str(java), str(avd_home), avd_name,
    ]
    cli = emulator_infer.resolve_android_host(values, sdk_root=env_sdk, java_home=env_java,
                                               avd_home=env_avd_home, avd_name=env_avd_name, emulator_port=5560)
    assert cli["sdk_root"] == str(env_sdk)
    assert cli["java_home"] == str(env_java)
    assert cli["avd_home"] == str(env_avd_home)
    assert cli["avd_name"] == env_avd_name
    assert cli["emulator_port"] == 5560
    inherited = emulator_infer.resolve_android_host(config())
    assert inherited["sdk_root"] == str(env_sdk)
    assert inherited["java_home"] == str(env_java)
    assert inherited["avd_home"] == str(env_avd_home)
    assert inherited["avd_name"] == env_avd_name
    assert values == original


def test_legacy_auto_config_requires_explicit_environment_and_avd_registry(android_host, tmp_path, monkeypatch):
    sdk, java = host_tools(tmp_path / "environment")
    registry, name = host_avd(tmp_path / "environment")
    values = {**config(), "sdk_root": "auto", "java_home": "auto", "avd_name": name}
    values.pop("avd_home")
    path = tmp_path / "legacy-emulator.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    loaded = load_emulator_config(path)
    monkeypatch.setenv("ANDROID_HOME", str(sdk))
    monkeypatch.setenv("JAVA_HOME", str(java))
    with pytest.raises(ValueError, match="--avd_home"):
        emulator_infer.resolve_android_host(loaded)
    monkeypatch.setenv("ANDROID_AVD_HOME", str(registry))
    assert emulator_infer.resolve_android_host(loaded)["avd_name"] == name


@pytest.mark.parametrize("key", ["sdk_root", "java_home", "avd_home", "avd_name"])
@pytest.mark.parametrize("empty", ["", "   "])
def test_empty_cli_host_values_do_not_fall_back_to_valid_config(android_host, tmp_path, key, empty):
    sdk, java = host_tools(tmp_path / "supplied")
    registry, name = host_avd(tmp_path / "supplied")
    values = {**config(), "sdk_root": str(sdk), "java_home": str(java),
              "avd_home": str(registry), "avd_name": name}
    with pytest.raises(ValueError, match=f"--{key}"):
        emulator_infer.resolve_android_host(values, **{key: empty})


@pytest.mark.parametrize("key", ["sdk_root", "java_home", "avd_home"])
@pytest.mark.parametrize("placeholder", ["${VOICE_EVAL_UNSET_PATH}", "%VOICE_EVAL_UNSET_PATH%", "<supply-path>", "auto"])
def test_host_paths_reject_unresolved_placeholders(android_host, tmp_path, monkeypatch, key, placeholder):
    monkeypatch.delenv("VOICE_EVAL_UNSET_PATH", raising=False)
    sdk, java = host_tools(tmp_path / "supplied")
    registry, name = host_avd(tmp_path / "supplied")
    values = {**config(), "sdk_root": str(sdk), "java_home": str(java),
              "avd_home": str(registry), "avd_name": name}
    with pytest.raises(ValueError, match=f"--{key}.*placeholder"):
        emulator_infer.resolve_android_host(values, **{key: placeholder})


def test_supplied_paths_expand_variables_and_home_and_preserve_spaces(android_host, tmp_path, monkeypatch):
    sdk, java = host_tools(tmp_path / "tools with spaces")
    registry, name = host_avd(tmp_path / "home with spaces")
    monkeypatch.setenv("VOICE_EVAL_TEST_SDK", str(sdk))
    monkeypatch.setenv("VOICE_EVAL_TEST_JAVA", str(java))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    relative_registry = registry.relative_to(tmp_path).as_posix()
    resolved = emulator_infer.resolve_android_host(
        config(), sdk_root="${VOICE_EVAL_TEST_SDK}", java_home="${VOICE_EVAL_TEST_JAVA}",
        avd_home="~/" + relative_registry, avd_name=name,
    )
    assert resolved["sdk_root"] == str(sdk)
    assert resolved["java_home"] == str(java)
    assert resolved["avd_home"] == str(registry)


@pytest.mark.parametrize("port", [5555, 5552, 5684, True])
def test_invalid_emulator_port_override_is_rejected_before_side_effects(android_host, tmp_path, port):
    sdk, java = host_tools(tmp_path / "supplied")
    registry, name = host_avd(tmp_path / "supplied")
    with pytest.raises(ValueError, match="--emulator_port"):
        emulator_infer.resolve_android_host(config(), sdk_root=sdk, java_home=java,
                                            avd_home=registry, avd_name=name, emulator_port=port)
    assert not (tmp_path / "input_output_data").exists()


def test_missing_avd_is_reported_without_creating_or_resetting_it(android_host, tmp_path):
    sdk, java = host_tools(tmp_path / "supplied")
    registry, name = host_avd(tmp_path / "supplied")
    phone = registry / f"{name}.avd"
    (phone / "userdata.img").write_bytes(b"existing phone state")
    before = {path.relative_to(registry) for path in registry.rglob("*")}
    with pytest.raises(FileNotFoundError, match="--avd_name.*not registered"):
        emulator_infer.resolve_android_host(config(), sdk_root=sdk, java_home=java,
                                            avd_home=registry, avd_name="Missing_AVD")
    assert {path.relative_to(registry) for path in registry.rglob("*")} == before
    assert (phone / "userdata.img").read_bytes() == b"existing phone state"


def test_empty_registered_directory_does_not_count_as_an_existing_phone(android_host, tmp_path):
    sdk, java = host_tools(tmp_path / "supplied")
    registry, name = host_avd(tmp_path / "supplied")
    config_path = registry / f"{name}.avd/config.ini"
    config_path.unlink()
    with pytest.raises(FileNotFoundError, match="--avd_name.*config.ini"):
        emulator_infer.resolve_android_host(config(), sdk_root=sdk, java_home=java,
                                            avd_home=registry, avd_name=name)
    assert not config_path.exists()


def test_registered_avd_supports_sdk_valid_dotted_names(android_host, tmp_path):
    sdk, java = host_tools(tmp_path / "supplied")
    registry, name = host_avd(tmp_path / "supplied", "User.Phone_API36")
    values = {**config(), "sdk_root": str(sdk), "java_home": str(java),
              "avd_home": str(registry), "avd_name": name}
    saved = tmp_path / "user-emulator.yaml"
    saved.write_text(yaml.safe_dump(values), encoding="utf-8")
    assert emulator_infer.resolve_android_host(load_emulator_config(saved))["avd_name"] == name


@pytest.mark.parametrize("relative_exists", [True, False])
def test_registered_avd_prefers_existing_relative_path_then_absolute(android_host, tmp_path, relative_exists):
    sdk, java = host_tools(tmp_path / "supplied")
    registry, name = host_avd(tmp_path / "supplied")
    absolute = (registry / f"{name}.avd") if not relative_exists else tmp_path / "stale-absolute.avd"
    relative = registry.parent / "relocated-phone.avd"
    if relative_exists:
        relative.mkdir()
        (relative / "config.ini").write_text("AvdId=relocated\n", encoding="utf-8")
    descriptor = registry / f"{name}.ini"
    descriptor.write_text(f"path={absolute.as_posix()}\npath.rel={relative.name}\n", encoding="utf-8")
    before = descriptor.read_bytes()
    assert emulator_infer.resolve_android_host(
        config(), sdk_root=sdk, java_home=java, avd_home=registry, avd_name=name,
    )["avd_name"] == name
    assert descriptor.read_bytes() == before
    assert not absolute.exists() if relative_exists else absolute.exists()


@pytest.mark.parametrize("name", [".", "..", "../external-phone"])
def test_avd_name_rejects_directory_traversal(android_host, tmp_path, name):
    sdk, java = host_tools(tmp_path / "supplied")
    registry, _name = host_avd(tmp_path / "supplied")
    with pytest.raises(ValueError, match="--avd_name"):
        emulator_infer.resolve_android_host(config(), sdk_root=sdk, java_home=java,
                                            avd_home=registry, avd_name=name)


def test_cli_missing_host_settings_fails_before_model_private_manifest_or_storage_access(
    android_host, tmp_path, monkeypatch,
):
    monkeypatch.setattr(emulator_infer, "REPOSITORY", tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("Host configuration must be validated before model or private input access")

    monkeypatch.setattr(emulator_infer, "resolve_model_path", forbidden)
    monkeypatch.setattr(emulator_infer, "resolve_output_path", forbidden)
    monkeypatch.setattr(emulator_infer, "verify_android_bundle", forbidden)
    with pytest.raises(ValueError, match="--sdk_root"):
        emulator_infer.main(["--audio_manifest", "private-do-not-open.jsonl"])
    assert not (tmp_path / "input_output_data").exists()


def test_adb_and_emulator_launch_use_supplied_environment_without_phone_creation(tmp_path, monkeypatch):
    backend = backend_with_storage(tmp_path)
    sdk, java = host_tools(tmp_path / "supplied host tools")
    registry, name = host_avd(tmp_path / "external phone")
    phone = registry / f"{name}.avd"
    (phone / "userdata.img").write_bytes(b"existing phone")
    before = {path.relative_to(registry) for path in registry.rglob("*")}
    backend.sdk, backend.java, backend.avd_home = sdk, java, registry
    backend.config = {**config(), "avd_name": name}
    backend.emulator, backend.adb, backend.serial = "supplied-emulator", "supplied-adb", "emulator-5556"
    monkeypatch.setenv("ANDROID_SDK_ROOT", "wrong-inherited-sdk")
    monkeypatch.setenv("ANDROID_HOME", "wrong-inherited-sdk")
    monkeypatch.setenv("JAVA_HOME", "wrong-inherited-java")
    monkeypatch.setenv("ANDROID_AVD_HOME", "wrong-inherited-registry")
    calls = []

    def check_environment(env):
        assert env["ANDROID_SDK_ROOT"] == env["ANDROID_HOME"] == str(sdk)
        assert env["JAVA_HOME"] == str(java)
        assert env["ANDROID_AVD_HOME"] == str(registry)

    def command(args, **kwargs):
        calls.append(args)
        check_environment(kwargs["env"])
        output = b""
        if args[-1] == "get-state":
            output = b"offline"
        elif args[-1] == "-list-avds" or args[-3:] == ["emu", "avd", "name"]:
            output = name.encode()
        elif args[-2:] == ["getprop", "sys.boot_completed"]:
            output = b"1"
        elif args[-2] == "getprop":
            output = {"ro.kernel.qemu": b"1", "ro.boot.qemu": b"1",
                      "ro.build.version.sdk": b"36", "ro.product.cpu.abi": b"x86_64"}[args[-1]]
        return CompletedProcess(args, 0, output, b"")

    def launch(args, **kwargs):
        calls.append(args)
        check_environment(kwargs["env"])
        assert "-wipe-data" not in args and "-datadir" not in args
        assert args[args.index("-avd") + 1] == name
        return object()

    monkeypatch.setattr(emulator_infer, "run_command", command)
    monkeypatch.setattr(emulator_infer.subprocess, "Popen", launch)
    backend.ensure_device()
    assert any("-avd" in args for args in calls)
    assert {path.relative_to(registry) for path in registry.rglob("*")} == before
    assert (phone / "userdata.img").read_bytes() == b"existing phone"
    assert not (tmp_path / ".android").exists()


def evidence():
    return {
        "android_app_executed": True, "physical_device_validated": False,
        "api_level": 36, "app_id": "com.example.nemoasrdemo",
        "onnxruntime_version": "1.22.0", "model_sha256": ANDROID_MODEL_SHA256,
        "vocab_sha256": "vocab", "supported_abis": ["x86_64"],
        "intra_op_threads": 1, "inter_op_threads": 1,
    }


@pytest.mark.parametrize("key,value", [
    ("model_sha256", "wrong-model"), ("vocab_sha256", "wrong-vocab"),
    ("onnxruntime_version", "1.23.2"), ("android_app_executed", False),
    ("android_app_executed", 1), ("physical_device_validated", True),
    ("api_level", 37), ("supported_abis", ["arm64-v8a", "x86_64"]),
])
def test_wrong_android_evidence_cannot_publish_a_real_app_result(key, value):
    observed = evidence()
    observed[key] = value
    with pytest.raises(RuntimeError):
        validate_android_evidence(observed, config(), "vocab")


def test_complete_android_evidence_is_accepted():
    validate_android_evidence(evidence(), config(), "vocab")
    missing = evidence()
    missing.pop("model_sha256")
    with pytest.raises(RuntimeError, match="model_sha256"):
        validate_android_evidence(missing, config(), "vocab")


@pytest.mark.parametrize("key,value", [
    ("workspace", "../outside"), ("emulator_port", 5555),
    ("avd_name", "other;command"), ("api_level", True),
    ("reference_revision", "main"), ("onnxruntime_version", "latest"),
])
def test_invalid_emulator_configuration_is_rejected(tmp_path, key, value):
    values = config()
    values[key] = value
    path = tmp_path / "emulator.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError):
        load_emulator_config(path)


def test_results_preserve_text_and_reject_missing_reordered_or_changed_wavs():
    items = [{"audio_filepath": "one.wav", "audio_sha256": "one", "duration": 1.0},
             {"audio_filepath": "two.wav", "audio_sha256": "two", "duration": 2.0}]
    rows = [{**item, "pred_text": "  mtoto ▁anasoma  "} for item in items]
    assert validate_results(rows, items)[0].pred_text == "  mtoto ▁anasoma  "
    for invalid in (rows[:1], list(reversed(rows))):
        with pytest.raises(RuntimeError):
            validate_results(invalid, items)
    changed = deepcopy(rows)
    changed[0]["audio_sha256"] = "modified"
    with pytest.raises(RuntimeError):
        validate_results(changed, items)


def test_pilot_is_limited_and_covers_each_available_task(tmp_path):
    rows = []
    baseline = {}
    for task in ("letters_grid", "passage_passage", "nonwords_isolated", "syllables_grid"):
        for index in range(3):
            path = tmp_path / f"010102_080205_G_{task}_segment{index}.wav"
            path.write_bytes(b"fixture")
            row = {"audio_filepath": str(path), "duration": index + 1}
            rows.append(row)
            baseline[str(path).replace("\\", "/")] = "" if index == 0 else "mtoto"
    selected = select_pilot(rows, 4, baseline)
    assert len(selected) == 4
    assert all("segment1" in row["audio_filepath"] for row in selected)
    assert {Path(row["audio_filepath"]).stem.split("_", 3)[-1].rsplit("_segment", 1)[0] for row in selected} == {
        "letters_grid", "passage_passage", "nonwords_isolated", "syllables_grid"}


@pytest.mark.parametrize("arguments,selected,excluded", [
    ([], 24, True), (["--smoke_test"], 1, True), (["--max_items", "50"], 50, False),
])
def test_cli_defaults_to_limited_validation_and_bounds_android_batches(tmp_path, monkeypatch, arguments, selected, excluded):
    rows = []
    for index in range(50):
        path = tmp_path / f"010102_080205_G_passage_segment{index}.wav"
        path.write_bytes(b"fixture")
        rows.append({"audio_filepath": str(path), "duration": 1.0})
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    backend = backend_with_storage(tmp_path)
    backend.model_path = tmp_path / "model.int8.onnx"
    calls = []
    host_overrides = {"sdk_root": "user SDK", "java_home": "user JDK", "avd_home": "user AVD home",
                      "avd_name": "User_API36", "emulator_port": 5560}

    def make_backend(*args, **kwargs):
        assert kwargs == host_overrides
        return backend

    monkeypatch.setattr(emulator_infer, "AndroidEmulatorBackend", make_backend)
    monkeypatch.setattr(emulator_infer, "resolve_android_host", lambda *args, **kwargs: config())
    monkeypatch.setattr(emulator_infer, "resolve_model_path", lambda profile: backend.model_path)

    def collect(**kwargs):
        calls.append(kwargs)
        return tmp_path / "transcriptions.jsonl"

    monkeypatch.setattr(emulator_infer, "run_backend", collect)
    emulator_infer.main(["--audio_manifest", str(manifest), "--inference_profile",
                        str(ROOT / "src/inference/runtimes/onnxruntime/profiles/swahili-exp41-ctc-android-emulator-int8.yaml"),
                        "--sdk_root", "user SDK", "--java-home", "user JDK", "--avd_home", "user AVD home",
                        "--avd-name", "User_API36", "--emulator_port", "5560", *arguments])
    assert len(calls) == 1
    assert calls[0]["smoke_test"] is excluded
    assert calls[0]["batch_size"] == min(24, selected)
    assert calls[0]["checkpoint"] is (not excluded)
    assert len(Path(calls[0]["audio_manifest"]).read_text().splitlines()) == selected
    assert backend.input_selection["selected_items"] == selected
    assert backend.input_selection["excluded_from_full_run_leaderboards"] is excluded
    if not excluded:
        assert backend.input_selection["selection_policy"] == "original_manifest_order"


def test_emulator_cli_reads_relocated_manifest_without_rewriting_audio_ids(tmp_path, monkeypatch):
    old_root = tmp_path / "input_output_data/output/experiments/dataset"
    recorded_audio = str(old_root / "audio_segments/010102_080205_G_passage_segment1.wav")
    physical_audio = canonical_output_path(recorded_audio)
    physical_audio.parent.mkdir(parents=True)
    physical_audio.write_bytes(b"fixture")
    recorded_manifest = old_root / "manifests/segments.jsonl"
    physical_manifest = canonical_output_path(recorded_manifest)
    physical_manifest.parent.mkdir(parents=True)
    manifest_bytes = (json.dumps({"audio_filepath": recorded_audio, "duration": 1.0}) + "\n").encode()
    physical_manifest.write_bytes(manifest_bytes)
    backend = backend_with_storage(tmp_path)
    backend.model_path = tmp_path / "model.int8.onnx"
    monkeypatch.setattr(emulator_infer, "AndroidEmulatorBackend", lambda *args, **kwargs: backend)
    monkeypatch.setattr(emulator_infer, "resolve_android_host", lambda *args, **kwargs: config())
    monkeypatch.setattr(emulator_infer, "resolve_model_path", lambda profile: backend.model_path)
    captured = []

    def collect(**kwargs):
        captured.extend(json.loads(line) for line in Path(kwargs["audio_manifest"]).read_text().splitlines())
        return tmp_path / "transcriptions.jsonl"

    monkeypatch.setattr(emulator_infer, "run_backend", collect)
    emulator_infer.main(["--audio_manifest", str(recorded_manifest)])
    assert captured == [{"audio_filepath": recorded_audio, "duration": 1.0}]
    assert physical_manifest.read_bytes() == manifest_bytes


def test_full_manifest_order_is_independent_of_proxy_predictions(tmp_path):
    paths = [tmp_path / f"010102_080205_G_{task}_segment1.wav"
             for task in ("passage", "letters_grid", "iso_letter_1")]
    for path in paths:
        path.write_bytes(b"fixture")
    rows = [{"audio_filepath": str(path), "duration": 10 - index} for index, path in enumerate(paths)]
    baseline = {str(path).replace("\\", "/"): "" if index == 0 else "a" for index, path in enumerate(paths)}
    assert select_pilot(rows, 3, baseline) == rows
    assert select_pilot(rows, 100, {}) == rows


@pytest.mark.parametrize("name,group", [
    ("iso_letter_1", "letters_isolated"), ("iso_letter_3", "letters_isolated"),
    ("iso_random_letters4_2", "letters_isolated"), ("letters_grid", "letters_grid"),
    ("non_words_grid", "nonwords_grid"), ("iso_non_word4", "nonwords_isolated"),
    ("iso_random_nw_jami", "nonwords_isolated"), ("iso_syllable3_2", "syllables_isolated"),
    ("random_syl12_3", "syllables_isolated"), ("syllables_grid_3", "syllables_grid"),
    ("passage25", "passage_passage"),
])
def test_item_numbers_do_not_split_task_categories(name, group):
    assert task_group(f"010102_080205_G_{name}_segment1.wav") == group


@pytest.mark.parametrize("intact", [True, False])
@pytest.mark.parametrize("source_file", [True, False])
def test_binary_transfer_checks_private_copy_before_accepting_success(tmp_path, monkeypatch, intact, source_file):
    backend = backend_with_storage(tmp_path)
    contents = b"complete-wav\x00\r\n\xff"
    source = tmp_path / "source.wav"
    if source_file:
        source.write_bytes(contents)
    supplied = source if source_file else contents
    calls = []

    def adb(*args, **kwargs):
        calls.append(args)
        if args[0] == "push":
            assert Path(args[1]).read_bytes() == contents
            if source_file:
                assert Path(args[1]) == source
        if args[:3] == ("shell", "rm", "-f"):
            assert kwargs.get("check", True) is True
        observed = contents if intact else contents[:3]
        output = hashlib.sha256(observed).hexdigest().encode() if "sha256sum" in args else b""
        return CompletedProcess(args, 0, output, b"")

    monkeypatch.setattr(backend, "adb_command", adb)
    if intact:
        backend.write_device_file("files/evaluation_ab/00000.wav", supplied)
    else:
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            backend.write_device_file("files/evaluation_ab/00000.wav", supplied)
    assert calls[0][0] == "push"
    assert "cp" in calls[1] and "sha256sum" in calls[2]
    assert calls[-1][:3] == ("shell", "rm", "-f")
    assert not list(backend.workspace.iterdir())
    assert source.exists() is source_file


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_transfer_failure_removes_host_manifest_and_device_staging(tmp_path, monkeypatch, failure):
    backend = backend_with_storage(tmp_path)
    calls = []

    def adb(*args, **kwargs):
        calls.append(args)
        if args[0] == "push":
            raise failure("interrupted transfer")
        return CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(backend, "adb_command", adb)
    with pytest.raises(failure, match="interrupted transfer"):
        backend.write_device_file("files/evaluation_ab/manifest.jsonl", b"manifest")
    assert calls[-1][:3] == ("shell", "rm", "-f")
    assert not list(backend.workspace.iterdir())


def test_staging_cleanup_failure_is_visible(tmp_path, monkeypatch):
    backend = backend_with_storage(tmp_path)

    def adb(*args, **kwargs):
        if args[:3] == ("shell", "rm", "-f"):
            raise RuntimeError("device staging cleanup failed")
        output = hashlib.sha256(b"manifest").hexdigest().encode() if "sha256sum" in args else b""
        return CompletedProcess(args, 0, output, b"")

    monkeypatch.setattr(backend, "adb_command", adb)
    with pytest.raises(RuntimeError, match="device staging cleanup failed"):
        backend.write_device_file("files/evaluation_ab/manifest.jsonl", b"manifest")
    assert not list(backend.workspace.iterdir())


def test_reconnect_cleanup_removes_only_exact_owned_device_names(monkeypatch):
    backend = object.__new__(AndroidEmulatorBackend)
    staging = "evaluation_transfer_" + "a1" * 16
    run = "evaluation_" + "b2" * 16
    unrelated = [
        "asr", "unrelated.wav", "evaluation_notes", "evaluation_" + "A" * 32,
        "evaluation_" + "a" * 31, "evaluation_" + "a" * 33,
        "evaluation_" + "c" * 32 + ";rm", "../evaluation_" + "d" * 32,
        "evaluation_transfer_" + "A" * 32, "evaluation_transfer_" + "e" * 31,
        "evaluation_transfer_" + "f" * 33, "evaluation_transfer_" + "0" * 32 + ".wav",
    ]
    calls = []

    def adb(*args, **kwargs):
        calls.append(args)
        output = b""
        if args == ("shell", "ls", "-1", "/data/local/tmp"):
            output = "\n".join([staging, *unrelated]).encode()
        elif args == ("shell", "run-as", emulator_infer.PACKAGE, "ls", "-1", "files"):
            output = "\n".join([run, *unrelated]).encode()
        assert kwargs.get("check", True) is True
        return CompletedProcess(args, 0, output, b"")

    monkeypatch.setattr(backend, "adb_command", adb)
    backend.cleanup_stale_transfers()

    removals = [args for args in calls if "rm" in args]
    assert removals == [
        ("shell", "rm", "-f", "/data/local/tmp/" + staging),
        ("shell", "run-as", emulator_infer.PACKAGE, "rm", "-rf", "files/" + run),
    ]


@pytest.mark.parametrize("failure_at", ["staging_list", "staging_remove", "app_list", "app_remove"])
def test_reconnect_cleanup_reports_device_failures(monkeypatch, failure_at):
    backend = object.__new__(AndroidEmulatorBackend)
    staging = "evaluation_transfer_" + "a" * 32
    run = "evaluation_" + "b" * 32

    def adb(*args, **kwargs):
        operation = None
        output = b""
        if args == ("shell", "ls", "-1", "/data/local/tmp"):
            operation, output = "staging_list", staging.encode()
        elif args[:3] == ("shell", "rm", "-f"):
            operation = "staging_remove"
        elif args == ("shell", "run-as", emulator_infer.PACKAGE, "ls", "-1", "files"):
            operation, output = "app_list", run.encode()
        elif args[:5] == ("shell", "run-as", emulator_infer.PACKAGE, "rm", "-rf"):
            operation = "app_remove"
        if operation == failure_at:
            raise RuntimeError("reconnect cleanup failed")
        return CompletedProcess(args, 0, output, b"")

    monkeypatch.setattr(backend, "adb_command", adb)
    with pytest.raises(RuntimeError, match="reconnect cleanup failed"):
        backend.cleanup_stale_transfers()


@pytest.mark.parametrize("installed_hash", ["fixture-sha256", "unexpected"])
def test_install_checks_device_identity_before_retrying_stale_cleanup(
    tmp_path, monkeypatch, installed_hash
):
    backend = backend_with_storage(tmp_path)
    backend.apk, backend.test_apk = backend.environment_root / "app.apk", backend.environment_root / "test.apk"
    backend.apk.write_bytes(b"apk")
    backend.test_apk.write_bytes(b"test-apk")
    backend.verified = {"model_sha256": "model"}
    backend.vocab_sha256 = "vocab"
    backend.ready = False
    identity = {
        "source_revision": emulator_infer.ANDROID_REFERENCE_REVISION,
        "model_sha256": "model", "vocab_sha256": "vocab",
        "bundled_test_audio_sha256": hashlib.sha256(emulator_infer._synthetic_test_wav()).hexdigest(),
        "test_bridge_sha256": "fixture-sha256", "apk_sha256": "fixture-sha256",
        "test_apk_sha256": "fixture-sha256",
    }
    backend.storage.build_identity.write_text(json.dumps(identity), encoding="utf-8")
    monkeypatch.setattr(emulator_infer, "sha256_file", lambda path: "fixture-sha256")
    calls = []
    monkeypatch.setattr(backend, "ensure_device", lambda: calls.append("verify_device"))
    monkeypatch.setattr(backend, "cleanup_stale_transfers", lambda: calls.append("cleanup"))

    def adb(*args, **kwargs):
        output = b""
        if args[:3] == ("shell", "pm", "path"):
            output = b"package:/data/app/base.apk"
        elif args[:2] == ("shell", "sha256sum"):
            calls.append("verify_apk")
            output = installed_hash.encode()
        return CompletedProcess(args, 0, output, b"")

    monkeypatch.setattr(backend, "adb_command", adb)
    if installed_hash == "unexpected":
        with pytest.raises(RuntimeError, match="Installed APK checksum"):
            backend.install()
        assert calls == ["verify_device", "verify_apk"]
        assert backend.ready is False
    else:
        backend.install()
        assert calls == ["verify_device", "verify_apk", "cleanup"]
        assert backend.ready is True


def test_build_bundles_synthetic_silence_without_an_evaluation_recording(tmp_path, monkeypatch):
    backend = backend_with_storage(tmp_path)
    (backend.source / ".git").mkdir(parents=True)
    backend.model_path = tmp_path / "model.int8.onnx"
    backend.model_path.write_bytes(b"model")
    (tmp_path / "vocab.txt").write_text("tokens", encoding="utf-8")
    backend.sdk, backend.java = tmp_path / "sdk", tmp_path / "java"
    backend.config = config()
    backend.verified = {"model_sha256": "model"}
    backend.vocab_sha256 = "vocab"
    backend.apk, backend.test_apk = backend.environment_root / "app.apk", backend.environment_root / "test.apk"
    monkeypatch.setenv("ANDROID_SDK_ROOT", "inherited wrong SDK")
    monkeypatch.setenv("ANDROID_HOME", "inherited wrong SDK")
    monkeypatch.setenv("JAVA_HOME", "inherited wrong JDK")
    monkeypatch.setenv("ANDROID_AVD_HOME", "inherited wrong AVD registry")

    def command(args, **kwargs):
        if "assembleDebug" in args:
            assert kwargs["env"]["GRADLE_USER_HOME"] == str(backend.storage.gradle_cache)
            assert kwargs["env"]["ANDROID_SDK_ROOT"] == kwargs["env"]["ANDROID_HOME"] == str(backend.sdk)
            assert kwargs["env"]["JAVA_HOME"] == str(backend.java)
            assert kwargs["env"]["ANDROID_AVD_HOME"] == str(backend.avd_home)
        output = emulator_infer.ANDROID_REFERENCE_REVISION.encode() if "rev-parse" in args else b""
        return CompletedProcess(args, 0, output, b"")

    monkeypatch.setattr(emulator_infer, "run_command", command)
    monkeypatch.setattr(emulator_infer, "sha256_file", lambda path: "fixture-sha256")
    backend.build()
    bundled = backend.project / "app/src/main/assets/asr/test.wav"
    with wave.open(str(bundled), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, 16000, 16000)
        assert wav.readframes(wav.getnframes()) == b"\x00\x00" * 16000
    identity = json.loads(backend.storage.build_identity.read_text(encoding="utf-8"))
    assert identity["bundled_test_audio_sha256"] == hashlib.sha256(bundled.read_bytes()).hexdigest()
    assert (backend.workspace / "build.log").is_file()
    assert not (backend.workspace / "source").exists()
    assert not (backend.workspace / "build_identity.json").exists()


@pytest.mark.parametrize("bundled_hash", [None, "old-dataset-audio"])
def test_install_requires_a_build_with_the_synthetic_audio_asset(tmp_path, monkeypatch, bundled_hash):
    backend = backend_with_storage(tmp_path)
    backend.apk, backend.test_apk = backend.environment_root / "app.apk", backend.environment_root / "test.apk"
    backend.apk.write_bytes(b"apk")
    backend.test_apk.write_bytes(b"test-apk")
    backend.verified = {"model_sha256": "model"}
    backend.vocab_sha256 = "vocab"
    identity = {
        "source_revision": emulator_infer.ANDROID_REFERENCE_REVISION,
        "model_sha256": "model", "vocab_sha256": "vocab",
        "test_bridge_sha256": "fixture-sha256", "apk_sha256": "fixture-sha256",
        "test_apk_sha256": "fixture-sha256",
    }
    if bundled_hash is not None:
        identity["bundled_test_audio_sha256"] = bundled_hash
    backend.storage.build_identity.write_text(json.dumps(identity), encoding="utf-8")
    monkeypatch.setattr(emulator_infer, "sha256_file", lambda path: "fixture-sha256")

    def forbidden(*args, **kwargs):
        pytest.fail("An old build must be rejected before accessing the emulator")

    monkeypatch.setattr(backend, "ensure_device", forbidden)
    monkeypatch.setattr(backend, "adb_command", forbidden)
    with pytest.raises(RuntimeError, match="bundled_test_audio_sha256; run with --build first"):
        backend.install()


@pytest.mark.parametrize("outcome", ["success", "transfer", "instrumentation", "interrupt", "results", "cleanup"])
def test_batch_removes_private_recordings_on_success_failure_and_interrupt(tmp_path, monkeypatch, outcome):
    backend = backend_with_storage(tmp_path)
    backend.ready = True
    backend.config = config()
    backend.vocab_sha256 = "vocab"
    backend.android_observations, backend.timings = [], []
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 160)
    device_files = {}
    calls = []

    def adb(*args, **kwargs):
        calls.append(args)
        output = b""
        if args[0] == "push":
            if outcome == "transfer":
                raise RuntimeError("transfer failed")
            host_path = Path(args[1])
            if host_path.suffix == ".wav":
                assert host_path == source
            device_files[args[2]] = host_path.read_bytes()
        elif args[:4] == ("shell", "run-as", emulator_infer.PACKAGE, "cp"):
            device_files[args[5]] = device_files[args[4]]
        elif args[:4] == ("shell", "run-as", emulator_infer.PACKAGE, "sha256sum"):
            output = hashlib.sha256(device_files[args[4]]).hexdigest().encode()
        elif args[:3] == ("shell", "rm", "-f"):
            device_files.pop(args[3], None)
        elif args[:3] == ("shell", "am", "instrument"):
            if outcome == "interrupt":
                raise KeyboardInterrupt("instrumentation interrupted")
            output = b"FAILURES!!!" if outcome == "instrumentation" else b"OK (1 test)"
        elif args[:4] == ("exec-out", "run-as", emulator_infer.PACKAGE, "cat"):
            if args[4].endswith("android_metadata.json"):
                output = json.dumps(evidence()).encode()
            else:
                manifest = next(value for key, value in device_files.items() if key.endswith("manifest.jsonl"))
                items = [json.loads(line) for line in manifest.splitlines()]
                rows = [{**item, "pred_text": "fixture", "android_inference_ms": 1.0} for item in items]
                if outcome == "results":
                    rows[0]["audio_sha256"] = "changed"
                output = "".join(json.dumps(row) + "\n" for row in rows).encode()
        elif args[:5] == ("shell", "run-as", emulator_infer.PACKAGE, "rm", "-rf"):
            assert kwargs.get("check", True) is True
            if outcome == "cleanup":
                raise RuntimeError("private audio cleanup failed")
            for key in list(device_files):
                if key.startswith(args[5] + "/"):
                    device_files.pop(key)
        return CompletedProcess(args, 0, output, b"")

    monkeypatch.setattr(backend, "adb_command", adb)
    if outcome == "success":
        assert backend.transcribe_batch([str(source)])[0].pred_text == "fixture"
    else:
        failure = KeyboardInterrupt if outcome == "interrupt" else RuntimeError
        with pytest.raises(failure):
            backend.transcribe_batch([str(source)])
    assert calls[-1][:5] == ("shell", "run-as", emulator_infer.PACKAGE, "rm", "-rf")
    assert calls[-1][5].startswith("files/evaluation_")
    assert not list(backend.workspace.glob("*.bin"))
    assert source.is_file()
    if outcome != "cleanup":
        assert not device_files


def test_emulator_profile_and_reporting_cannot_be_confused_with_pc_proxy():
    profile = load_profile(ROOT / "src/inference/runtimes/onnxruntime/profiles/swahili-exp41-ctc-android-emulator-int8.yaml")
    assert profile.adapter == "android_app"
    assert profile.pipeline_contract.execution_stack == "android_app_on_emulator"
    assert execution_target_label(profile.to_dict(), {}, {}) == "android-emulator-unverified"
    label, verified = execution_stack_context(profile.to_dict(), {}, {})
    assert not verified
    assert "execution not verified" in label
    metadata = {"inference_adapter": {"android_app_executed": True,
                "execution_platform": "android_emulator", "onnxruntime_version": "1.22.0"}}
    assert execution_target_label(profile.to_dict(), metadata, {}) == "android-emulator"
    label, verified = execution_stack_context(profile.to_dict(), metadata, {})
    assert verified and LABEL in label


@pytest.fixture
def finalized_android_resume(tmp_path, monkeypatch):
    from inference import runner
    from inference.contracts import TranscriptionResult

    class Backend:
        def __init__(self):
            self.executed = False

        def transcribe_batch(self, paths):
            self.executed = True
            return [TranscriptionResult(path, 1.0, "test") for path in paths]

        def metadata(self):
            return {"inference_library": "onnxruntime", "adapter": "android_app",
                    "execution_platform": "android_emulator", "android_app_executed": self.executed,
                    "onnxruntime_version": "1.22.0" if self.executed else None}

        def close(self):
            pass

    profile_path = ROOT / "src/inference/runtimes/onnxruntime/profiles/swahili-exp41-ctc-android-emulator-int8.yaml"
    profile = load_profile(profile_path)
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(json.dumps({"audio_filepath": "example.wav"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(runner, "git_identity", dict)
    monkeypatch.setattr(runner, "package_versions", dict)

    def interrupt_after_last_batch(paths):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "summarize_wav_headers", interrupt_after_last_batch)
    arguments = {"profile": profile, "profile_path": str(profile_path), "model_path": "model.int8.onnx",
                 "model_identity": {"kind": "file"}, "root_audio_dir": None, "audio_manifest": str(manifest),
                 "output_root": str(tmp_path / "output"), "batch_size": 24, "checkpoint": True}
    with pytest.raises(KeyboardInterrupt):
        runner.run_backend(backend=Backend(), **arguments)
    checkpoint = next((tmp_path / "output").rglob("run_state.json")).parent
    monkeypatch.setattr(runner, "summarize_wav_headers", lambda paths: {})
    result = runner.run_backend(backend=Backend(), resume_run=str(checkpoint), **arguments)
    metadata = json.loads((result.parent / "run_metadata.json").read_text(encoding="utf-8"))
    return profile.to_dict(), metadata


def test_finalization_only_resume_uses_prior_android_evidence_without_changing_attempts(finalized_android_resume):
    profile, metadata = finalized_android_resume
    assert metadata["inference_adapter"]["android_app_executed"] is False
    assert metadata["attempts"][0]["inference_adapter"]["android_app_executed"] is True
    assert metadata["attempts"][-1]["completed_items"] == 0
    before = deepcopy(metadata)
    label, verified = execution_stack_context(profile, metadata, {})
    assert verified and "ONNX Runtime Android 1.22.0" in label
    assert execution_target_label(profile, metadata, {}) == "android-emulator"
    assert metadata == before


@pytest.mark.parametrize("attempt_index,key,value", [
    (-1, "completed_items", 1),
    (-1, "start_item", 0),
    (0, "observations_complete", False),
    (0, "inference_adapter", {"android_app_executed": False, "execution_platform": "android_emulator"}),
    (0, "inference_adapter", {"android_app_executed": True, "execution_platform": "pc_proxy"}),
])
def test_resume_does_not_reuse_missing_or_inapplicable_android_evidence(
    finalized_android_resume, attempt_index, key, value
):
    profile, metadata = finalized_android_resume
    metadata["attempts"][attempt_index][key] = value
    assert execution_stack_context(profile, metadata, {})[1] is False
    assert execution_target_label(profile, metadata, {}) == "android-emulator-unverified"
