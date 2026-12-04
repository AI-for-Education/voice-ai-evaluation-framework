"""Protect checkout entrypoints, storage roots and package boundaries."""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from contracts.paths import inference_storage_root, repository_root
from inference.profile import ProfileError, default_model_root, load_profile

ROOT = Path(__file__).resolve().parents[1]
SCAFFOLD_MARKERS = {
    'input_output_data/.gitkeep',
    'input_output_data/input/01_raw/.gitkeep',
    'input_output_data/input/02_prepared/.gitkeep',
    'input_output_data/inference_models/nemo/models/.gitkeep',
    'input_output_data/inference_models/transformers/models/.gitkeep',
    'input_output_data/inference_models/onnxruntime/models/.gitkeep',
    'input_output_data/inference_models/torch/models/.gitkeep',
    'input_output_data/inference_models/sherpa_onnx/models/.gitkeep',
    'input_output_data/inference_models/multimodal/models/.gitkeep',
    'input_output_data/inference_models/omnilingual/models/.gitkeep',
    'input_output_data/inference_models/onnxruntime/android/.gitkeep',
    'input_output_data/inference_models/multimodal/tmp/phi4/.gitkeep',
    'input_output_data/output/01_infer/transcripts/.gitkeep',
    'input_output_data/output/02_evaluate/evaluations/.gitkeep',
    'input_output_data/output/02_evaluate/leaderboards/.gitkeep',
    'input_output_data/output/90_checks/smoke_tests/.gitkeep',
    'input_output_data/output/98_support/android_emulator/.gitkeep',
}


def test_repository_root_is_independent_of_current_directory(monkeypatch, tmp_path):
    monkeypatch.delenv('VOICE_EVAL_REPOSITORY_ROOT', raising=False)
    monkeypatch.chdir(tmp_path)
    assert repository_root() == ROOT


def test_configured_root_precedence_and_validation(monkeypatch, tmp_path):
    container = tmp_path / 'container'
    container.mkdir()
    monkeypatch.setenv('VOICE_EVAL_REPOSITORY_ROOT', str(container))
    assert repository_root() == container
    assert repository_root(ROOT) == ROOT
    with pytest.raises(ValueError, match='not a directory'):
        repository_root(tmp_path / 'missing')


def test_profiles_use_explicit_paths_and_preserve_storage(monkeypatch, tmp_path):
    monkeypatch.delenv('ASR_MODEL_ROOT', raising=False)
    monkeypatch.delenv('VOICE_EVAL_REPOSITORY_ROOT', raising=False)
    old = ROOT / 'inference/nemo/profiles/swahili-exp41-ctc.yaml'
    new = ROOT / 'src/inference/runtimes/nemo/profiles/swahili-exp41-ctc.yaml'
    with pytest.raises(ProfileError, match='Inference profile not found'):
        load_profile(old)
    assert default_model_root('nemo') == ROOT / 'input_output_data/inference_models/nemo/models'
    supplied = tmp_path / 'user profile.yaml'
    supplied.write_text(new.read_text(encoding='utf-8'), encoding='utf-8')
    assert load_profile(supplied).to_dict() == load_profile(new).to_dict()


def test_source_package_and_model_storage_are_separate():
    assert Path(importlib.import_module('inference').__file__).parent == ROOT / 'src/inference'
    assert not (ROOT / 'inference').exists()
    assert inference_storage_root() == ROOT / 'input_output_data/inference_models'


def test_model_store_obeys_configured_root_and_model_override(monkeypatch, tmp_path):
    monkeypatch.setenv('VOICE_EVAL_REPOSITORY_ROOT', str(tmp_path))
    monkeypatch.delenv('ASR_MODEL_ROOT', raising=False)
    assert default_model_root('nemo') == tmp_path / 'input_output_data/inference_models/nemo/models'
    monkeypatch.setenv('ASR_MODEL_ROOT', '/models')
    assert default_model_root('nemo') == Path('/models')


@pytest.mark.parametrize('direct,canonical,option', [
    ('src/evaluate/inputs/build_manifest.py', 'evaluate.inputs.build_manifest', '--prediction_manifest'),
    ('src/evaluate/pipeline.py', 'evaluate.pipeline', '--manifest_in'),
    ('src/prepare/segmentation/segment_manifests.py', 'prepare.segmentation.segment_manifests', '--manifest-in'),
    ('scripts/A_prepare/make_ref_manifest.py', 'scripts.A_prepare.make_ref_manifest', '--dataset_root'),
    ('scripts/A_prepare/build_reference_views.py', 'scripts.A_prepare.build_reference_views', '--manifest_in'),
    ('src/evaluate/inputs/make_nemo_manifests.py', 'evaluate.inputs.make_nemo_manifests', '--nemo_hyp_manifest'),
    ('src/evaluate/reporting/build_leaderboard_html.py', 'evaluate.reporting.build_leaderboard_html', '--g2p-system-id'),
])
def test_canonical_commands_work_outside_checkout(tmp_path, direct, canonical, option):
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), str(ROOT)])
    for invocation in ([str(ROOT / direct)], ['-m', canonical]):
        result = subprocess.run(
            [sys.executable, *invocation, '--help'], cwd=tmp_path, env=env,
            capture_output=True, text=True, timeout=60, check=False,
        )
        assert result.returncode == 0, result.stderr
        assert option in result.stdout


@pytest.mark.parametrize('runtime', [
    'nemo', 'transformers', 'sherpa_onnx', 'torch', 'onnxruntime',
    'multimodal', 'omnilingual', 'openrouter',
])
def test_canonical_inference_module_command(runtime, tmp_path):
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), str(ROOT)])
    result = subprocess.run(
        [sys.executable, '-m', f'inference.runtimes.{runtime}.infer', '--help'],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert '--inference_profile' in result.stdout


def test_retired_command_paths_and_alias_packages_are_absent():
    for path in ('infer.py', '_command_compat.py', 'manifest_pipeline.py',
                 'segment_manifests.py', 'eval_pipeline2.py', 'egra_dashboard2.py',
                 'egra_leaderboard.py', 'tools', 'egra_eval2', 'outputs'):
        assert not (ROOT / path).exists(), path
    assert not list(ROOT.glob('run_*.sh'))
    for runtime in ('nemo', 'transformers', 'sherpa_onnx', 'torch', 'onnxruntime',
                    'multimodal', 'omnilingual', 'openrouter'):
        assert not (ROOT / 'src/inference' / runtime).exists()
        assert not (ROOT / 'inference' / runtime / 'infer.py').exists()


def test_private_payloads_remain_ignored_with_tracked_storage_scaffold():
    candidates = {
        'input_output_data/private.jsonl',
        'input_output_data/unexpected.md',
        'input_output_data/.secret',
        'input_output_data/input/01_raw/recording.wav',
        'input_output_data/input/01_raw/nested/recording.WAV',
        'input_output_data/input/01_raw/manifest.jsonl',
        'input_output_data/input/01_raw/README.md',
        'input_output_data/input/01_raw/.private-metadata',
        'input_output_data/input/02_prepared/manifests/audio.jsonl',
        'input_output_data/input/user_dataset/02_prepared/recording.wav',
        'input_output_data/inference_models/nemo/models/weights.bin',
        'input_output_data/inference_models/nemo/models/config.json',
        'input_output_data/inference_models/nemo/models/vocab.txt',
        'input_output_data/inference_models/nemo/models/.download-token',
        'input_output_data/inference_models/nemo/models/unexpected.md',
        'input_output_data/inference_models/onnxruntime/android/build_identity.json',
        'input_output_data/inference_models/multimodal/tmp/phi4/offloaded_weights.bin',
        'input_output_data/inference_models/multimodal/tmp/phi4/processor.json',
        'input_output_data/output/01_infer/transcripts/predictions.jsonl',
        'input_output_data/output/02_evaluate/evaluations/run_metadata.json',
        'input_output_data/output/90_checks/smoke_tests/private_manifest.jsonl',
        'input_output_data/output/98_support/android_emulator/.device-metadata',
        'input_output_data/output/98_support/logs/run.log',
        'input_output_data/output/99_archive/saved-run/private.jsonl',
        'input_output_data/output/new-workflow/README.md',
        'dev/docs/outputs/report.csv',
    }
    result = subprocess.run(
        ['git', 'check-ignore', '--no-index', '--stdin', '-z'], cwd=ROOT,
        input='\0'.join(sorted(candidates)) + '\0', capture_output=True,
        text=True, check=True,
    )
    assert set(result.stdout.rstrip('\0').split('\0')) == candidates


def test_storage_scaffold_is_empty_and_explicitly_tracked():
    for marker in sorted(SCAFFOLD_MARKERS):
        path = ROOT / marker
        assert path.is_file(), marker
        assert path.stat().st_size == 0, marker
    tracked = subprocess.check_output(
        ['git', 'ls-files', '-z', '--', 'input_output_data'], cwd=ROOT, text=True,
    )
    assert SCAFFOLD_MARKERS <= set(tracked.rstrip('\0').split('\0'))
    visible = SCAFFOLD_MARKERS | {
        'input_output_data/README.md',
    }
    result = subprocess.run(
        ['git', 'check-ignore', '--stdin', '-z'], cwd=ROOT,
        input='\0'.join(sorted(visible)) + '\0', capture_output=True,
        text=True, check=False,
    )
    assert result.returncode == 1, result.stderr or result.stdout
    assert result.stdout == ''
    versionable = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z', '--', 'input_output_data'],
        cwd=ROOT, text=True,
    )
    paths = set(versionable.rstrip('\0').split('\0'))
    assert SCAFFOLD_MARKERS <= paths
    unexpected = {
        path for path in paths
        if path != 'input_output_data/README.md' and Path(path).name != '.gitkeep'
    }
    assert not unexpected, f'Private payloads or nested repositories became visible: {sorted(unexpected)}'


def test_future_storage_markers_require_an_explicit_add():
    future_markers = {
        'input_output_data/input/user_dataset/.gitkeep',
        'input_output_data/input/user_dataset/02_prepared/manifests/.gitkeep',
        'input_output_data/inference_models/new_runtime/models/checkpoint/.gitkeep',
        'input_output_data/output/new-workflow/nested/.gitkeep',
        'input_output_data/output/99_archive/saved-run/.gitkeep',
    }
    for no_index, candidates in (
        ([], future_markers),
        (['--no-index'], future_markers | (SCAFFOLD_MARKERS - {'input_output_data/.gitkeep'})),
    ):
        result = subprocess.run(
            ['git', 'check-ignore', *no_index, '--stdin', '-z'], cwd=ROOT,
            input='\0'.join(sorted(candidates)) + '\0', capture_output=True,
            text=True, check=True,
        )
        assert set(result.stdout.rstrip('\0').split('\0')) == candidates


