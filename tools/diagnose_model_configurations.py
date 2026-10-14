"""Small, local diagnostics through existing inference adapters; never replace runs.

Comparisons are written to a separate directory. No profile, WAV, reference or
saved prediction is modified, and this command never calls a remote provider.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generation_termination(tokens, *, prompt_length, eos_ids, max_new_tokens=None, max_length=None):
    """Describe the observed stop; reaching a cap does not prove speech was lost."""
    response = list(tokens[prompt_length:])
    eos_ids = set(eos_ids or [])
    first_eos = next((i for i, token in enumerate(response) if token in eos_ids), None)
    observed = len(response) if first_eos is None else first_eos + 1
    cap = max_new_tokens if max_new_tokens is not None else (
        max(0, max_length - prompt_length) if max_length is not None else None
    )
    reached = cap is not None and observed >= cap
    return {
        "prompt_tokens": prompt_length,
        "generated_tokens_until_eos": observed,
        "returned_response_tokens": len(response),
        "eos_observed": first_eos is not None,
        "configured_output_cap_tokens": cap,
        "output_cap_reached": reached,
        "stop_reason": "eos" if first_eos is not None else "token_limit_without_eos" if reached else "unknown",
        "speech_truncation_demonstrated": False,
    }


@contextmanager
def trace_generation(backend, events):
    model = backend.model
    original = model.generate
    init_method = getattr(model, "_retrieve_init_tokens", None)
    limit_method = getattr(model, "_set_max_new_tokens_and_length", None)
    post_method = getattr(model, "_postprocess_outputs", None)
    init_length = [None]
    settings, inner = {}, []

    def describe(sequences, prompt):
        sequences = getattr(sequences, "sequences", sequences)
        if not hasattr(sequences, "tolist"):
            return []
        return [generation_termination(tokens, prompt_length=prompt, **settings) for tokens in sequences.tolist()]

    if limit_method is not None:
        @wraps(limit_method)
        def traced_limit(*args, **kwargs):
            bound = signature(limit_method).bind(*args, **kwargs).arguments
            result = limit_method(*args, **kwargs)
            resolved = bound["generation_config"]
            eos = resolved.eos_token_id
            settings.update(eos_ids=list(eos) if isinstance(eos, (list, tuple)) else [eos] if eos is not None else [],
                            max_new_tokens=resolved.max_new_tokens, max_length=resolved.max_length)
            return result
        model._set_max_new_tokens_and_length = traced_limit
    if post_method is not None:
        @wraps(post_method)
        def traced_post(*args, **kwargs):
            bound = signature(post_method).bind(*args, **kwargs).arguments
            # Whisper removes EOS/prompt tokens during segment postprocessing.
            # Observe its raw generation first, without changing the return value.
            prompt = int(bound["decoder_input_ids"].shape[-1])
            inner.extend(describe(bound["seek_outputs"], prompt))
            return post_method(*args, **kwargs)
        model._postprocess_outputs = traced_post
    if init_method is not None:
        @wraps(init_method)
        def traced_init(*args, **kwargs):
            tokens = init_method(*args, **kwargs)
            init_length[0] = int(tokens.shape[-1]) if hasattr(tokens, "shape") else len(tokens)
            return tokens
        model._retrieve_init_tokens = traced_init

    @wraps(original)
    def traced(*args, **kwargs):
        init_length[0] = None
        inner.clear()
        config = kwargs.get("generation_config") or model.generation_config
        eos = kwargs.get("eos_token_id", getattr(config, "eos_token_id", None))
        eos = list(eos) if isinstance(eos, (list, tuple)) else [eos] if eos is not None else []
        # Some generators mutate their configuration; freeze limits before calling.
        settings.update(eos_ids=eos,
                        max_new_tokens=kwargs.get("max_new_tokens", getattr(config, "max_new_tokens", None)),
                        max_length=kwargs.get("max_length", getattr(config, "max_length", None)))
        output = original(*args, **kwargs)
        sequences = output.get("sequences") if isinstance(output, dict) else getattr(output, "sequences", output)
        is_encoder_decoder = bool(getattr(model.config, "is_encoder_decoder", False))
        input_ids = kwargs.get("decoder_input_ids" if is_encoder_decoder else "input_ids")
        prompt = int(input_ids.shape[-1]) if input_ids is not None else init_length[0] or (1 if is_encoder_decoder else 0)
        event = {"attention_mask_present": kwargs.get("attention_mask") is not None, "outputs": []}
        if inner:
            event["outputs"] = list(inner)
            event["observed_at"] = "before_whisper_segment_postprocessing"
        elif hasattr(sequences, "tolist"):
            event["outputs"] = describe(sequences, prompt)
        else:
            event["termination_status"] = "unavailable_for_this_return_format"
        events.append(event)
        return output

    model.generate = traced
    try:
        yield
    finally:
        model.generate = original
        if init_method is not None:
            model._retrieve_init_tokens = init_method
        if post_method is not None:
            model._postprocess_outputs = post_method
        if limit_method is not None:
            model._set_max_new_tokens_and_length = limit_method


def check_slices(audio, chunks, maximum_samples):
    import numpy as np
    if not chunks or any(len(chunk) == 0 or len(chunk) > maximum_samples for chunk in chunks):
        raise ValueError("Empty or over-limit audio piece")
    if not np.array_equal(np.concatenate(chunks), audio):
        raise ValueError("Audio samples were lost, duplicated, reordered or modified")
    start, records = 0, []
    for index, chunk in enumerate(chunks):
        end = start + len(chunk)
        records.append({"index": index, "start_sample": start, "end_sample_exclusive": end})
        start = end
    return records


@contextmanager
def trace_audio_calls(backend, events):
    """Record existing decode calls without altering chunks or their answers."""
    name = "_decode" if hasattr(backend, "_decode") else "_decode_chunk"
    original = getattr(backend, name, None)
    if original is None:
        yield
        return

    @wraps(original)
    def traced(audio, *args, **kwargs):
        items = audio if name == "_decode" else [audio]
        event = {"input_samples": [len(item) for item in items],
                 "input_seconds": [len(item) / backend.sampling_rate for item in items],
                 "input_array_sha256": [hashlib.sha256(item.tobytes()).hexdigest() for item in items]}
        events.append(event)
        try:
            result = original(audio, *args, **kwargs)
            event["chunk_text"] = result if isinstance(result, list) else [result]
            return result
        except Exception as exc:
            event["error"] = f"{type(exc).__name__}: {exc}"
            raise

    setattr(backend, name, traced)
    try:
        yield
    finally:
        setattr(backend, name, original)


def slicing_backend(profile):
    if profile.inference_library == "transformers":
        from inference.transformers.adapters.speech_seq2seq import TransformersSpeechSeq2SeqBackend
        backend = object.__new__(TransformersSpeechSeq2SeqBackend)
        method = backend._split_audio
    elif profile.inference_library == "omnilingual":
        from inference.omnilingual.backend import OmnilingualBackend
        backend = object.__new__(OmnilingualBackend)
        method = backend._split_audio
    elif profile.adapter == "gemma4_audio":
        from inference.multimodal.adapters.gemma4_audio import Gemma4AudioBackend
        backend = object.__new__(Gemma4AudioBackend)
        method = backend._chunks
    else:
        from inference.multimodal.adapters.common import split_audio
        return lambda audio: split_audio(audio, sampling_rate=16000, profile=profile)
    backend.profile, backend.sampling_rate = profile, 16000
    return method


def ctc_comparison(backend, audio):
    import torch
    from inference.transformers.adapters.ctc import _model_dtype, _move_model_inputs
    encoded = backend.processor(audio, sampling_rate=backend.sampling_rate, return_tensors="pt", padding=True)
    inputs = _move_model_inputs(encoded, device=backend.device, floating_dtype=_model_dtype(backend.model))
    with torch.inference_mode():
        logits = backend.model(**inputs).logits
    mask = encoded.get("attention_mask")
    if mask is not None:
        lengths = mask.sum(-1)
    elif "input_values" in encoded:
        lengths = torch.tensor([len(item) for item in audio], device=backend.device)
    else:
        raise RuntimeError("Feature-based processor exposes no valid input lengths")
    valid = backend.model._get_feat_extract_output_lengths(lengths).tolist()
    decode = backend._decode_with_lm if backend._uses_lm() else backend._decode_greedy
    full = decode(logits)
    trimmed = []
    for index, count in enumerate(valid):
        if count <= 0 or count > logits.shape[1]:
            raise RuntimeError(f"Invalid model-derived output length: {count}")
        trimmed.extend(decode(logits[index:index + 1, :count]))
    individual = [backend._decode([item])[0] for item in audio]
    current_batch = backend._decode(audio)
    return {"batched_full_text": full, "batched_valid_length_text": trimmed,
            "individual_text": individual, "valid_output_frames": valid,
            "current_adapter_batch_text": current_batch,
            "returned_output_frames": int(logits.shape[1]),
            "padding_changes_text": [a != b for a, b in zip(full, trimmed)],
            "individual_vs_trimmed_changes_text": [a != b for a, b in zip(individual, trimmed)],
            "interpretation": "Full-versus-trimmed compares the same forward logits; individual-versus-batch also includes numerical/model batching effects."}


def whisper_comparison(backend, paths):
    class LegacyProcessor:
        def __init__(self, processor):
            self.processor = processor
        def __getattr__(self, name):
            return getattr(self.processor, name)
        def __call__(self, *args, **kwargs):
            # Reproduce the old short-call omission, retaining native long-form masks.
            if kwargs.get("padding") is True:
                kwargs["return_attention_mask"] = False
            return self.processor(*args, **kwargs)
    events, audio_events, results = [], [], {}
    with trace_audio_calls(backend, audio_events), trace_generation(backend, events):
        results["current"] = [row.to_row() for row in backend.transcribe_batch(paths)]
    results["current_generation"] = events
    results["current_audio_calls"] = audio_events
    original = backend.processor
    events, audio_events = [], []
    try:
        backend.processor = LegacyProcessor(original)
        with trace_audio_calls(backend, audio_events), trace_generation(backend, events):
            results["legacy_without_short_masks"] = [row.to_row() for row in backend.transcribe_batch(paths)]
    finally:
        backend.processor = original
    results["legacy_generation"] = events
    results["legacy_audio_calls"] = audio_events
    results["prediction_changed"] = [a["pred_text"] != b["pred_text"] for a, b in zip(results["current"], results["legacy_without_short_masks"])]
    return results


def streaming_comparison(backend, audio, extra_tail_seconds=0):
    import numpy as np
    results = []
    for item in audio:
        fbank = backend._new_fbank()
        fbank.accept_waveform(16000, item.tolist())
        real_frames = int(fbank.num_frames_ready)
        before = backend.decoded_windows
        text = backend._transcribe_audio(item)
        windows = backend.decoded_windows - before
        advanced = windows * backend.chunk_length
        record = {"pred_text": text, "decoded_windows": windows,
                        "real_frames_ready_before_tail": real_frames,
                        "feature_frames_advanced": advanced,
                        "real_frames_beyond_advanced_boundary": max(0, real_frames - advanced),
                        "interpretation": "Coverage diagnostic, not proof that a speech token was lost; the published upstream protocol also lacks a general residual flush."}
        if extra_tail_seconds:
            # A comparison only: the profile, adapter and original WAV stay unchanged.
            padded = np.concatenate((item, np.zeros(round(extra_tail_seconds * 16000), dtype=np.float32)))
            before = backend.decoded_windows
            padded_text = backend._transcribe_audio(padded)
            padded_windows = backend.decoded_windows - before
            record["extra_silence_probe"] = {"extra_tail_seconds": extra_tail_seconds,
                "pred_text": padded_text, "decoded_windows": padded_windows,
                "real_frames_beyond_advanced_boundary": max(0, real_frames - padded_windows * backend.chunk_length),
                "prediction_changed": padded_text != text,
                "adopted_as_runtime_policy": False}
        results.append(record)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["ctc", "whisper", "generation", "streaming", "slicing", "inventory"], required=True)
    parser.add_argument("--profile", action="append", default=[])
    parser.add_argument("--audio-manifest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--dependency-dir", help="Optional isolated local dependency directory")
    parser.add_argument("--streaming-extra-tail-seconds", type=float, default=0, help="Diagnostic silence comparison only; does not change the adapter")
    parser.add_argument("--decode-only-phoneme-tokenizer", action="store_true", help="Local diagnostic only: skip unused text phonemizer initialization")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 <= args.streaming_extra_tail_seconds <= 5:
        parser.error("--streaming-extra-tail-seconds must be between zero and five")
    if args.dependency_dir:
        sys.path.insert(0, str(Path(args.dependency_dir).resolve()))
    from inference.profile import load_profile, resolve_model_path
    import torch
    torch.set_num_threads(4)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"{args.mode}.json"
    if destination.exists():
        raise FileExistsError(f"Use a new diagnostic directory to preserve {destination}")
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "mode": args.mode,
              "device_policy": "existing_backend_default; streaming uses CPU", "cuda_available": torch.cuda.is_available(), "profiles": {},
              "automatic_rerun_order": False, "packages": {}}
    report["diagnostic_script_sha256"] = file_hash(__file__)
    report["implementation_sha256"] = {
        str(path.relative_to(ROOT)): file_hash(path)
        for path in sorted((ROOT / "inference").rglob("*.py"))
        if "models" not in path.relative_to(ROOT).parts
    }
    report["torch_threads"] = torch.get_num_threads()
    report["torch_interop_threads"] = torch.get_num_interop_threads()
    for package in ("torch", "transformers", "numpy", "librosa", "soundfile", "kaldi-native-fbank"):
        try:
            report["packages"][package] = version(package)
        except PackageNotFoundError:
            report["packages"][package] = None
    profile_paths = args.profile or ([str(path) for path in ROOT.glob("inference/*/profiles/*.yaml")] if args.mode in {"inventory", "slicing"} else [])
    if not profile_paths:
        parser.error("--profile is required for model diagnostics")
    paths = []
    audio = None
    if args.mode != "inventory":
        if not args.audio_manifest:
            parser.error("--audio-manifest is required")
        manifest = Path(args.audio_manifest).resolve()
        paths = [str((ROOT / json.loads(line)["audio_filepath"]).resolve()) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()][:args.limit]
        if not paths or len(set(paths)) != len(paths):
            parser.error("Diagnostic manifest must contain unique audio paths")
        report["manifest_sha256"] = file_hash(manifest)
        report["audio_sha256"] = {path: file_hash(path) for path in paths}
    for raw in profile_paths:
        profile_path = Path(raw).resolve()
        profile = load_profile(profile_path)
        entry = {"profile_path": str(profile_path), "profile_sha256": file_hash(profile_path)}
        report["profiles"][profile.inference_setup_id] = entry
        backend = None
        try:
            if args.mode == "inventory":
                model_path = resolve_model_path(profile, require_exists=False) if profile.artifact else None
                entry.update(status="reviewed", model_path=str(model_path) if model_path else None, local_artifact_present=model_path.exists() if model_path else None)
                entry["hardware_policy"] = vars(profile.hardware) if profile.hardware is not None else None
                continue
            from inference.common import load_audio_and_resample
            if audio is None:
                audio = [load_audio_and_resample(path, 16000)[0] for path in paths]
            if profile.audio is not None and args.mode != "slicing":
                splitter = slicing_backend(profile)
                entry["source_slices_at_16khz"] = [
                    check_slices(item, splitter(item), int(profile.audio.maximum_seconds * 16000))
                    for item in audio
                ]
            if args.mode == "slicing":
                if profile.audio is None:
                    entry["status"] = "different_native_procedure"
                    continue
                splitter = slicing_backend(profile)
                maximum = int(profile.audio.maximum_seconds * 16000)
                entry["slices"] = [check_slices(item, splitter(item), maximum) for item in audio]
                for size in (1, maximum - 1, maximum, maximum + 1, 2 * maximum, 2 * maximum + 1):
                    import numpy as np
                    item = np.arange(size, dtype=np.float32)
                    check_slices(item, splitter(item), maximum)
                entry["status"] = "passed"
                continue
            if profile.inference_library == "openrouter":
                raise RuntimeError("Remote provider calls are not part of this local diagnostic")
            if args.mode == "streaming":
                from inference.torch.backend import TorchScriptStreamingTransducerBackend
                backend = TorchScriptStreamingTransducerBackend(profile, resolve_model_path(profile), device="cpu", num_threads=4)
                entry["comparison"] = streaming_comparison(backend, audio, args.streaming_extra_tail_seconds)
            else:
                if profile.inference_library == "transformers":
                    from inference.transformers.factory import create_backend
                elif profile.inference_library == "multimodal":
                    from inference.multimodal.factory import create_backend
                else:
                    raise RuntimeError("This mode requires a Transformers or multimodal adapter")
                if args.decode_only_phoneme_tokenizer:
                    if profile.adapter != "ctc" or profile.output_units != "phoneme":
                        raise RuntimeError("Decode-only tokenizer override requires a phoneme CTC profile")
                    from inference.transformers.adapters.ctc import AutoProcessor
                    original_loader = AutoProcessor.from_pretrained
                    def decode_only_loader(*args, **kwargs):
                        return original_loader(*args, **kwargs, do_phonemize=False)
                    AutoProcessor.from_pretrained = staticmethod(decode_only_loader)
                    try:
                        backend = create_backend(profile, resolve_model_path(profile))
                    finally:
                        AutoProcessor.from_pretrained = original_loader
                    entry["diagnostic_processor_override"] = {"do_phonemize": False, "scope": "unused text-to-phoneme initialization only; audio and token decoding are unchanged", "adopted_as_runtime_policy": False}
                else:
                    backend = create_backend(profile, resolve_model_path(profile))
                if args.mode == "ctc":
                    entry["comparison"] = ctc_comparison(backend, audio)
                elif args.mode == "whisper":
                    entry["comparison"] = whisper_comparison(backend, paths)
                else:
                    events, audio_events = [], []
                    with trace_audio_calls(backend, audio_events), trace_generation(backend, events):
                        entry["transcriptions"] = [row.to_row() for row in backend.transcribe_batch(paths)]
                    entry["generation_events"] = events
                    entry["audio_calls"] = audio_events
            entry["backend_metadata"] = backend.metadata()
            rows = entry.get("transcriptions", [])
            if args.mode == "whisper":
                rows = entry["comparison"]["current"] + entry["comparison"]["legacy_without_short_masks"]
            entry["transcription_error_count"] = sum(bool(row.get("error")) for row in rows)
            entry["status"] = "completed_with_errors" if entry["transcription_error_count"] else "completed"
        except Exception as exc:
            entry.update(status="not_completed", reason=f"{type(exc).__name__}: {exc}")
        finally:
            if backend is not None:
                backend.close()
    for path, before in report.get("audio_sha256", {}).items():
        if file_hash(path) != before:
            raise RuntimeError(f"Source WAV changed: {path}")
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(destination), "statuses": {key: value["status"] for key, value in report["profiles"].items()}}))
    return 1 if any(value["status"] in {"not_completed", "completed_with_errors"} for value in report["profiles"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
