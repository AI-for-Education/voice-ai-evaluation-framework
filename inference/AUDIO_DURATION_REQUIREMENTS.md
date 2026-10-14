# Audio duration requirements

The [duration register](audio_duration_requirements.yaml) documents the supplied inference profiles. It distinguishes model-author limits, recommendations, derived frontend constraints and project choices, with source links and profile hashes. The audit tools read this register; normal inference uses the existing profiles.

Download the model into its backend's `models/` directory and select the matching profile. Docker provides the dependencies. Use your own audio manifest for the optional checks below; model weights and generated reports remain local.

Direct Whisper calls request attention masks, and CTC decoding excludes padded output frames. These controls keep batch padding separate from real input without imposing a shared duration limit or changing each model's chunking settings.

## Requirements and current choices

“Unknown” means the reviewed official sources do not establish a numeric bound. It does not mean unlimited input. A feature floor means enough samples for the numerical frontend, not enough speech for a useful answer.

| Model or route | Official duration basis | Current handling and decision |
|---|---|---|
| Whisper Large / Large-v2, four profiles | [Transformers](https://huggingface.co/docs/transformers/model_doc/whisper) distinguishes a 30-second short-form window from native long-form transcription. | Use native timestamp-based long-form handling and masks on the short batched route. No external WAV splitting is needed. |
| Paza Whisper, two profiles | [Owner card](https://huggingface.co/microsoft/paza-whisper-large-v3-turbo) calls for segmentation but describes a token limit without a reliable seconds conversion. Whisper supplies the 30-second window. | Thirty-second zero-overlap splitting and direct text joining are project choices. Check masks and very short final chunks before changing them. |
| Sauti | [Owner example](https://huggingface.co/msingiai/sauti-asr) uses a 25-second ASR pipeline. | Keep the owner's pipeline. The pinned framework defaults to about 4.167 seconds of overlap on each side; naive 25-second splicing would change this procedure. |
| BookBot word/phoneme CTC, MMS and XLSR phoneme, five profiles | Owner cards do not publish a fixed inference duration range. Matching checkpoint convolutions give a derived 400-sample / 25-ms frontend floor. | Keep native processors; validate decoded output lengths in mixed batches. Do not invent a one-second minimum or a 30-second maximum. |
| HuBERT English comparator | Published convolution geometry gives the same derived frontend floor; no owner speech-duration range was established. | Check the exact downloaded processor and model before inference. |
| Swahili Wav2Vec2-BERT | [Native feature extractor](https://github.com/huggingface/transformers/blob/main/src/transformers/models/seamless_m4t/feature_extraction_seamless_m4t.py) needs two real analysis frames for finite sample-variance normalization and a valid stride-two pair: 560 samples / 35 ms. This is a derived constraint. | Keep native preparation and check short inputs against the frontend constraint. |
| Native Exp41 NeMo | [Owner card](https://huggingface.co/AI-for-Education/sw-tz-child-egra-fastconformer-ctc-110m) provides no hard whole-file duration range. Frontend padding and training filters must be distinguished. | Keep the packaged frontend and whole-recording inference. Validate extremes on the exact model rather than borrowing a training cutoff. |
| Exp41 ONNX desktop, three profiles | No whole-file duration cap was established for the exact graphs. The desktop wrapper defines feature padding and valid lengths. | Keep the desktop route identified separately. Its duration handling is not proof of equivalence with the native checkpoint or Android frontend. |
| Exp41 Android preparation/app, three profiles | [Pinned deployment frontend](https://github.com/AI-for-Education/nemoasr-android/blob/6cd031267aed45e47347bc05a0eb63eee285f0d8/android/NemoAsrDemo/app/src/main/java/com/example/nemoasrdemo/OnnxAsrEngine.kt) zero-pads nonempty audio shorter than one 25-ms analysis window. | Preserve the deployment procedure; no fixed whole-file cap is declared there. |
| TorchScript Zipformer, two profiles | Owner geometry and the [upstream JIT example](https://github.com/k2-fsa/icefall/blob/3f848bb6d0acc970c9b294a30ca0a04a7c9c78d1/egs/librispeech/ASR/zipformer/jit_pretrained_streaming.py) use streaming windows and a 0.3-second silence tail. | Extra 0.25-second silence blocks until the first complete window are a project adaptation. Compare streaming-window and end-of-input behaviour before changing that padding. |
| Sherpa-ONNX/ORT Zipformer, six profiles | The [framework file example](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.5/python-api-examples/online-decode-files.py) uses a 0.66-second silence tail and `input_finished`. | Keep stateful streaming and end-of-input handling. These feed windows are not separately transcribed audio clips and do not impose a whole-file maximum. |
| Omnilingual CTC / LLM, two profiles | [Owner README](https://github.com/facebookresearch/omnilingual-asr) says shorter than 40 seconds. Pinned non-streaming code rejects values greater than 40, accepting exactly 40. | Our 30-second calls stay below that guard. Thirty seconds, zero overlap and text joining are project choices. Validate tiny final pieces on both models; the Unlimited suite is a different model. |
| Gemma4 E2B / E4B | [Owner card](https://huggingface.co/google/gemma-4-E2B-it) documents a 30-second audio maximum. | Keep each call within that limit and preserve all original speech. Zero overlap and text joining are our choices. Check tiny final pieces before adopting a different splitting rule. |
| Paza Phi4 | [Owner card](https://huggingface.co/microsoft/paza-Phi-4-multimodal-instruct) suggests at most 40 seconds for satisfactory performance. Its custom frontend needs a complete 25-ms analysis window. | Keep 40-second calls. Check the 64-token output cap separately; it is not an input duration limit. |
| Qwen2.5 Omni | [Published processor configuration](https://huggingface.co/Qwen/Qwen2.5-Omni-7B/blob/ae9e1690543ffd5c0221dc27f79834d0294cba00/preprocessor_config.json) has a 300-second padding window. It does not establish a 30-second model maximum. | Thirty-second calls are a project memory-bounding choice. Check the profile's hardware requirements before running it. |
| Five OpenRouter Gemini profiles | Exact gateway duration bounds are unconfirmed. Direct Gemini's documented allowance does not certify these provider routes. | Keep original WAV requests while confirming exact endpoint limits. Do not pad or split based on a borrowed API allowance. |
| OpenRouter Inkling Small | Audio capability is documented; this route's numeric duration bounds are unconfirmed. | Preserve original WAVs and confirm the Small endpoint's constraints. |
| OpenRouter MiMo-v2.5 | Exact audio-chat duration bounds are unconfirmed. MiMo-ASR and TTS are different endpoints. | Preserve original WAVs; do not import another MiMo model's requirements. |
| OpenRouter MAI-Transcribe-2 | [Direct Azure REST](https://learn.microsoft.com/en-us/rest/api/speechtotext/transcriptions/transcribe?view=rest-speechtotext-2025-10-15) requires less than two hours and 250 MB; exact gateway restrictions remain unconfirmed. | Confirm the provider route and upload constraints before treating the direct API's allowance as applicable. |
| OpenRouter Chirp-3 | [Direct Google STT](https://docs.cloud.google.com/speech-to-text/docs/quotas) limits depend on the method: synchronous one minute, streaming five minutes, batch eight hours. | Confirm the gateway's upstream method before applying a duration limit. |
| OpenRouter Fish Transcribe-1 | The configured transcription slug is documented; its numeric duration bounds are unconfirmed. | Preserve original WAVs. Voice-cloning reference-audio requirements do not establish transcription requirements. |

The YAML lists the exact source for every remote slug. OpenRouter's documented 60-second upstream **processing timeout** is not a 60-second **recording limit**. Upload size, input duration, processing time and output-token limits remain separate constraints. [OpenRouter STT documentation](https://openrouter.ai/docs/guides/overview/multimodal/stt).

## Checks before changing duration handling

Native padding normally adds silence or feature filler. Chunking divides one original recording. Repeating speech or joining different recordings changes what the model hears and the evaluation task. No reviewed official source establishes either as a default requirement for these profiles.

If a short segment was cut before the speech finished, adding silence cannot restore the missing speech. Check the source segment and its reference alignment before treating that case as a model duration requirement.

Fixed-duration splitting can produce a very short final piece. Inspect its handling without discarding source speech. Sauti's overlapping pipeline requires its own window calculation.

Inspect tiny pieces and real end-of-speech handling with the model's native processor before deciding whether a correction or rerun is needed. If a different split is required, keeping every call under the documented maximum is supported; the exact boundary placement or overlap is still a project decision that needs validation. Do not discard a final piece or silently truncate the parent recording. Choose changed settings on independent development audio, then freeze the procedure.

When physical altered WAVs are necessary, create separate per-model copies and a manifest recording the parent hash, exact source sample boundaries, chunk order, silence padding, sample rate, output hash, implementation version and text assembly rule. Evaluate the assembled answer against the original recording's reference. The required fields are listed in the YAML. Native in-memory handling can log the same information without creating duplicate WAV files.

## Reproduce the scope

Run `python tools/audit_audio_durations.py` to validate complete profile coverage and detect stale profile hashes. To inspect the corpus and produce a separately named corrected manifest:

```powershell
$manifest = "path/to/your/manifest.jsonl"
python tools/audit_audio_durations.py --manifest "$manifest" --output-dir tmp/model_configurations/duration_scope
```

Focused tests cover WAV-based duration measurement, preservation of original audio/reference fields, exact chunk boundaries, short final pieces and the distinction between a single-call window and a whole-file failure. The scope performs no model inference or remote transcription.

## Reproduce targeted diagnostics

`tools/diagnose_model_configurations.py` uses existing adapters and profiles. It records profile/code hashes, package versions, source WAV hashes, original sample boundaries, individual chunk answers where exposed by the adapter, masks and generation termination. Existing report files are never overwritten. `slicing` bypasses weight loading; other modes execute the selected local model. Choose a small independent development manifest when evaluating a new preparation policy.

```powershell
# Inspect supplied profiles and the models available on your machine, without loading weights.
python tools/diagnose_model_configurations.py --mode inventory --output-dir tmp/model_configurations/inventory-new

# Existing sequential splitters: exact coverage and boundary checks, no model inference.
python tools/diagnose_model_configurations.py --mode slicing --audio-manifest "$manifest" --limit 75 --output-dir tmp/model_configurations/slicing-new

# Same CTC logits decoded with and without padded tails; also individual vs batch.
python tools/diagnose_model_configurations.py --mode ctc --profile inference/transformers/profiles/mms-1b-all-swh.yaml --audio-manifest "$manifest" --output-dir tmp/model_configurations/mms-new

# Paza: current masks versus the previous omission, including internal chunk calls.
python tools/diagnose_model_configurations.py --mode whisper --profile inference/transformers/profiles/paza-whisper-large-v3-turbo-sw.yaml --audio-manifest "$manifest" --output-dir tmp/model_configurations/paza-new

# Streaming: optional silence probe only; the production padding policy stays unchanged.
python tools/diagnose_model_configurations.py --mode streaming --profile inference/torch/profiles/zipformer-streaming-robust-sw-v4-torchscript.yaml --audio-manifest "$manifest" --dependency-dir tmp/model_configurations/audio_audit_deps --streaming-extra-tail-seconds 0.36 --output-dir tmp/model_configurations/streaming-new
```

For a decode-only phoneme diagnostic, `--decode-only-phoneme-tokenizer` skips unused text-to-phoneme initialization and records the override. Use the configured Docker environment for production comparisons.

Phi's generation diagnostic should use its existing pinned service in Docker with CUDA, from Bash at the repository root:

```bash
docker compose run --rm --entrypoint "" phi4-multimodal-asr python3 tools/diagnose_model_configurations.py --mode generation --profile inference/multimodal/profiles/paza-phi4-multimodal-sw.yaml --audio-manifest "path/to/your/manifest.jsonl" --output-dir tmp/model_configurations/phi-new
```

Gemma E2B uses the same command with service `multimodal-asr` and its own profile. E4B/Qwen must still satisfy their existing memory gates. Omnilingual recognition checks should use `run_omnilingual_inference.sh` with a small development manifest in its existing fairseq2 image; the generic generation tracer does not inspect that framework's generator. Do not replace the specialist dependencies with the CPU diagnostic environment.

Keep diagnostic outputs under ignored `tmp/` or `input_output_data/output/` directories. They can contain audio paths, model availability and predictions. Use a new output directory for each diagnostic; preserve previous results when comparing configurations.
