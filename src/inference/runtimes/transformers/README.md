# Transformers inference

Runs local CTC and speech-sequence-to-sequence checkpoints through Transformers
and PyTorch. Profiles select the adapter and decoding policy; inference is
offline and writes the shared `transcriptions.jsonl` and `run_metadata.json`.
BookBot Zipformer uses the separate [Sherpa-ONNX runtime](../sherpa_onnx/README.md).

## Prepare and run

Download a complete snapshot into
`input_output_data/inference_models/transformers/models/<profile-artifact>/`.
The directory name must match the profile's `artifact` value. Run commands from
the repository root and replace `<audio-manifest>` with your prepared manifest
under `input_output_data/`. For example:

```bash
hf download microsoft/paza-whisper-large-v3-turbo \
  --local-dir input_output_data/inference_models/transformers/models/paza-whisper-large-v3-turbo

./scripts/B_infer/run_transformers_inference.sh \
  --inference_profile src/inference/runtimes/transformers/profiles/paza-whisper-large-v3-turbo-sw.yaml \
  --audio_manifest "<audio-manifest>"
```

MMS requires the full snapshot, including its `swh` adapter and vocabulary;
do not filter its download. Authentication and licence acceptance happen during
preparation. The Docker launcher mounts models read-only at `/models`.

Reuse the ordered segment manifest for comparisons. For a short check, supply a
small manifest and add `--smoke_test` to separate its output; the flag does not
limit inputs. `--root_audio_dir` supports ad hoc WAV discovery.
Results use `input_output_data/output/01_infer/transcripts/<setup-id>_<timestamp>/`, or
`input_output_data/output/90_checks/smoke_tests/01_infer/transcripts/` for smoke tests.

## Decoding and input policies

- CTC profiles use native processors and greedy decoding unless a profile
  explicitly selects the packaged KenLM decoder. Padded output frames are
  excluded using model/processor length calculations, including language adapters.
- BookBot's 5-gram profile fixes beam width 100 and one-best output to the
  installed decoder defaults, with one persistent worker as a project choice.
  Packaged `alpha`, `beta`, unknown-word offset and boundary settings stay fixed.
  Never use evaluation references, passages or vocabulary as decoder hotwords.
- OpenAI Whisper uses short-form decoding through 30 seconds and native
  timestamp-based long-form decoding above it. Attention masks are supplied;
  `do_sample=false` is explicit. Direct decoded text is preserved.
- Paza's owner requires segmentation but provides a token limit without a
  seconds conversion. Both Paza profiles use project-selected 30-second,
  zero-overlap chunks, timestamps disabled, joined in source order into one
  result per original file. Packaged empty suppression-token lists are retained.
- Sauti uses the owner's ASR pipeline with `chunk_length_s=25`, packaged
  generation settings and one audio file per call. Runner `--batch_size` groups
  files but does not batch this pipeline. It uses float16 on CUDA and float32 on CPU.
- MMS selects its `swh` adapter. The XLSR eSpeak phoneme comparator's `sw`
  language label is evaluation metadata, not language conditioning or an LM.

Whisper Large and v2 pair greedy (`num_beams: 1`) with deterministic Beam-5
profiles. Paza Beam-5 additionally fixes the owner's `early_stopping: true` and
`length_penalty: 0.8`. Every decoder variant has a separate setup ID. MMS and
W2V-BERT remain greedy-only until a compatible decoder vocabulary and LM exist.

CUDA is selected when available; half-precision settings fall back to float32
on CPU. Effective input, generation, device/dtype and LM settings are recorded
in run metadata. Phoneme outputs require phoneme-aware evaluation.

Profile `parameter_evidence` cites owner documentation, pinned artifacts or
the project choices above. Relevant sources are the
[Whisper CLI](https://github.com/openai/whisper/blob/main/whisper/transcribe.py),
[Transformers generation API](https://huggingface.co/docs/transformers/main_classes/text_generation),
[Paza model card](https://huggingface.co/microsoft/paza-whisper-large-v3-turbo)
and [Sauti model card](https://huggingface.co/msingiai/sauti-asr).

## Profiles

| Profile | Source checkpoint | Notes |
| --- | --- | --- |
| `bookbot-orthographic-ctc.yaml` | `bookbot/wav2vec2-xls-r-300m-swahili-cv-fleurs-alffa-word-lm` | Orthographic; explicit plain processor preserves greedy no-KenLM behaviour. |
| `bookbot-orthographic-ctc-5gram.yaml` | `bookbot/wav2vec2-xls-r-300m-swahili-cv-fleurs-alffa-word-lm` | Orthographic; packaged 5-gram KenLM beam search. Explicit beam width 100 and one-best output match the installed decoder defaults; one persistent worker is the deterministic project execution choice. Requires `pyctcdecode==0.5.0` and `kenlm==0.3.0` from the current Dockerfile. |
| `bookbot-phoneme-ctc.yaml` | `bookbot/wav2vec2-xls-r-300m-swahili-cv-fleurs-alffa-alphabets-phonemes-bookbot` | Phoneme output; do not score directly as orthographic WER. |
| `mms-1b-all-swh.yaml` | `facebook/mms-1b-all` | Selects and loads the `swh` language adapter. |
| `w2v-bert-2.0-swahili-asr.yaml` | `badrex/w2v-bert-2.0-swahili-asr` | Automatic Wav2Vec2-BERT processor. |
| `paza-whisper-large-v3-turbo-sw.yaml` | `microsoft/paza-whisper-large-v3-turbo` | Greedy (`num_beams: 1`); project 30-second sequential chunks follow the owner's segmentation guidance. The token limit does not define a seconds conversion. |
| `sauti-asr-sw.yaml` | `msingiai/sauti-asr` | Owner-card Transformers ASR pipeline with 25-second chunking and packaged Swahili/transcribe generation settings. |
| `paza-whisper-large-v3-turbo-sw-beam5.yaml` | `microsoft/paza-whisper-large-v3-turbo` | Beam-5 decoder with the same project-scoped sequential chunking policy. |
| `whisper-large-sw.yaml` | `openai/whisper-large` | Greedy (`num_beams: 1`); deterministic short form through 30 seconds and native timestamp-based long form above 30 seconds. |
| `whisper-large-sw-beam5.yaml` | `openai/whisper-large` | Beam-5 comparison; same input/output and long-form routing. |
| `whisper-large-v2-sw.yaml` | `openai/whisper-large-v2` | Greedy (`num_beams: 1`); deterministic short form through 30 seconds and native timestamp-based long form above 30 seconds. |
| `whisper-large-v2-sw-beam5.yaml` | `openai/whisper-large-v2` | Beam-5 comparison; same input/output and long-form routing. |
| `hubert-large-ls960-ft-en.yaml` | `facebook/hubert-large-ls960-ft` | English-only profile. |
| `xls-r-53-espeak-phoneme-comparator.yaml` | `facebook/wav2vec2-xlsr-53-espeak-cv-ft` | Fixed phoneme-vocabulary comparator; Swahili labels the evaluation target only, with no external language-model decoder. |

See the [duration register](../../evidence/audio_duration_requirements.yaml)
and [duration requirements](../../evidence/AUDIO_DURATION_REQUIREMENTS.md).
