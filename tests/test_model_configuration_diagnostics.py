"""Duration preservation and generation-stop evidence, without loading weights."""
from pathlib import Path

import numpy as np
import pytest

from inference.profile import load_profile
from tools.diagnose_model_configurations import check_slices, generation_termination, slicing_backend, trace_generation

ROOT = Path(__file__).resolve().parents[1]
CHUNKED_PROFILES = [
    "transformers/paza-whisper-large-v3-turbo-sw",
    "transformers/paza-whisper-large-v3-turbo-sw-beam5",
    "multimodal/gemma-4-E2B-sw",
    "multimodal/gemma-4-E4B-sw",
    "multimodal/paza-phi4-multimodal-sw",
    "multimodal/qwen2.5-omni-7b-sw-text",
    "omnilingual/omniasr-ctc-3b-v2-swh",
    "omnilingual/omniasr-llm-3b-v2-swh-latn",
]


@pytest.mark.parametrize("setup", CHUNKED_PROFILES)
@pytest.mark.parametrize("boundary", ["tiny", "before", "exact", "one_sample_after", "two_exact", "tiny_last_piece"])
def test_actual_adapter_slicing_preserves_every_sample(setup, boundary):
    library, name = setup.split("/")
    profile = load_profile(ROOT / f"inference/{library}/profiles/{name}.yaml")
    maximum = int(profile.audio.maximum_seconds * 16000)
    sizes = {"tiny": 1, "before": maximum - 1, "exact": maximum,
             "one_sample_after": maximum + 1, "two_exact": maximum * 2,
             "tiny_last_piece": maximum + 440}
    audio = np.arange(sizes[boundary], dtype=np.float32)
    before = audio.copy()
    chunks = slicing_backend(profile)(audio)
    records = check_slices(audio, chunks, maximum)
    assert records[0]["start_sample"] == 0
    assert records[-1]["end_sample_exclusive"] == len(audio)
    assert np.array_equal(audio, before)
    if boundary == "one_sample_after":
        assert len(chunks[-1]) == 1
    if boundary == "tiny_last_piece":
        assert len(chunks[-1]) == 440


def test_slicing_diagnostic_rejects_loss_duplicates_and_empty_pieces():
    audio = np.arange(10)
    for chunks in ([audio[:9]], [audio, audio[:1]], [audio, audio[:0]], [audio[::-1]]):
        with pytest.raises(ValueError):
            check_slices(audio, chunks, 10)


def test_eos_at_cap_is_a_natural_stop_and_padding_is_not_generated_speech():
    result = generation_termination([9, 10, 11, 2, 2, 2], prompt_length=1, eos_ids=[2], max_new_tokens=3)
    assert result["generated_tokens_until_eos"] == 3
    assert result["returned_response_tokens"] == 5
    assert result["output_cap_reached"] is True
    assert result["stop_reason"] == "eos"
    assert result["speech_truncation_demonstrated"] is False


def test_output_cap_without_eos_is_a_candidate_not_proven_truncation():
    result = generation_termination([9, 10, 11, 12], prompt_length=1, eos_ids=[2], max_new_tokens=3, max_length=100)
    assert result["configured_output_cap_tokens"] == 3
    assert result["stop_reason"] == "token_limit_without_eos"
    assert result["speech_truncation_demonstrated"] is False
    unknown = generation_termination([9, 10], prompt_length=1, eos_ids=[2])
    assert unknown["stop_reason"] == "unknown"


def test_total_length_cap_accounts_for_the_prompt():
    result = generation_termination([9, 9, 10, 11], prompt_length=2, eos_ids=[2], max_length=4)
    assert result["configured_output_cap_tokens"] == 2
    assert result["stop_reason"] == "token_limit_without_eos"


def test_ctc_greedy_excludes_tokens_from_padded_frames():
    import torch
    from itertools import groupby
    from types import SimpleNamespace
    from inference.transformers.adapters.ctc import TransformersCTCBackend
    backend = object.__new__(TransformersCTCBackend)
    backend.profile = load_profile(ROOT / "inference/transformers/profiles/mms-1b-all-swh.yaml")
    backend.device = torch.device("cpu")
    backend.sampling_rate = 16000
    ids = torch.tensor([[1, 0, 1, 0, 1], [1, 0, 1, 0, 0]])
    logits = torch.nn.functional.one_hot(ids, num_classes=2).float()
    class Model:
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=logits)
        def _get_feat_extract_output_lengths(self, length):
            return length
    class Processor:
        def __call__(self, audio, **kwargs):
            return {"input_values": torch.zeros(2, 5)}
        def batch_decode(self, rows):
            return ["".join("a" for token, _ in groupby(row.tolist()) if token == 1) for row in rows]
    backend.model, backend.processor = Model(), Processor()
    assert backend._decode_greedy(logits) == ["aaa", "aa"]
    assert backend._decode([np.ones(3), np.ones(5)]) == ["aa", "aa"]


def test_feature_ctc_lengths_use_processor_frames_instead_of_waveform_samples():
    import torch
    from types import SimpleNamespace
    from inference.transformers.adapters.ctc import TransformersCTCBackend
    backend = object.__new__(TransformersCTCBackend)
    backend.model = SimpleNamespace(_get_feat_extract_output_lengths=lambda length: length // 2)
    encoded = {"input_features": torch.zeros(2, 5, 4), "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])}
    assert backend._valid_output_lengths(encoded, [np.zeros(16000), np.zeros(32000)], torch.zeros(2, 2, 4)) == [1, 2]
    with pytest.raises(RuntimeError, match="valid input lengths"):
        backend._valid_output_lengths({"input_features": encoded["input_features"]}, [], torch.zeros(2, 2, 4))


def test_lm_decoder_receives_each_items_valid_logits():
    import torch
    from types import SimpleNamespace
    from inference.transformers.adapters.ctc import TransformersCTCBackend
    backend = object.__new__(TransformersCTCBackend)
    backend.profile = load_profile(ROOT / "inference/transformers/profiles/bookbot-orthographic-ctc-5gram.yaml")
    backend._decoder_pool = None
    observed = []
    def decode(rows, **kwargs):
        observed.extend(len(row) for row in rows)
        return SimpleNamespace(text=["first", "second"])
    backend.processor = SimpleNamespace(batch_decode=decode)
    assert backend._decode_with_lm(torch.zeros(2, 5, 4), [3, 5]) == ["first", "second"]
    assert observed == [3, 5]


def test_generation_trace_observes_eos_before_whisper_removes_it():
    import torch
    from types import SimpleNamespace
    class Model:
        config = SimpleNamespace(is_encoder_decoder=True)
        generation_config = SimpleNamespace(eos_token_id=2, max_new_tokens=3, max_length=100)
        def _retrieve_init_tokens(self):
            return [9]
        def _postprocess_outputs(self, seek_outputs, decoder_input_ids):
            return seek_outputs[:, 1:-1]
        def generate(self, **kwargs):
            prompt = self._retrieve_init_tokens()
            self.generation_config.max_new_tokens = None
            return self._postprocess_outputs(torch.tensor([[9, 10, 11, 2]]), torch.tensor([prompt]))
    model = Model()
    original = model.generate
    events = []
    with trace_generation(SimpleNamespace(model=model), events):
        result = model.generate()
    assert result.tolist() == [[10, 11]]
    assert model.generate == original
    observed = events[0]["outputs"][0]
    assert observed["eos_observed"] is True
    assert observed["stop_reason"] == "eos"
    assert observed["configured_output_cap_tokens"] == 3


def test_generation_trace_uses_whispers_resolved_internal_limit():
    import torch
    from types import SimpleNamespace
    class Model:
        config = SimpleNamespace(is_encoder_decoder=True)
        generation_config = SimpleNamespace(eos_token_id=2, max_new_tokens=None, max_length=225)
        def _set_max_new_tokens_and_length(self, config, decoder_input_ids, generation_config):
            pass
        def _postprocess_outputs(self, seek_outputs, decoder_input_ids):
            return seek_outputs[:, 1:-1]
        def generate(self, **kwargs):
            prompt = torch.tensor([[9]])
            resolved = SimpleNamespace(eos_token_id=2, max_new_tokens=128, max_length=225)
            self._set_max_new_tokens_and_length(self.config, prompt, resolved)
            return self._postprocess_outputs(torch.tensor([[9, 10, 2]]), prompt)
    model, events = Model(), []
    original = model._set_max_new_tokens_and_length
    with trace_generation(SimpleNamespace(model=model), events):
        model.generate()
    assert events[0]["outputs"][0]["configured_output_cap_tokens"] == 128
    assert model._set_max_new_tokens_and_length == original
