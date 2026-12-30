import torch

from backend.app.providers.separation.tiger import TIGERDNRProvider


class FakeTIGER:
    dialog = object()
    effect = object()
    music = object()

    def __init__(self):
        self.calls = []

    def wav_chunk_inference(self, network, mixture, **kwargs):
        self.calls.append(kwargs)
        result = torch.zeros((3, 2, mixture.shape[-1]))
        result[0].fill_(10)
        result[1].fill_(20)
        result[2].fill_(30)
        return result


def test_provider_uses_native_chunk_inference_and_correct_stems(monkeypatch):
    provider = TIGERDNRProvider()
    model = FakeTIGER()
    monkeypatch.setattr(provider, "load_model", lambda: model)

    mixture = torch.zeros((1, 2, 44100))
    outputs = provider.separate_tensor(mixture)

    assert set(outputs) == {"dialogue", "effects", "music"}
    assert torch.all(outputs["dialogue"] == 30)
    assert torch.all(outputs["effects"] == 20)
    assert torch.all(outputs["music"] == 10)
    assert len(model.calls) == 3

    for call in model.calls:
        assert call == {
            "target_length": 6.0,
            "hop_length": 3.0,
            "batch_size": 1,
            "n_tracks": 3,
        }
