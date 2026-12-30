import importlib.util
import json
import sys
import threading
import types
from pathlib import Path

import torch
from safetensors.torch import load_file

from backend.app.core.config import PROJECT_ROOT


TIGER_ROOT = PROJECT_ROOT / "models" / "separation" / "tiger_dnr"
TIGER_SOURCE = TIGER_ROOT / "source"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load TIGER module: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module

    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise

    return module


def _prepare_tiger_packages():
    root_name = "_voxdub_tiger_runtime"
    models_name = f"{root_name}.models"
    layers_name = f"{root_name}.layers"

    for name in (root_name, models_name, layers_name):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = []
            sys.modules[name] = package

    layers = sys.modules[layers_name]

    if not hasattr(layers, "activations"):
        layers.activations = _load_module(
            f"{layers_name}.activations",
            TIGER_SOURCE / "layers" / "activations.py",
        )

    if not hasattr(layers, "normalizations"):
        layers.normalizations = _load_module(
            f"{layers_name}.normalizations",
            TIGER_SOURCE / "layers" / "normalizations.py",
        )

    base_name = f"{models_name}.base_model"

    if base_name not in sys.modules:
        base = types.ModuleType(base_name)

        class BaseModel(torch.nn.Module):
            def __init__(self, sample_rate, in_chan=1):
                super().__init__()

        base.BaseModel = BaseModel
        sys.modules[base_name] = base


class TIGERDNRProvider:
    """CPU provider for TIGER dialogue, effects and music separation."""

    def __init__(self):
        self.model = None
        self._load_lock = threading.Lock()

    def load_model(self):
        if self.model is not None:
            return self.model

        with self._load_lock:
            if self.model is not None:
                return self.model

            config_path = TIGER_ROOT / "config.json"
            checkpoint_path = TIGER_ROOT / "model.safetensors"
            model_path = TIGER_SOURCE / "models" / "tiger_dnr.py"

            required_files = (
                config_path,
                checkpoint_path,
                model_path,
                TIGER_SOURCE / "layers" / "activations.py",
                TIGER_SOURCE / "layers" / "normalizations.py",
            )

            missing = [str(path) for path in required_files if not path.is_file()]

            if missing:
                raise FileNotFoundError(
                    "TIGER files missing: " + ", ".join(missing)
                )

            # Avoid CPU thread oversubscription on Android/Termux.
            torch.set_num_threads(max(1, min(torch.get_num_threads(), 2)))

            config = json.loads(config_path.read_text(encoding="utf-8"))

            _prepare_tiger_packages()

            module = _load_module(
                "_voxdub_tiger_runtime.models.tiger_dnr",
                model_path,
            )

            model = module.TIGERDNR(**config)
            state = load_file(str(checkpoint_path), device="cpu")

            result = model.load_state_dict(state, strict=True)

            if result.missing_keys or result.unexpected_keys:
                raise RuntimeError(
                    "TIGER checkpoint does not match model architecture"
                )

            model.to(device="cpu", dtype=torch.float32)
            model.eval()

            self.model = model
            del state

            return self.model

    def separate_tensor(self, mixture):
        """Separate a 44.1 kHz stereo tensor into dialogue, effects and music.

        Input:  [1, 2, samples]
        Output: dictionary of [1, 2, samples] float32 CPU tensors.
        """
        if not isinstance(mixture, torch.Tensor):
            raise TypeError("mixture must be a torch.Tensor")

        if mixture.ndim != 3 or mixture.shape[0] != 1 or mixture.shape[1] != 2:
            raise ValueError("TIGER requires stereo input shaped [1, 2, samples]")

        if mixture.shape[-1] == 0:
            raise ValueError("TIGER input audio is empty")

        mixture = mixture.to(device="cpu", dtype=torch.float32)

        if not torch.isfinite(mixture).all():
            raise ValueError("TIGER input contains non-finite samples")

        model = self.load_model()

        networks = {
            "dialogue": (model.dialog, 2),
            "effects": (model.effect, 1),
            "music": (model.music, 0),
        }

        outputs = {}

        # Reuse TIGER's native overlap-add chunk inference.
        # It handles padding, overlapping windows and output blending.
        with torch.inference_mode():
            for name, (network, source_index) in networks.items():
                print(f"TIGER {name}: native chunk inference started", flush=True)

                separated = model.wav_chunk_inference(
                    network,
                    mixture,
                    target_length=6.0,
                    hop_length=3.0,
                    batch_size=1,
                    n_tracks=3,
                )

                if separated.ndim != 3 or separated.shape[0] != 3:
                    raise RuntimeError(
                        f"TIGER {name} returned unexpected shape "
                        f"{tuple(separated.shape)}"
                    )

                selected = separated[source_index].unsqueeze(0)

                if selected.shape != mixture.shape:
                    raise RuntimeError(
                        f"TIGER {name} output shape {tuple(selected.shape)} "
                        f"does not match input {tuple(mixture.shape)}"
                    )

                if not torch.isfinite(selected).all():
                    raise RuntimeError(
                        f"TIGER {name} produced non-finite samples"
                    )

                outputs[name] = selected.contiguous()
                print(f"TIGER {name}: completed", flush=True)

                del separated, selected

        return outputs
