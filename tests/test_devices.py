"""Device handling, tested on a faked CUDA machine.

The laptop has no CUDA, so code that runs only when `torch.cuda.is_available()` is true never ran here.
On 2026-11-27 that hid a server-only failure: PhaseTracker passed the CPU device of the tiny test model
to `torch.cuda.synchronize`, which raises. These tests fake what the server looks like to a CPU test
(CUDA available, model on CPU), and a static check keeps raw torch.cuda device calls in cuekeep.devices.
"""
import re

import pytest

torch = pytest.importorskip("torch")

from cuekeep import devices  # noqa: E402
from cuekeep.eval import PhaseTracker, cuda_peak_memory, wall_timer  # noqa: E402
from cuekeep.tracking import REPO_ROOT  # noqa: E402

PEAK, ALLOC = 123, 7


class FakeCuda:
    """The torch.cuda functions the helpers use. Like the real ones, they reject a non-CUDA device."""

    def __init__(self):
        self.calls = []

    def _call(self, name, device=None):
        if device is not None and not isinstance(device, int) and torch.device(device).type != "cuda":
            raise ValueError(f"Expected a cuda device, but got: {device}")      # torch's own message
        self.calls.append((name, device))

    def synchronize(self, device=None):
        self._call("synchronize", device)

    def reset_peak_memory_stats(self, device=None):
        self._call("reset_peak_memory_stats", device)

    def max_memory_allocated(self, device=None):
        self._call("max_memory_allocated", device)
        return PEAK

    def memory_allocated(self, device=None):
        self._call("memory_allocated", device)
        return ALLOC


@pytest.fixture
def fake_cuda(monkeypatch):
    fake = FakeCuda()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, getattr(fake, name))
    return fake


def test_cuda_device_only_for_cuda_devices(fake_cuda):
    assert devices.cuda_device(torch.device("cpu")) is None
    assert devices.cuda_device("cpu") is None and devices.cuda_device("mps") is None
    assert devices.cuda_device(None) == torch.device("cuda")
    assert devices.cuda_device(0) == torch.device("cuda", 0)
    assert devices.cuda_device("cuda:1") == torch.device("cuda", 1)
    assert devices.best_device() == "cuda"


def test_no_cuda_means_no_cuda_calls(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert all(devices.cuda_device(d) is None for d in (None, 0, "cuda", "cuda:1", "cpu"))
    assert devices.best_device() == "cpu"
    devices.synchronize("cuda")
    devices.reset_peak_memory(None)
    assert devices.peak_memory_bytes("cuda:0") is None and devices.allocated_memory_bytes(None) is None


def test_phase_tracker_with_a_cpu_model_on_a_cuda_machine(fake_cuda):
    t = PhaseTracker(torch.device("cpu")).start()           # the server's tiny-model tests
    t.put("prompt")
    t.put("tok1")
    t.end()
    assert fake_cuda.calls == []
    assert t.prefill_peak is None and t.decode_peak is None and t.start_alloc is None
    assert t.prefill_seconds is not None and 0 <= t.prefill_seconds <= t.seconds


def test_phase_tracker_measures_the_gpu_the_model_is_on(fake_cuda):
    gpu = torch.device("cuda", 0)
    t = PhaseTracker(gpu).start()
    t.put("prompt")
    t.put("tok1")
    t.end()
    assert (t.start_alloc, t.prefill_peak, t.decode_peak) == (ALLOC, PEAK, PEAK)
    assert fake_cuda.calls and all(d == gpu for _, d in fake_cuda.calls)


def test_block_helpers_skip_cuda_for_a_cpu_device(fake_cuda):
    with cuda_peak_memory("cpu") as m, wall_timer("cpu") as w:
        pass
    assert m["peak_bytes"] == 0 and w["seconds"] >= 0 and fake_cuda.calls == []
    with cuda_peak_memory("cuda:0") as m:
        pass
    assert m["peak_bytes"] == PEAK


DEVICE_CALL = re.compile(r"torch\.cuda\.(synchronize|max_memory_allocated|reset_peak_memory_stats|memory_allocated|"
                         r"memory_reserved|max_memory_reserved|reset_max_memory_allocated)\(\s*[^)\s]")


def test_torch_cuda_device_calls_go_through_cuekeep_devices():
    """A device passed straight to these torch.cuda functions crashes when the device is CPU."""
    files = [*(REPO_ROOT / "src").rglob("*.py"), *(REPO_ROOT / "scripts").glob("*.py"),
             *(REPO_ROOT / "experiments").glob("*/run.py")]
    offenders = [f"{f.relative_to(REPO_ROOT)}:{i}" for f in files if f.name != "devices.py"
                 for i, line in enumerate(f.read_text().splitlines(), 1) if DEVICE_CALL.search(line)]
    assert not offenders, f"use cuekeep.devices instead of torch.cuda with a device: {offenders}"


@pytest.mark.integration
def test_tiny_model_on_cpu_generates_on_a_cuda_machine(fake_cuda, tmp_path):
    """The exact server case: CUDA available, the tiny model on CPU, generate() through the adapter."""
    pytest.importorskip("transformers")
    from cuekeep.data.synthetic import load_synthetic
    from cuekeep.models import get_adapter
    from cuekeep.testing.tiny_qwen3vl import build
    try:
        tiny = build(tmp_path / "tiny")
    except Exception as e:
        pytest.skip(f"cannot build the tiny model: {type(e).__name__}: {e}")
    adapter = get_adapter({"family": "qwen3_vl", "id": str(tiny), "dtype": "float32", "device_map": "cpu",
                           "max_new_tokens": 4, "decoding": "greedy"}, "cpu").load()
    s = load_synthetic({"n": 1, "size": (352, 288)})[0]
    g = adapter.generate(adapter.build_inputs(s["image"], s["question"]), seed=0)
    assert g["num_new_tokens"] > 0 and g["prefill_peak_bytes"] is None and g["decode_peak_bytes"] is None
    assert fake_cuda.calls == []
