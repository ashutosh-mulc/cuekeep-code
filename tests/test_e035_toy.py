"""E035's toy must have the truth it claims: right answers, no short cut, and a cut that really hides the image."""

import importlib.util
from pathlib import Path

import pytest
import torch

PATH = Path(__file__).resolve().parents[1] / "experiments/E035-toy-tests-of-sharp-questions/toy.py"
spec = importlib.util.spec_from_file_location("e035_toy", PATH)
toy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(toy)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("w", [8, 4, 2, 1])
def test_chains_follow_the_image(seed, w):
    f, prompt, ans = toy.batch(50, 20, 8, f"chains-{w}", 0, torch.Generator().manual_seed(seed))
    d = 8 // w
    for item in range(50):
        want = []
        for c in range(w):
            x = int(prompt[item, c])
            for _ in range(d):
                x = int(f[item, x])
                want.append(x)
        assert want == ans[item].tolist()
        assert (prompt[item, w:8] == 20).all()  # the question names the starts and nothing else
        assert prompt.shape[1] == 9


@pytest.mark.parametrize("image", ["cycle", "path"])
def test_serial_and_parallel_answers(image):
    for seed in range(5):
        f, prompt, ans = toy.batch(50, 16, 8, "serial", 0, torch.Generator().manual_seed(seed), image=image)
        x = prompt[:, :1]
        for j in range(8):
            x = f.gather(1, x)
            assert torch.equal(x[:, 0], ans[:, j])
        f, prompt, ans = toy.batch(50, 16, 8, "parallel", 0, torch.Generator().manual_seed(seed), image=image)
        assert torch.equal(f.gather(1, prompt[:, :8]), ans)
        assert all(len(set(q.tolist())) == 8 for q in prompt[:, :8])
    if image == "cycle":
        assert all(len(set(r.tolist())) == 16 for r in f)  # each value once, which allows answers by elimination


def test_hidden_cuts_every_generated_token_and_no_other():
    a, b = toy.rule(16, 9, 8, True, "cpu"), toy.rule(16, 9, 8, False, "cpu")
    assert not a[25:, :16].any()
    assert torch.equal(a[:25], b[:25])
    assert torch.equal(a[:, 16:], b[:, 16:])
    assert not b.triu(1).any()


def test_attention_and_fast_path_agree():
    torch.manual_seed(0)
    m = toy.Toy(16, 33)
    f, prompt, ans = toy.batch(4, 16, 8, "serial", 0, torch.Generator().manual_seed(0))
    text = torch.cat([prompt, ans], 1)
    allowed = toy.rule(16, 9, 8, True, "cpu")
    slow, att = m(f, text, allowed, want_attention=True)
    assert torch.allclose(slow, m(f, text, allowed), atol=1e-4)
    assert att[..., 25:, :16].abs().max() == 0
