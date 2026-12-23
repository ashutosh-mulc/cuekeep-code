"""The masking hook of G11 to G13 on an accelerator in bf16, the server's dtype: CUDA on the server, MPS on a Mac.

The kernels that SDPA picks on a GPU (flash or memory efficient, with GQA packing for decoding one token)
differ from the CPU's, so the checks of exactness and against a reference in
tests/test_conditions_tiny_model.py are repeated here. Tolerances: bit exact where nothing is masked. Elsewhere,
no further from a float64 reference (float32 on MPS) than the unmasked bf16 kernel itself is.

    pytest -q -m gpu"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

pytestmark = pytest.mark.gpu
DEVICES = [d for d, ok in (("cuda", torch.cuda.is_available()),
                           ("mps", getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())) if ok]
if not DEVICES:
    pytest.skip("no CUDA or MPS device", allow_module_level=True)


@pytest.fixture(scope="module", params=DEVICES)
def setup(request, tmp_path_factory):
    from cuekeep.data.synthetic import load_synthetic
    from cuekeep.models import get_adapter
    from cuekeep.testing.tiny_qwen3vl import build
    try:
        d = build(tmp_path_factory.mktemp(f"tiny_{request.param}"))
    except Exception as e:
        pytest.skip(f"cannot build the tiny model: {type(e).__name__}: {e}")
    dev = request.param if request.param != "cuda" else "cuda:0"
    ad = get_adapter({"family": "qwen3_vl", "id": str(d), "dtype": "bfloat16", "device_map": dev,
                      "max_new_tokens": 12, "decoding": "greedy"}, dev).load()
    s = load_synthetic({"n": 1, "size": (352, 288)})[0]
    inp = ad.build_inputs(s["image"], s["question"])
    (sp,) = ad.visual_spans(inp)
    return ad, inp, sp, int(inp["input_ids"].shape[1])


def _gen(ad, inp, hook=None):
    from contextlib import nullcontext
    with torch.inference_mode(), (hook or nullcontext()):
        out = ad.model.generate(**inp, max_new_tokens=12, do_sample=False, temperature=None, top_p=None, top_k=None,
                                return_dict_in_generate=True, output_logits=True)
    return out.sequences[0, inp["input_ids"].shape[1]:].cpu(), torch.stack(out.logits)[:, 0].float().cpu()


def test_bf16_hook_exact_where_nothing_is_hidden(setup):
    from cuekeep.conditions import FastV, RegionMask, VisualKeyMasking
    ad, inp, sp, P = setup
    bt, bl = _gen(ad, inp)
    bt2, bl2 = _gen(ad, inp)
    if not (torch.equal(bt, bt2) and torch.equal(bl, bl2)):
        pytest.skip("generation is not bitwise repeatable on this device; exactness cannot be tested (report it)")
    for pol in (None, FastV((sp.start, sp.end), P, 1.0), RegionMask((sp.start, sp.end), P, range(sp.start, sp.end), 3)):
        t, l = _gen(ad, inp, VisualKeyMasking(ad.model, pol))
        n = 3 if isinstance(pol, RegionMask) else len(bl)                 # the region mask starts at step 3
        assert torch.equal(l[:n], bl[:n])
        if pol is None or isinstance(pol, FastV):
            assert torch.equal(t, bt)


def _ref(q, k, v, scale, hidden_rows):
    """float64 attention (float32 on MPS) with a causal mask. hidden_rows is bool [n, L], the extra keys to hide."""
    dt = torch.float64 if q.device.type != "mps" else torch.float32
    q, k, v = q[0].to(dt), k[0].to(dt), v[0].to(dt)
    H, n, _ = q.shape
    kvh, L, _ = k.shape
    kk, vv = k.repeat_interleave(H // kvh, 0), v.repeat_interleave(H // kvh, 0)
    qpos = torch.arange(L - n, L, device=q.device)
    blocked = (torch.arange(L, device=q.device)[None, :] > qpos[:, None]) | hidden_rows.to(q.device)
    att = torch.softmax((scale * q @ kk.transpose(-1, -2)).masked_fill(blocked[None], float("-inf")), -1)
    return (att @ vv).transpose(0, 1).float().cpu()                              # [n, H, d]


def test_bf16_masked_rows_match_float64_on_one_call(setup):
    """One attention call of a real layer, with bf16 inputs on the device. Masked rows are compared with a float64
    reference on the same inputs. The tolerance is 4 times the unmasked kernel's own error on those rows. The test
    goes call by call because the bf16 error swamps the comparison through the layers of a random tiny model."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward as base
    from cuekeep.analysis.capture import _text_attention_modules
    from cuekeep.conditions import RegionMask, VisualKeyMasking
    ad, inp, sp, P = setup
    mod = _text_attention_modules(ad.model)[2]
    tc = ad.model.config.text_config
    H, kvh, d = tc.num_attention_heads, tc.num_key_value_heads, mod.head_dim
    dev = next(ad.model.parameters()).device
    g = torch.Generator().manual_seed(0)
    L, Pp, region = 64, 50, list(range(10, 20))
    q = torch.randn(1, H, L, d, generator=g).to(dev, torch.bfloat16)
    k = torch.randn(1, kvh, L, d, generator=g).to(dev, torch.bfloat16)
    v = torch.randn(1, kvh, L, d, generator=g).to(dev, torch.bfloat16)
    k[:, :, region] += 2 * q[0, :kvh, -1:].mean(1, keepdim=True)              # the region matters to late rows

    def rel(a, b):
        return float((a - b).abs().max() / b.abs().max())

    for n in (L, 1):                                                          # prefill-shaped and decode-shaped calls
        qq = q[:, :, L - n:]
        hook = VisualKeyMasking(ad.model, RegionMask((8, 40), Pp, region, from_step=2))   # rows >= 51
        got = hook._forward(base, mod, qq, k, v, None, scaling=mod.scaling, dropout=0.0)[0][0].float().cpu()
        plain = base(mod, qq, k, v, None, scaling=mod.scaling, dropout=0.0)[0][0].float().cpu()
        rows = torch.arange(L - n, L)
        hid = torch.zeros(n, L, dtype=torch.bool)
        hid[(rows >= Pp + 1).nonzero().flatten()[:, None], torch.tensor(region)[None]] = True
        m = rows >= Pp + 1
        # The hook computes masked rows through the kernel's boolean mask path. Its precision floor is that path's own
        # error with nothing hidden. (On MPS, torch 2.15's bf16 is_causal path is wrong, with a relative error of about
        # 1.7, while the boolean mask path is right. The server's CUDA kernels are not affected.)
        causal = (torch.arange(L)[None, :] <= rows[:, None]).to(dev)[None, None]
        via_mask = base(mod, qq, k, v, causal, scaling=mod.scaling, dropout=0.0)[0][0].float().cpu()
        unmasked_ref = _ref(qq, k, v, mod.scaling, torch.zeros(n, L, dtype=torch.bool))
        floor = rel(via_mask[m], unmasked_ref[m])
        assert torch.equal(got[~m], plain[~m])                                # unaffected rows: the model's own output
        assert rel(got[m], _ref(qq, k, v, mod.scaling, hid)[m]) <= 4 * floor
        assert rel(got[m], unmasked_ref[m]) > 20 * floor                      # the mask matters (the test has power)


def test_bf16_dstp_without_triggers_equals_fastv(setup):
    from cuekeep.conditions import DSTP, FastV, VisualKeyMasking
    ad, inp, sp, P = setup
    t1, l1 = _gen(ad, inp, VisualKeyMasking(ad.model, DSTP((sp.start, sp.end), P, 0.3, tau=-2.0)))
    t2, l2 = _gen(ad, inp, VisualKeyMasking(ad.model, FastV((sp.start, sp.end), P, 0.3)))
    assert torch.equal(t1, t2) and torch.equal(l1, l2)
