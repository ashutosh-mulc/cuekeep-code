"""VisionPulse and ImageOff on an accelerator in bf16, the server's dtype: CUDA on the server, MPS on a Mac.

The CPU tests in tests/test_visionpulse.py check the rule and the masked rows in float32. Here the same policies
run on the device: their buffers must live there, the choice made from bf16 queries and keys must match a float64
computation on the CPU, and the masked rows must be no further from a float64 reference (float32 on MPS) than
the kernel's own boolean mask path is, as in test_conditions_accelerator.py.

    pytest -q -m gpu"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

pytestmark = pytest.mark.gpu
DEVICES = [d for d, ok in (("cuda", torch.cuda.is_available()),
                           ("mps", getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())) if ok]
if not DEVICES:
    pytest.skip("no CUDA or MPS device", allow_module_level=True)

VISUAL, P, L = (8, 40), 50, 64          # the made up layout of the one call tests


@pytest.fixture(scope="module", params=DEVICES)
def setup(request, tmp_path_factory):
    from cuekeep.data.synthetic import load_synthetic
    from cuekeep.models import get_adapter
    from cuekeep.testing.tiny_qwen3vl import build
    try:
        d = build(tmp_path_factory.mktemp(f"tiny_vp_{request.param}"))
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


def _ref(q, k, v, scale, hidden_rows):
    """float64 attention (float32 on MPS) with a causal mask. hidden_rows is bool [n, L], the extra keys to hide."""
    dt = torch.float64 if q.device.type != "mps" else torch.float32
    q, k, v = q[0].to(dt), k[0].to(dt), v[0].to(dt)
    H, n, _ = q.shape
    kvh, length, _ = k.shape
    kk, vv = k.repeat_interleave(H // kvh, 0), v.repeat_interleave(H // kvh, 0)
    qpos = torch.arange(length - n, length, device=q.device)
    blocked = (torch.arange(length, device=q.device)[None, :] > qpos[:, None]) | hidden_rows.to(q.device)
    att = torch.softmax((scale * q @ kk.transpose(-1, -2)).masked_fill(blocked[None], float("-inf")), -1)
    return (att @ vv).transpose(0, 1).float().cpu()                              # [n, H, d]


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def _layer(ad, index):
    """One real attention layer of the model, with its kernel and the sizes of its queries and keys."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward as base
    from cuekeep.analysis.capture import _text_attention_modules
    mod = _text_attention_modules(ad.model)[index]
    tc = ad.model.config.text_config
    dev = next(ad.model.parameters()).device

    def call(q, k, v, mask=None):
        return base(mod, q, k, v, mask, scaling=mod.scaling, dropout=0.0)[0][0].float().cpu()
    return base, mod, call, tc.num_attention_heads, tc.num_key_value_heads, mod.head_dim, dev


def _floor(call, q, k, v, scale):
    """The unmasked error of the boolean mask path, which computes every masked row. (On MPS the bf16 is_causal
    path of some torch versions is far less exact, so it is not the yardstick.)"""
    n = q.shape[2]
    rows = torch.arange(L - n, L)
    causal = (torch.arange(L)[None, :] <= rows[:, None]).to(q.device)[None, None]
    return _rel(call(q, k, v, causal), _ref(q, k, v, scale, torch.zeros(n, L, dtype=torch.bool)))


def test_bf16_visionpulse_choice_and_masked_row_match_float64(setup):
    """Decode calls of one real layer with made up bf16 queries and keys. Each call chooses again: the count and
    the kept set must be those of equations 2 and 5 to 7 in float64, and the row must hide exactly the rest."""
    from cuekeep.conditions import VisionPulse, VisualKeyMasking
    ad = setup[0]
    base, mod, call, H, kvh, d, dev = _layer(ad, 2)
    vs, ve = VISUAL
    n_vis = ve - vs
    pol = VisionPulse(VISUAL, P, anchor_layer=2, tau=0.4, keep_min=0.1, keep_max=0.25)
    pol.record_sets = True
    hook = VisualKeyMasking(ad.model, pol)
    for seed in range(6):
        g = torch.Generator().manual_seed(seed)
        q = torch.randn(1, H, 1, d, generator=g).to(dev, torch.bfloat16)
        k = torch.randn(1, kvh, L, d, generator=g).to(dev, torch.bfloat16)
        v = torch.randn(1, kvh, L, d, generator=g).to(dev, torch.bfloat16)
        k[:, :, vs:ve] += q[0, :kvh, -1:].mean(1, keepdim=True)                  # the image holds real weight
        got = hook._forward(base, mod, q, k, v, None, scaling=mod.scaling, dropout=0.0)[0][0].float().cpu()
        qd, kd = q[0, :, 0].float().cpu().double(), k[0].float().cpu().double()      # bf16 to float64 is exact
        z = mod.scaling * torch.stack([kd[h // (H // kvh)] @ qd[h] for h in range(H)])
        score = torch.softmax(z, -1)[:, vs:ve].mean(0)
        mass = float(torch.softmax(z / 0.4, -1)[:, vs:ve].sum(-1).max())
        assert pol.masses[seed] == pytest.approx(mass, abs=1e-5)
        count = pol.counts[seed]
        near_half = abs((mass * n_vis) % 1.0 - 0.5) < 1e-5 * n_vis       # float32 may round the other way here
        assert abs(count - min(max(round(mass * n_vis), pol.k_lo), pol.k_hi)) <= (1 if near_half else 0)
        chosen = pol.sets[seed]
        assert chosen.numel() == count
        assert float(score[chosen].min()) >= float(torch.topk(score, count).values[-1]) * (1 - 1e-5)
        hid = torch.zeros(1, L, dtype=torch.bool)
        hid[0, vs:ve] = True
        hid[0, vs + chosen] = False
        floor = _floor(call, q, k, v, mod.scaling)
        assert _rel(got, _ref(q, k, v, mod.scaling, hid)) <= 4 * floor
        assert _rel(got, _ref(q, k, v, mod.scaling, torch.zeros_like(hid))) > 20 * floor     # the mask matters
    assert len({tuple(s.tolist()) for s in pol.sets}) == 6 and pol._vis_hidden.device.type == dev.type


def test_bf16_visionpulse_leaves_the_prompt_call_alone(setup):
    from cuekeep.conditions import VisionPulse, VisualKeyMasking
    ad = setup[0]
    base, mod, call, H, kvh, d, dev = _layer(ad, 2)
    g = torch.Generator().manual_seed(1)
    q = torch.randn(1, H, P, d, generator=g).to(dev, torch.bfloat16)
    k, v = (torch.randn(1, kvh, P, d, generator=g).to(dev, torch.bfloat16) for _ in range(2))
    pol = VisionPulse(VISUAL, P, anchor_layer=2)
    hook = VisualKeyMasking(ad.model, pol)
    got = hook._forward(base, mod, q, k, v, None, scaling=mod.scaling, dropout=0.0)[0][0].float().cpu()
    assert torch.equal(got, call(q, k, v)) and pol.counts == [] and hook.masked_calls == 0


def test_bf16_visionpulse_count_is_rounded_to_the_nearest_token(setup):
    """With the clamp wide open the count is the mass times the image tokens, rounded to the nearest one. The
    keys carry no added image weight, so the mass stays below 1 and both rounding directions occur."""
    from cuekeep.conditions import VisionPulse, VisualKeyMasking
    ad = setup[0]
    base, mod, call, H, kvh, d, dev = _layer(ad, 2)
    n_vis = VISUAL[1] - VISUAL[0]
    pol = VisionPulse(VISUAL, P, anchor_layer=2, keep_min=1e-9, keep_max=1.0)
    hook = VisualKeyMasking(ad.model, pol)
    up = down = 0
    for seed in range(12):
        g = torch.Generator().manual_seed(seed)
        q = torch.randn(1, H, 1, d, generator=g).to(dev, torch.bfloat16)
        k, v = (torch.randn(1, kvh, L, d, generator=g).to(dev, torch.bfloat16) for _ in range(2))
        hook._forward(base, mod, q, k, v, None, scaling=mod.scaling, dropout=0.0)
        x = pol.masses[seed] * n_vis
        if abs(x % 1.0 - 0.5) < 1e-5 * n_vis:                                # float32 may round either way here
            continue
        assert pol.counts[seed] == int(x + 0.5)
        up, down = up + (x % 1.0 > 0.5), down + (x % 1.0 < 0.5)
    assert up and down                                                       # so floor and ceil would both fail


@pytest.mark.parametrize("n", [L, 1])                                    # prefill shaped and decode shaped calls
def test_bf16_image_off_rows_match_float64(setup, n):
    from cuekeep.conditions import ImageOff, VisualKeyMasking
    ad = setup[0]
    vs, ve = VISUAL
    g = torch.Generator().manual_seed(2)
    base, mod, call, H, kvh, d, dev = _layer(ad, 2)
    q = torch.randn(1, H, L, d, generator=g).to(dev, torch.bfloat16)
    k = torch.randn(1, kvh, L, d, generator=g).to(dev, torch.bfloat16)
    v = torch.randn(1, kvh, L, d, generator=g).to(dev, torch.bfloat16)
    k[:, :, vs:ve] += q[0, :kvh, -1:].mean(1, keepdim=True)
    qq = q[:, :, L - n:]
    pol = ImageOff(VISUAL, P, from_layer=2)
    hook = VisualKeyMasking(ad.model, pol)
    got = hook._forward(base, mod, qq, k, v, None, scaling=mod.scaling, dropout=0.0)[0][0].float().cpu()
    m = torch.arange(L - n, L) >= P                                          # the rows from decode step 1 on
    hid = torch.zeros(n, L, dtype=torch.bool)
    hid[m.nonzero().flatten()[:, None], torch.arange(vs, ve)[None]] = True
    floor = _floor(call, qq, k, v, mod.scaling)
    assert torch.equal(got[~m], call(qq, k, v)[~m])                          # the prompt rows: the model's own
    assert _rel(got[m], _ref(qq, k, v, mod.scaling, hid)[m]) <= 4 * floor
    assert _rel(got[m], _ref(qq, k, v, mod.scaling, torch.zeros_like(hid))[m]) > 20 * floor
    _, below, call_below, *_ = _layer(ad, 1)                                 # the layer below from_layer
    assert torch.equal(hook._forward(base, below, qq, k, v, None, scaling=below.scaling, dropout=0.0)[0][0]
                       .float().cpu(), call_below(qq, k, v))


def test_bf16_generation_on_the_device(setup):
    """Whole generations: the prompt is the full model's bit for bit, the mask then changes the logits, and the
    budget stays in its range. Keeping every token changes nothing."""
    from cuekeep.conditions import ImageOff, VisionPulse, VisualKeyMasking
    ad, inp, sp, n_prompt = setup
    visual = (sp.start, sp.end)
    bt, bl = _gen(ad, inp)
    bt2, bl2 = _gen(ad, inp)
    if not (torch.equal(bt, bt2) and torch.equal(bl, bl2)):
        pytest.skip("generation is not bitwise repeatable on this device; exactness cannot be tested (report it)")

    every = VisionPulse(visual, n_prompt, anchor_layer=2, keep_min=1.0, keep_max=1.0)
    hook = VisualKeyMasking(ad.model, every)
    t, lg = _gen(ad, inp, hook)
    assert torch.equal(t, bt) and torch.equal(lg, bl) and hook.masked_calls == 0

    for pol in (VisionPulse(visual, n_prompt, anchor_layer=2), ImageOff(visual, n_prompt, from_layer=2)):
        hook = VisualKeyMasking(ad.model, pol)
        t, lg = _gen(ad, inp, hook)
        T = t.numel()
        # On CUDA the masked and unmasked kernel paths may differ in the last bits by themselves, so the second
        # comparison only shows that the logits moved. The row tests above check that the mask is the right one.
        assert T > 1 and torch.equal(lg[0], bl[0]) and not torch.equal(lg[1], bl[1])
        assert hook.masked_calls == 2 * (T - 1) and pol._buf.device.type == next(ad.model.parameters()).device.type
        if isinstance(pol, VisionPulse):
            assert len(pol.counts) == T - 1 and all(pol.k_lo <= k <= pol.k_hi for k in pol.counts)
            assert pol.visible == [1.0] + [k / pol.n_vis for k in pol.counts]
        else:
            assert pol.visible == [1.0] + [0.0] * (T - 1)
