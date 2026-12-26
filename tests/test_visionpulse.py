"""VisionPulse, ImageOff, FastV's rank_layer and the runner options they need (E029 and E030).

The unit tests compare the selection rule with a float64 computation written out here, and check the budget
arithmetic, the per item budgets and the refusals. The integration tests run tiny random models of both families
and compare the hooks with two independent references: transformers' own eager attention, which gives the
probabilities that every step's choice must follow, and cuekeep.testing.reference_attention, which computes the
masked forward pass from scratch in float64."""
import gzip
import json
import types

import pytest

torch = pytest.importorskip("torch")

from cuekeep.conditions import (FastV, ImageOff, VisionPulse, VisualKeyMasking, head_logits,  # noqa: E402
                                head_softmax)
from cuekeep.conditions.runner import build_policy, resolve_condition, shares_by_item  # noqa: E402

integration = pytest.mark.integration

# float32 round off in an attention probability, with a margin. Used where a float64 value computed from
# float32 probabilities is compared with the policy's float32 result. The largest mass error measured over 3000
# synthetic seeds and 1440 decode steps of the two tiny families (3 model seeds, 4 images) was 1.8e-6.
MASS_TOL = 1e-5
SCORE_RTOL = 1e-5


# ----------------------------------------------------------------------------- the selection rule (no model)

def _synthetic(seed, heads=4, kvh=2, d=8, n_text_before=3, n_vis=20, n_text_after=5, gain=1.0):
    """One decode step's query and keys at random, with the image in the middle of the prompt."""
    g = torch.Generator().manual_seed(seed)
    P = n_text_before + n_vis + n_text_after
    q = gain * torch.randn(1, heads, 1, d, generator=g)
    k = gain * torch.randn(1, kvh, P + 1, d, generator=g)
    return q, k, (n_text_before, n_text_before + n_vis), P


def _by_hand(q, k, visual, tau, scale):
    """Equations 2 and 5 to 7 written as loops in float64: the score of every image token and the visual mass."""
    vs, ve = visual
    heads, kvh = q.shape[1], k.shape[1]
    z = torch.stack([scale * (k[0, h // (heads // kvh)].double() @ q[0, h, 0].double()) for h in range(heads)])
    plain = torch.stack([z[h].exp() / z[h].exp().sum() for h in range(heads)])
    hot = torch.stack([(z[h] / tau).exp() / (z[h] / tau).exp().sum() for h in range(heads)])
    return plain[:, vs:ve].mean(0), float(hot[:, vs:ve].sum(1).max())


def test_head_logits_match_an_explicit_loop_and_head_softmax_is_their_softmax():
    q, k, _, _ = _synthetic(0)
    z = head_logits(q[0, :, 0], k[0], 0.25)
    want = torch.stack([0.25 * (k[0, h // 2].double() @ q[0, h, 0].double()) for h in range(4)])
    assert z.shape == (4, k.shape[2]) and torch.allclose(z.double(), want, rtol=1e-5, atol=1e-5)
    assert torch.equal(head_softmax(q[0, :, 0], k[0], 0.25), torch.softmax(z, dim=-1))


def test_visionpulse_choice_matches_the_equations_over_many_seeds():
    compared = 0
    for seed in range(600):
        tau = (0.1, 0.4, 1.0)[seed % 3]
        q, k, visual, P = _synthetic(seed, gain=1.0 + (seed % 5) * 0.4)
        n_vis, scale = visual[1] - visual[0], 8 ** -0.5
        pol = VisionPulse(visual, P, anchor_layer=0, tau=tau, keep_min=0.05, keep_max=1.0)
        pol.record_sets = True
        pol.observe(0, types.SimpleNamespace(scaling=scale), q, k, pos0=P)
        score, mass = _by_hand(q, k, visual, tau, scale)
        assert pol.masses[0] == pytest.approx(mass, abs=MASS_TOL)
        if abs((mass * n_vis) % 1.0 - 0.5) < MASS_TOL * n_vis:        # float32 may round the other way here
            continue
        want_k = min(max(round(mass * n_vis), pol.k_lo), pol.k_hi)
        assert pol.counts == [want_k], (seed, mass)
        srt = torch.sort(score, descending=True).values
        if want_k < n_vis and float(srt[want_k - 1] - srt[want_k]) <= SCORE_RTOL * float(srt[want_k - 1]):
            continue                                                   # a tie at the cut, within float32
        assert pol.sets[0].tolist() == sorted(torch.topk(score, want_k).indices.tolist()), seed
        compared += 1
    assert compared >= 500                                             # the skips must stay rare


def test_budget_uses_the_temperature_and_the_maximum_over_heads():
    """Two heads with different image shares. The mass is the larger one at temperature tau, while the ranking
    uses the untempered probabilities averaged over both heads."""
    visual, P = (0, 4), 6
    q = torch.zeros(1, 2, 1, 2)
    q[0, 0, 0, 0], q[0, 1, 0, 1] = 1.0, 1.0
    k = torch.zeros(1, 2, P + 1, 2)
    k[0, 0, :, 0] = torch.tensor([1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])      # head 0 looks at the image
    k[0, 1, :, 1] = torch.tensor([0.0, 0.0, 0.1, 0.2, 2.0, 2.0, 2.0])      # head 1 looks at the text
    tau = 0.5
    pol = VisionPulse(visual, P, anchor_layer=0, tau=tau, keep_min=0.25, keep_max=1.0)
    pol.observe(0, types.SimpleNamespace(scaling=1.0), q, k, pos0=P)
    z0, z1 = k[0, 0, :, 0].double(), k[0, 1, :, 1].double()
    m0 = float((z0 / tau).softmax(0)[:4].sum())
    m1 = float((z1 / tau).softmax(0)[:4].sum())
    assert m0 > m1 and pol.masses[0] == pytest.approx(m0, abs=1e-6)        # the maximum, not the mean
    assert pol.masses[0] != pytest.approx((m0 + m1) / 2, abs=1e-3)
    assert pol.masses[0] != pytest.approx(float(z0.softmax(0)[:4].sum()), abs=1e-3)   # tempered
    assert pol.counts == [min(max(round(m0 * 4), 1), 4)]


@pytest.mark.parametrize("n_vis, lo, hi, want", [
    (1000, 0.05, 0.10, (50, 100)), (15, 0.05, 0.10, (1, 2)), (5, 0.05, 0.10, (1, 1)), (25, 0.10, 0.10, (2, 2)),
    (35, 0.10, 0.10, (4, 4)), (1024, 0.01, 0.05, (10, 51)), (1, 0.01, 0.05, (1, 1))])
def test_budget_clamp_and_rounding(n_vis, lo, hi, want):
    """round() on the clamp bounds (ties go to the even count) and at least one token."""
    pol = VisionPulse((0, n_vis), n_vis + 1, keep_min=lo, keep_max=hi)
    assert (pol.k_lo, pol.k_hi) == want


def test_budget_is_clamped_at_both_ends():
    visual, P = (1, 41), 45
    for direction, want in ((8.0, "k_hi"), (-8.0, "k_lo")):
        q = torch.zeros(1, 2, 1, 4)
        q[..., 0] = 1.0
        k = torch.zeros(1, 1, P + 1, 4)
        k[0, 0, visual[0]:visual[1], 0] = direction                          # the image gets all or none of it
        pol = VisionPulse(visual, P, anchor_layer=0, tau=0.4, keep_min=0.05, keep_max=0.10)
        pol.observe(0, types.SimpleNamespace(scaling=1.0), q, k, pos0=P)
        assert pol.masses[0] == pytest.approx(1.0 if direction > 0 else 0.0, abs=1e-3)
        assert pol.counts == [getattr(pol, want)] and (pol.k_lo, pol.k_hi) == (2, 4)


def test_constant_budget_equals_fastv_count():
    """The fixed budget arms must keep exactly as many tokens as each other: VisionPulse with keep_min = keep_max
    = r and FastV at r."""
    for n_vis in (1, 7, 35, 99, 130, 476, 1023, 4096):
        for steps_k in ([1], [10, 11], [3, 4, 4], [50, 100, 99, 61]):
            r = round(sum(min(k, n_vis) for k in steps_k) / len(steps_k) / n_vis, 6)
            vp = VisionPulse((0, n_vis), n_vis + 1, keep_min=r, keep_max=r)
            fv = FastV((0, n_vis), n_vis + 1, r, k_layer=2)
            assert vp.k_lo == vp.k_hi == fv.keep_n, (n_vis, r)


def test_prefill_chooses_nothing_and_hidden_follows_the_choice():
    q, k, visual, P = _synthetic(3)
    mod = types.SimpleNamespace(scaling=8 ** -0.5)
    pol = VisionPulse(visual, P, anchor_layer=1, keep_min=0.25, keep_max=0.25, start_layer=2)
    qp = torch.randn(1, 4, P, 8)
    pol.observe(1, mod, qp, k[:, :, :P], pos0=0)                              # the prefill
    assert pol.counts == [] and pol.hidden(2, 0, P, P, "cpu") is None and pol.visible_fraction(0) == 1.0
    pol.observe(0, mod, q, k, pos0=P)                                         # not the anchor layer
    assert pol.counts == []
    pol.record_sets = True
    pol.observe(1, mod, q, k, pos0=P)
    assert pol.counts == [5] and pol.visible_fraction(1) == 0.25 and pol.visible_fraction(0) == 1.0
    assert pol.hidden(1, P, 1, P + 1, "cpu") is None                          # below the start layer
    row_from, hid, first = pol.hidden(2, P, 1, P + 1, "cpu")
    assert (row_from, first) == (P, visual[0])
    assert torch.nonzero(~hid[visual[0]:visual[1]]).flatten().tolist() == pol.sets[0].tolist()
    assert not hid[:visual[0]].any() and not hid[visual[1]:].any()            # only image tokens are hidden
    s = pol.summary()
    assert s["vp_steps"] == 1 and s["vp_share"] == 0.25 and s["vp_start_layer"] == 2 and s["vp_anchor_layer"] == 1


def test_keeping_every_token_hides_nothing():
    q, k, visual, P = _synthetic(4)
    pol = VisionPulse(visual, P, anchor_layer=0, keep_min=1.0, keep_max=1.0)
    pol.observe(0, types.SimpleNamespace(scaling=1.0), q, k, pos0=P)
    assert pol.counts == [visual[1] - visual[0]] and pol.hidden(0, P, 1, P + 1, "cpu") is None


def test_visionpulse_refuses_teacher_forced_and_chunked_passes_and_bad_settings():
    q, k, visual, P = _synthetic(5)
    mod = types.SimpleNamespace(scaling=1.0)
    pol = VisionPulse(visual, P, anchor_layer=0)
    with pytest.raises(ValueError, match="step by step"):
        pol.observe(0, mod, torch.randn(1, 4, P + 3, 8), torch.randn(1, 2, P + 3, 8), pos0=0)
    with pytest.raises(ValueError, match="step by step"):
        pol.observe(0, mod, torch.randn(1, 4, 2, 8), torch.randn(1, 2, P, 8), pos0=P - 2)
    with pytest.raises(ValueError, match="one query"):
        pol.observe(0, mod, torch.randn(1, 4, 2, 8), torch.randn(1, 2, P + 2, 8), pos0=P)
    for bad in (dict(tau=0.0), dict(keep_min=0.0), dict(keep_min=0.2, keep_max=0.1), dict(keep_max=1.1),
                dict(anchor_layer=-1), dict(anchor_layer=3, start_layer=2)):
        with pytest.raises(ValueError):
            VisionPulse(visual, P, **bad)


def test_fastv_rank_layer_defaults_and_bounds():
    assert FastV((0, 4), 5, 0.5, k_layer=17).rank_layer == 16
    assert FastV((0, 4), 5, 0.5, k_layer=17, rank_layer=17).rank_layer == 17
    for bad in (18, -1):
        with pytest.raises(ValueError, match="rank_layer"):
            FastV((0, 4), 5, 0.5, k_layer=17, rank_layer=bad)


def test_image_off_hides_the_whole_image_from_its_layer_and_step():
    pol = ImageOff((2, 6), 9, from_layer=3)
    assert pol.hidden(2, 9, 1, 10, "cpu") is None and pol.hidden(3, 0, 9, 9, "cpu") is None      # prompt untouched
    row_from, hid, first = pol.hidden(3, 9, 1, 10, "cpu")
    assert (row_from, first) == (9, 2) and hid.tolist() == [False] * 2 + [True] * 4 + [False] * 4
    assert [pol.visible_fraction(s) for s in (0, 1, 5)] == [1.0, 0.0, 0.0] and pol.count_layer == 3
    with pytest.raises(ValueError):
        ImageOff((2, 6), 9, from_layer=-1)


# ----------------------------------------------------------------------------- the runner's options (no model)

def _fake_run(root, name, rows, status="ok"):
    d = root / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"status": status}))
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


ROWS = [{"id": "a", "vp_share": 0.06}, {"id": "b", "vp_share": 0.09}, {"id": "c", "vp_share": None}]


def test_keep_from_run_gives_each_item_the_share_its_visionpulse_run_kept(tmp_path):
    _fake_run(tmp_path, "vp10", ROWS)
    cfg = {"condition": "stepk", "conditions": {
        "stepk": {"kind": "visionpulse", "keep_from_run": "vp10", "anchor_layer": 2},
        "oncek": {"kind": "fastv", "keep_from_run": "vp10", "k_layer": 2, "rank_layer": 2, "from_step": 1}}}
    spec = resolve_condition(cfg, tmp_path / "stepk")
    assert spec["keep_by_id"] == {"a": 0.06, "b": 0.09, "c": 0.075} and spec["keep_filled"] == ["c"]
    assert spec["keep_ratio"] == 0.075 and "vp10" in spec["keep_ratio_source"]
    span = types.SimpleNamespace(start=1, end=101)
    vp, info = build_policy(spec, {"id": "b"}, span, 110, None)
    assert isinstance(vp, VisionPulse) and (vp.keep_min, vp.keep_max, vp.k_lo, vp.k_hi) == (0.09, 0.09, 9, 9)
    assert info == {"keep_ratio_item": 0.09} and (vp.anchor_layer, vp.start_layer, vp.tau) == (2, 2, 0.4)
    once = resolve_condition({**cfg, "condition": "oncek"}, tmp_path / "oncek")
    fv, info = build_policy(once, {"id": "a"}, span, 110, None)
    assert isinstance(fv, FastV) and (fv.keep_n, fv.k_layer, fv.rank_layer, fv.row_from) == (6, 2, 2, 110)
    assert info == {"pruned_from_step": 1, "keep_ratio_item": 0.06}
    with pytest.raises(ValueError, match="no such item"):
        build_policy(spec, {"id": "z"}, span, 110, None)


def test_keep_from_run_honours_the_run_prefix(tmp_path):
    _fake_run(tmp_path, "q-vp10", ROWS[:2])
    cfg = {"condition": "s", "run_prefix": "q-", "conditions": {"s": {"kind": "visionpulse", "keep_from_run": "vp10"}}}
    assert resolve_condition(cfg, tmp_path / "q-s")["keep_by_id"] == {"a": 0.06, "b": 0.09}


def test_keep_from_run_refuses_what_it_cannot_match(tmp_path):
    def cfg(kind="visionpulse", src="vp10"):
        return {"condition": "s", "conditions": {"s": {"kind": kind, "keep_from_run": src}}}
    with pytest.raises(FileNotFoundError):
        resolve_condition(cfg(), tmp_path / "s")
    _fake_run(tmp_path, "running", ROWS, status="running")
    with pytest.raises(RuntimeError, match="not finished"):
        resolve_condition(cfg(src="running"), tmp_path / "s")
    _fake_run(tmp_path, "full", [{"id": "a"}])
    with pytest.raises(ValueError, match="vp_share"):
        resolve_condition(cfg(src="full"), tmp_path / "s")
    _fake_run(tmp_path, "one-token", [{"id": "a", "vp_share": None}])
    with pytest.raises(ValueError, match="no item has a pruned step"):
        shares_by_item(tmp_path / "one-token")
    _fake_run(tmp_path, "vp10", ROWS)
    for kind in ("full", "dstp", "image_off"):
        with pytest.raises(ValueError, match="keep_from_run applies to"):
            resolve_condition(cfg(kind), tmp_path / "s")


def test_build_policy_passes_every_setting_that_is_not_the_default(tmp_path):
    _fake_run(tmp_path, "vp10", ROWS)
    cfg = {"condition": "vp", "conditions": {
        "vp": {"kind": "visionpulse", "anchor_layer": 7, "start_layer": 9, "tau": 0.23, "keep_min": 0.2,
               "keep_max": 0.6},
        "matched": {"kind": "visionpulse", "anchor_layer": 7, "start_layer": 9, "tau": 0.23, "keep_from_run": "vp10"},
        "fv": {"kind": "fastv", "keep_ratio": 0.3, "k_layer": 9, "rank_layer": 7, "from_step": 2},
        "off": {"kind": "image_off", "from_layer": 5, "from_step": 3}}}
    span, P = types.SimpleNamespace(start=1, end=101), 110

    def built(name):
        return build_policy(resolve_condition({**cfg, "condition": name}, tmp_path / name), {"id": "b"}, span, P, None)[0]

    vp = built("vp")
    assert (vp.anchor_layer, vp.start_layer, vp.count_layer, vp.tau) == (7, 9, 9, 0.23)
    assert (vp.keep_min, vp.keep_max, vp.k_lo, vp.k_hi) == (0.2, 0.6, 20, 60)
    m = built("matched")
    assert (m.anchor_layer, m.start_layer, m.tau, m.keep_min, m.keep_max) == (7, 9, 0.23, 0.09, 0.09)
    fv = built("fv")
    assert (fv.keep_n, fv.k_layer, fv.rank_layer, fv.row_from, fv.count_layer) == (30, 9, 7, P + 1, 9)
    off = built("off")
    assert (off.from_layer, off.from_step, off.row_from, off.count_layer) == (5, 3, P + 2, 5)


def test_visionpulse_conditions_get_the_paper_defaults_and_refuse_forced_close():
    cfg = {"condition": "vp", "conditions": {"vp": {"kind": "visionpulse"}, "off": {"kind": "image_off"}}}
    spec = resolve_condition(cfg)
    assert {k: spec[k] for k in ("anchor_layer", "start_layer", "tau", "keep_min", "keep_max")} == \
        {"anchor_layer": 17, "start_layer": 17, "tau": 0.4, "keep_min": 0.05, "keep_max": 0.10}
    with pytest.raises(ValueError, match="from_layer"):
        resolve_condition({**cfg, "condition": "off"})
    with pytest.raises(ValueError, match="forced_close does not support VisionPulse"):
        resolve_condition({**cfg, "forced_close": {"budget": 8}})


# ----------------------------------------------------------------------------- tiny models

def _tiny(tmp_path_factory, family, seed=0):
    pytest.importorskip("transformers")
    from cuekeep.models import get_adapter
    from cuekeep.testing import tiny_glm4v, tiny_qwen3vl
    build = {"qwen3_vl": tiny_qwen3vl.build, "glm4v": tiny_glm4v.build}[family]
    try:
        d = build(tmp_path_factory.mktemp(f"tiny_{family}_vp"), seed=seed)
    except Exception as e:
        pytest.skip(f"cannot build the tiny {family}: {type(e).__name__}: {e}")
    return get_adapter({"family": family, "id": str(d), "dtype": "float32", "device_map": "cpu",
                        "max_new_tokens": 16, "decoding": "greedy"}, "cpu").load()


@pytest.fixture(scope="module", params=["qwen3_vl", "glm4v"])
def adapter(request, tmp_path_factory):
    return _tiny(tmp_path_factory, request.param)


@pytest.fixture(scope="module")
def qwen(tmp_path_factory):
    return _tiny(tmp_path_factory, "qwen3_vl")


def _prompts(adapter, n=3):
    from cuekeep.data.synthetic import load_synthetic
    out = []
    for s in load_synthetic({"n": n, "size": (352, 288)}):
        inp = adapter.build_inputs(s["image"], s["question"])
        (sp,) = adapter.visual_spans(inp)
        out.append((inp, sp, int(inp["input_ids"].shape[1])))
    return out


def _gen(adapter, inp, policy=None):
    """Greedy free decoding under `policy`: the new tokens, the logits of every step and the hook."""
    hook = VisualKeyMasking(adapter.model, policy)
    with torch.inference_mode(), hook:
        out = adapter.model.generate(**inp, max_new_tokens=16, do_sample=False, temperature=None, top_p=None, top_k=None,
                                     return_dict_in_generate=True, output_logits=True)
    P = inp["input_ids"].shape[1]
    return out.sequences[0, P:], torch.stack(out.logits)[:, 0].double(), hook


def _forced(adapter, inp, toks):
    from cuekeep.analysis.capture import pad_like_input_ids
    return pad_like_input_ids(dict(inp), torch.cat([inp["input_ids"], toks[None]], 1))


def _reference(adapter, inp, toks, hide):
    """The logits of the decode steps of `toks` from one float64 pass that hides what `hide` names."""
    from cuekeep.testing.reference_attention import ReferenceAttention
    P = inp["input_ids"].shape[1]
    with torch.inference_mode(), ReferenceAttention(adapter.model, hide):
        lg = adapter.model(**_forced(adapter, inp, toks), use_cache=False).logits[0]
    return lg[P - 1:P - 1 + toks.numel()].double()


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def _floor(adapter, inp):
    """The full model's own float32 error against the float64 reference, on this prompt."""
    toks, lg, _ = _gen(adapter, inp)
    f = _rel(lg, _reference(adapter, inp, toks, lambda *a: None))
    assert f < 1e-5
    return max(f, 2e-7)


def _per_step_hide(sets, visual, P, start_layer):
    """Hide, for the query of decode step s >= 1, every image token outside sets[s - 1]."""
    vs, ve = visual

    def hide(layer, qpos, L):
        if layer < start_layer:
            return None
        h = torch.zeros(qpos.numel(), L, dtype=torch.bool)
        for r, p in enumerate(qpos.tolist()):
            s = p - (P - 1)
            if 1 <= s <= len(sets):
                h[r, vs:ve] = True
                h[r, vs + sets[s - 1]] = False
        return h
    return hide


def _eager_probs(adapter, inp, toks, layer):
    """transformers' own eager attention of `layer` over the prompt and the trace: [heads, positions, positions]."""
    kw = _forced(adapter, inp, toks)
    adapter.model.set_attn_implementation("eager")
    try:
        with torch.inference_mode():
            att = adapter.model(**kw, use_cache=False, output_attentions=True).attentions
    finally:
        adapter.model.set_attn_implementation("sdpa")
    return att[layer][0].double()


@integration
def test_keeping_every_token_is_bit_exact_with_the_full_model(adapter):
    inp, sp, P = _prompts(adapter, 1)[0]
    base_t, base_l, _ = _gen(adapter, inp)
    for pol in (VisionPulse((sp.start, sp.end), P, anchor_layer=2, keep_min=1.0, keep_max=1.0),
                VisionPulse((sp.start, sp.end), P, anchor_layer=0, keep_min=1.0, keep_max=1.0)):
        t, lg, hook = _gen(adapter, inp, pol)
        assert torch.equal(t, base_t) and torch.equal(lg, base_l) and hook.masked_calls == 0
        assert pol.counts == [sp.end - sp.start] * (t.numel() - 1) and pol.visible == [1.0] * t.numel()


@integration
def test_prefill_and_the_layers_below_the_anchor_are_never_masked(adapter):
    inp, sp, P = _prompts(adapter, 1)[0]
    pol = VisionPulse((sp.start, sp.end), P, anchor_layer=2, keep_min=0.05, keep_max=0.10)
    seen = []
    inner = pol.hidden

    def spy(layer, pos0, n, L, device):
        spec = inner(layer, pos0, n, L, device)
        seen.append((layer, pos0, spec is None))
        return spec
    pol.hidden = spy
    base_t, base_l, _ = _gen(adapter, inp)
    t, lg, hook = _gen(adapter, inp, pol)
    T = t.numel()
    assert torch.equal(lg[0], base_l[0])                                       # the prompt saw the whole image
    assert len(seen) == 4 * T
    for layer, pos0, none in seen:
        assert none == (pos0 == 0 or layer < 2), (layer, pos0)
    assert hook.masked_calls == 2 * (T - 1)
    assert not torch.equal(lg[1], base_l[1])                                   # and the mask does change step 1
    assert pol.visible == [1.0] + [k / (sp.end - sp.start) for k in pol.counts]


@integration
@pytest.mark.parametrize("anchor, start, tau, lo, hi", [
    (2, None, 0.4, 0.05, 0.10), (1, None, 0.1, 0.01, 0.05), (3, None, 0.4, 0.01, 1.0), (2, 3, 0.4, 0.05, 0.10)])
def test_free_decoding_equals_the_float64_reference(adapter, anchor, start, tau, lo, hi):
    for inp, sp, P in _prompts(adapter, 2):
        floor = _floor(adapter, inp)
        visual = (sp.start, sp.end)
        pol = VisionPulse(visual, P, anchor_layer=anchor, tau=tau, keep_min=lo, keep_max=hi, start_layer=start)
        pol.record_sets = True
        toks, lg, _ = _gen(adapter, inp, pol)
        first = anchor if start is None else start
        assert len(pol.sets) == toks.numel() - 1
        err = _rel(lg, _reference(adapter, inp, toks, _per_step_hide(pol.sets, visual, P, first)))
        assert err <= 8 * floor, (err, floor)
        # negative controls: no mask, a mask one layer off, and each step with the next step's set
        others = [lambda *a: None, _per_step_hide(pol.sets, visual, P, first - 1)]
        if first < 3:
            others.append(_per_step_hide(pol.sets, visual, P, first + 1))
        if any(not torch.equal(a, b) for a, b in zip(pol.sets, pol.sets[1:])):
            others.append(_per_step_hide(pol.sets[1:] + pol.sets[-1:], visual, P, first))
        for other in others:
            assert _rel(lg, _reference(adapter, inp, toks, other)) > 8 * floor


@integration
@pytest.mark.parametrize("anchor, tau, lo, hi", [
    (2, 0.4, 0.01, 1.0), (2, 0.4, 0.05, 0.10), (1, 0.1, 0.01, 1.0), (3, 0.1, 0.01, 0.05), (0, 1.0, 0.01, 1.0)])
def test_every_step_chooses_what_eager_attention_says(adapter, anchor, tau, lo, hi):
    """An eager full pass over the same tokens gives each step's attention at the anchor layer. It must give the
    policy's mass, count and kept set, although the policy ran with later layers masked."""
    for inp, sp, P in _prompts(adapter, 3):
        vs, ve = sp.start, sp.end
        n_vis = ve - vs
        pol = VisionPulse((vs, ve), P, anchor_layer=anchor, tau=tau, keep_min=lo, keep_max=hi)
        pol.record_sets = True
        toks, _, _ = _gen(adapter, inp, pol)
        att = _eager_probs(adapter, inp, toks, anchor)
        assert len(pol.counts) == toks.numel() - 1 >= 1
        for s in range(1, toks.numel()):
            a = att[:, P - 1 + s, :P + s]                                      # [heads, keys up to this query]
            score = a[:, vs:ve].mean(0)
            hot = a.clamp_min(0) ** (1.0 / tau)                                # exp(z / tau) up to one constant
            mass = float((hot[:, vs:ve].sum(-1) / hot.sum(-1)).max())
            assert pol.masses[s - 1] == pytest.approx(mass, abs=MASS_TOL), s
            k = pol.counts[s - 1]
            want = min(max(round(mass * n_vis), pol.k_lo), pol.k_hi)
            near_half = abs((mass * n_vis) % 1.0 - 0.5) < MASS_TOL * n_vis
            assert abs(k - want) <= (1 if near_half else 0), (s, mass, k, want)
            chosen = pol.sets[s - 1]
            assert chosen.numel() == k == chosen.unique().numel()
            kth = float(torch.topk(score, k).values[-1])
            assert float(score[chosen].min()) >= kth * (1 - SCORE_RTOL), s     # a top k up to float32


@integration
@pytest.mark.parametrize("family", ["qwen3_vl", "glm4v"])
@pytest.mark.parametrize("model_seed", [1, 2])
def test_the_mass_matches_eager_attention_for_other_model_seeds(tmp_path_factory, family, model_seed):
    """The tolerance on the mass must hold for other random weights too, not only for the fixture's."""
    ad = _tiny(tmp_path_factory, family, model_seed)
    for inp, sp, P in _prompts(ad, 3):
        for anchor, tau in ((1, 0.1), (2, 0.4)):
            pol = VisionPulse((sp.start, sp.end), P, anchor_layer=anchor, tau=tau, keep_min=0.01, keep_max=1.0)
            toks, _, _ = _gen(ad, inp, pol)
            att = _eager_probs(ad, inp, toks, anchor)
            assert len(pol.masses) == toks.numel() - 1 >= 1
            for s in range(1, toks.numel()):
                hot = att[:, P - 1 + s, :P + s].clamp_min(0) ** (1.0 / tau)
                mass = float((hot[:, sp.start:sp.end].sum(-1) / hot.sum(-1)).max())
                assert pol.masses[s - 1] == pytest.approx(mass, abs=MASS_TOL), (anchor, tau, s)


@integration
def test_the_selection_varies_between_steps_somewhere(adapter):
    """The eager comparison above would be weak if every step chose the same tokens."""
    changed = 0
    for inp, sp, P in _prompts(adapter, 3):
        pol = VisionPulse((sp.start, sp.end), P, anchor_layer=2, tau=0.4, keep_min=0.01, keep_max=1.0)
        pol.record_sets = True
        _gen(adapter, inp, pol)
        changed += sum(not torch.equal(a, b) for a, b in zip(pol.sets, pol.sets[1:]))
    assert changed > 0


def _from_row_hide(positions, row_from, first_layer):
    """Hide the keys at `positions` from every query at position row_from or later, from first_layer on."""
    def hide(layer, qpos, L):
        if layer < first_layer:
            return None
        h = torch.zeros(qpos.numel(), L, dtype=torch.bool)
        h[(qpos >= row_from).nonzero().flatten()[:, None], positions[None]] = True
        return h
    return hide


@integration
@pytest.mark.parametrize("from_step", [1, 3])
def test_image_off_equals_the_float64_reference(adapter, from_step):
    for inp, sp, P in _prompts(adapter, 2):
        floor = _floor(adapter, inp)
        base_t, base_l, _ = _gen(adapter, inp)
        pol = ImageOff((sp.start, sp.end), P, from_layer=2, from_step=from_step)
        toks, lg, _ = _gen(adapter, inp, pol)
        image, row = torch.arange(sp.start, sp.end), P - 1 + from_step
        err = _rel(lg, _reference(adapter, inp, toks, _from_row_hide(image, row, 2)))
        assert err <= 8 * floor and torch.equal(lg[:from_step], base_l[:from_step])
        assert pol.visible == [1.0] * from_step + [0.0] * (toks.numel() - from_step)
        for row_from, layer in ((row, 1), (row, 3), (row - 1, 2), (row + 1, 2)):
            other = _from_row_hide(image, row_from, layer)
            assert _rel(lg, _reference(adapter, inp, toks, other)) > 8 * floor, (row_from, layer)


# (k_layer, rank_layer, from_step). (2, 2, 1) is E030's q-oncek and (2, 2, None) its q-prefillk and E029's FastV
# arms. (3, 2, None) is the form of E029's fallback, which ranks one layer below the first pruned one.
@integration
@pytest.mark.parametrize("k_layer, rank_layer, from_step", [
    (2, 2, 1), (2, 2, 3), (3, 2, 1), (2, 2, None), (3, 2, None)])
def test_fastv_arms_equal_the_float64_reference(adapter, k_layer, rank_layer, from_step):
    for inp, sp, P in _prompts(adapter, 2):
        floor = _floor(adapter, inp)
        vs, ve = sp.start, sp.end
        base_t, base_l, _ = _gen(adapter, inp)
        pol = FastV((vs, ve), P, 0.2, k_layer=k_layer, from_step=from_step, rank_layer=rank_layer)
        toks, lg, _ = _gen(adapter, inp, pol)
        score = _eager_probs(adapter, inp, inp["input_ids"].new_zeros(0), rank_layer)[:, P - 1, vs:ve].mean(0)
        chosen = torch.nonzero(pol.keep).flatten()
        assert chosen.numel() == pol.keep_n
        assert float(score[chosen].min()) >= float(torch.topk(score, pol.keep_n).values[-1]) * (1 - SCORE_RTOL)

        dropped = vs + torch.nonzero(~pol.keep).flatten()
        row = 0 if from_step is None else P - 1 + from_step
        err = _rel(lg, _reference(adapter, inp, toks, _from_row_hide(dropped, row, k_layer)))
        assert err <= 8 * floor, (err, floor)
        others = [(row, k_layer - 1)]
        if k_layer + 1 < 4:
            others.append((row, k_layer + 1))
        if from_step is None:
            others.append((P, k_layer))                                    # the prompt left unpruned
        else:
            others += [(row - 1, k_layer), (row + 1, k_layer), (0, k_layer)]
            assert torch.equal(lg[:from_step], base_l[:from_step])         # the steps before it are the full model
        for row_from, layer in others:
            other = _from_row_hide(dropped, row_from, layer)
            assert _rel(lg, _reference(adapter, inp, toks, other)) > 8 * floor, (row_from, layer)


@integration
def test_fastv_ranking_and_pruning_at_one_layer(adapter):
    """rank_layer = k_layer = 2: the kept set is the top of the last prompt token's unmasked attention at layer 2,
    and decoding equals the reference that hides the rest from layer 2 on."""
    differs = 0
    for inp, sp, P in _prompts(adapter, 3):
        floor = _floor(adapter, inp)
        vs, ve = sp.start, sp.end
        prompt_only = inp["input_ids"].new_zeros(0)
        sets = {}
        for rank_layer, k_layer in ((2, 2), (None, 2)):
            pol = FastV((vs, ve), P, 0.2, k_layer=k_layer, rank_layer=rank_layer)
            toks, lg, _ = _gen(adapter, inp, pol)
            layer = k_layer if rank_layer is not None else k_layer - 1
            a = _eager_probs(adapter, inp, prompt_only, layer)[:, P - 1, :P]
            score = a[:, vs:ve].mean(0)
            chosen = torch.nonzero(pol.keep).flatten()
            assert chosen.numel() == pol.keep_n == round(0.2 * (ve - vs))
            assert float(score[chosen].min()) >= float(torch.topk(score, pol.keep_n).values[-1]) * (1 - SCORE_RTOL)
            vis_hidden = torch.zeros(P + toks.numel(), dtype=torch.bool)
            vis_hidden[vs:ve] = ~pol.keep

            def hide(layer, qpos, L):
                return vis_hidden[:L][None].expand(qpos.numel(), -1) if layer >= 2 else None
            assert _rel(lg, _reference(adapter, inp, toks, hide)) <= 8 * floor
            sets[layer] = chosen.tolist()
        differs += sets[1] != sets[2]
    assert differs > 0                                                          # the ranking layer matters


# ----------------------------------------------------------------------------- the runner end to end

def _items(n=2):
    from cuekeep.data.synthetic import load_synthetic
    items = load_synthetic({"n": n, "size": (352, 288)})
    for it in items:
        it["row_extra"] = {"dataset": "synthetic"}
    return items


def _score(item, text):
    return {"pred": text[-3:], "correct": False}


def _run(adapter, root, name, cfg, items):
    from cuekeep.conditions.runner import run_condition
    from cuekeep.tracking import Run
    cfg = {**cfg, "condition": name}
    with Run("E999-pytest", cfg, name=name, root=root) as run:
        s = run_condition(cfg, run, items, _score, adapter=adapter)
        run.finish(s)
    rows = [json.loads(l) for l in (run.dir / "results.jsonl").read_text().splitlines()]
    steps = []
    if (run.dir / "steps.jsonl.gz").exists():
        with gzip.open(run.dir / "steps.jsonl.gz", "rt") as fh:
            steps = [json.loads(l) for l in fh]
    return run.dir, rows, steps


@integration
def test_runner_runs_visionpulse_and_the_arms_matched_to_it(adapter, tmp_path):
    conditions = {
        "vp": {"kind": "visionpulse", "anchor_layer": 2, "tau": 0.4, "keep_min": 0.01, "keep_max": 1.0},
        "stepk": {"kind": "visionpulse", "anchor_layer": 2, "keep_from_run": "vp"},
        "oncek": {"kind": "fastv", "k_layer": 2, "rank_layer": 2, "from_step": 1, "keep_from_run": "vp"},
        "prefillk": {"kind": "fastv", "k_layer": 2, "rank_layer": 2, "keep_from_run": "vp"},
        "none": {"kind": "image_off", "from_layer": 2}}
    cfg = {"conditions": conditions, "seed": 0}
    items = _items()
    d, vp, steps = _run(adapter, tmp_path, "vp", cfg, items)
    share = {}
    for r, s in zip(vp, steps):
        T = r["output_tokens"]
        assert r["vp_steps"] == T - 1 == len(s["vp_counts"]) == len(s["vp_masses"]) and T > 1
        assert r["vp_share"] == pytest.approx(sum(s["vp_counts"]) / (T - 1) / r["visual_tokens"], abs=1e-6)
        assert (r["vp_anchor_layer"], r["vp_tau"], r["vp_keep_max"]) == (2, 0.4, 1.0) and "kept_tokens" not in r
        assert s["visible"][0] == 1.0
        assert s["visible"][1:] == [pytest.approx(k / r["visual_tokens"], abs=1e-4) for k in s["vp_counts"]]
        assert r["visible_visual_frac"] == pytest.approx(sum(s["visible"]) / T, abs=1e-4)
        share[r["id"]] = r["vp_share"]
    rc = json.loads((d / "run_config.json").read_text())
    assert rc["n_text_layers"] == 4 and rc["sampling"] is None and rc["condition"]["start_layer"] == 2

    _, stepk, ssteps = _run(adapter, tmp_path, "stepk", cfg, items)
    _, oncek, _ = _run(adapter, tmp_path, "oncek", cfg, items)
    _, prefillk, _ = _run(adapter, tmp_path, "prefillk", cfg, items)
    for r, s, o, p in zip(stepk, ssteps, oncek, prefillk):
        k = max(1, round(share[r["id"]] * r["visual_tokens"]))
        assert set(s["vp_counts"]) == {k} and o["kept_tokens"] == p["kept_tokens"] == k
        assert r["keep_ratio_item"] == o["keep_ratio_item"] == p["keep_ratio_item"] == share[r["id"]]
        assert o["pruned_from_step"] == 1 and "pruned_from_step" not in p
    _, again, _ = _run(adapter, tmp_path, "stepk", cfg, items)          # a finished run resumes without complaint
    assert again == stepk

    _, none, nsteps = _run(adapter, tmp_path, "none", cfg, items)
    for r, s in zip(none, nsteps):
        assert s["visible"] == [1.0] + [0.0] * (r["output_tokens"] - 1)


@integration
@pytest.mark.parametrize("spec", [
    {"kind": "visionpulse"}, {"kind": "visionpulse", "anchor_layer": 2, "start_layer": 4},
    {"kind": "fastv", "keep_ratio": 0.5, "k_layer": 4}, {"kind": "image_off", "from_layer": 4}])
def test_runner_refuses_a_layer_the_model_does_not_have(qwen, tmp_path, spec):
    with pytest.raises(ValueError, match="outside the model's 4 text layers"):
        _run(qwen, tmp_path, "c", {"conditions": {"c": spec}, "seed": 0}, _items(1))


@integration
def test_sampling_needs_the_config_to_allow_it_and_is_paired_by_item_seed(qwen, tmp_path, monkeypatch):
    from cuekeep.tracking.records import read_jsonl_gz
    from cuekeep.tracking.run import RunConfigChanged
    monkeypatch.setitem(qwen.cfg, "decoding", "sample")
    monkeypatch.setitem(qwen.cfg, "temperature", 0.7)
    conditions = {"full": {"kind": "full"},
                  "all": {"kind": "visionpulse", "anchor_layer": 2, "keep_min": 1.0, "keep_max": 1.0}}
    items = _items()
    with pytest.raises(ValueError, match="allow_sampling"):
        _run(qwen, tmp_path, "full", {"conditions": conditions, "seed": 0}, items)
    cfg = {"conditions": conditions, "seed": 0, "allow_sampling": True}
    d_full, _, _ = _run(qwen, tmp_path / "a", "full", cfg, items)
    d_all, _, _ = _run(qwen, tmp_path / "a", "all", cfg, items)
    full = read_jsonl_gz(d_full / "tokens.jsonl.gz")[0]
    assert full == read_jsonl_gz(d_all / "tokens.jsonl.gz")[0]     # same seeds, same logits, same draws
    rc = json.loads((d_full / "run_config.json").read_text())
    assert rc["decoding"] == "sample" and rc["sampling"]["temperature"] == 0.7
    assert set(rc["sampling"]) == {"temperature", "top_p", "top_k", "repetition_penalty"}
    d_seed, _, _ = _run(qwen, tmp_path / "b", "full", {**cfg, "seed": 1}, items)
    assert full != read_jsonl_gz(d_seed / "tokens.jsonl.gz")[0]
    monkeypatch.setitem(qwen.cfg, "temperature", 0.9)
    with pytest.raises(RunConfigChanged, match="sampling"):
        _run(qwen, tmp_path / "a", "full", cfg, items)


def _spy_on_seeds(adapter, monkeypatch):
    """Record the seed of every adapter.generate call."""
    seeds, inner = [], adapter.generate

    def generate(inputs, seed=None, **kw):
        seeds.append(seed)
        return inner(inputs, seed=seed, **kw)
    monkeypatch.setattr(adapter, "generate", generate)
    return seeds


@integration
@pytest.mark.parametrize("seed", [0, 3])
def test_runner_seeds_each_item_by_its_place_in_the_sample(qwen, tmp_path, monkeypatch, seed):
    seeds = _spy_on_seeds(qwen, monkeypatch)
    _run(qwen, tmp_path, "full", {"conditions": {"full": {"kind": "full"}}, "seed": seed}, _items(3))
    assert seeds == [seed * 1_000_003 + j for j in range(3)]


@integration
def test_a_resumed_sampled_run_draws_the_tokens_of_an_unbroken_one(qwen, tmp_path, monkeypatch):
    from cuekeep.tracking.records import read_jsonl_gz
    monkeypatch.setitem(qwen.cfg, "decoding", "sample")
    monkeypatch.setitem(qwen.cfg, "temperature", 0.7)
    cfg = {"conditions": {"vp": {"kind": "visionpulse", "anchor_layer": 2}}, "seed": 0, "allow_sampling": True}
    items = _items(3)
    d, rows, _ = _run(qwen, tmp_path, "vp", cfg, items)
    unbroken = read_jsonl_gz(d / "tokens.jsonl.gz")[0]
    assert len({tuple(r["tokens"]) for r in unbroken}) == 3
    lines = (d / "results.jsonl").read_text().splitlines(keepends=True)
    (d / "results.jsonl").write_text(lines[0])                     # as if the run had died after its first item
    seeds = _spy_on_seeds(qwen, monkeypatch)
    _, again, _ = _run(qwen, tmp_path, "vp", cfg, items)
    assert seeds == [1, 2] and [r["attempt"] for r in again] == [1, 2, 2]
    assert read_jsonl_gz(d / "tokens.jsonl.gz")[0] == unbroken
    assert [r["vp_share"] for r in again] == [r["vp_share"] for r in rows]


@integration
def test_runner_records_the_settings_a_condition_states(qwen, tmp_path):
    spec = {"kind": "visionpulse", "anchor_layer": 1, "start_layer": 2, "tau": 0.23, "keep_min": 0.2, "keep_max": 0.6}
    _, rows, steps = _run(qwen, tmp_path, "vp", {"conditions": {"vp": spec}, "seed": 0}, _items(2))
    for r, s in zip(rows, steps):
        assert {k: r[f"vp_{k}"] for k in ("anchor_layer", "start_layer", "tau", "keep_min", "keep_max")} == \
            {k: v for k, v in spec.items() if k != "kind"}
        lo, hi = round(0.2 * r["visual_tokens"]), round(0.6 * r["visual_tokens"])
        assert s["vp_counts"] and all(lo <= k <= hi for k in s["vp_counts"])


@integration
def test_sample_mode_passes_top_p_and_top_k_and_needs_a_temperature(qwen, monkeypatch):
    inp, _, P = _prompts(qwen, 1)[0]
    greedy = qwen.generate(inp, seed=0)["token_ids"]
    monkeypatch.setitem(qwen.cfg, "decoding", "sample")
    with pytest.raises(ValueError, match="temperature"):
        qwen.generate(inp, seed=0)
    monkeypatch.setitem(qwen.cfg, "temperature", 0.7)
    drawn = qwen.generate(inp, seed=0)["token_ids"]
    assert not torch.equal(drawn, greedy) and torch.equal(drawn, qwen.generate(inp, seed=0)["token_ids"])
    monkeypatch.setitem(qwen.cfg, "top_k", 1)                       # one candidate: sampling becomes greedy
    assert torch.equal(qwen.generate(inp, seed=0)["token_ids"], greedy)
    monkeypatch.setitem(qwen.cfg, "top_k", None)
    monkeypatch.setitem(qwen.cfg, "top_p", 1e-6)                    # the same for a tiny nucleus
    assert torch.equal(qwen.generate(inp, seed=0)["token_ids"], greedy)
