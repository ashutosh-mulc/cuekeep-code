"""The 2026-12-22 mask policies: FastVCutoff (E022), RegionWindow and QuestionBlock (E015 Amendment 2).

Unit tests of the hidden specs (no model), then on the tiny random Qwen3-VL (CPU, float32): a teacher-forced pass
under each policy equals greedy decoding under it step for step, and what comes before a policy's change is left
exactly as it was."""
import pytest

torch = pytest.importorskip("torch")

from cuekeep.conditions.masking import FastV, FastVCutoff, QuestionBlock, RegionMask, RegionWindow  # noqa: E402

VIS, P = (3, 13), 20          # 10 visual tokens at positions 3..12. The prompt rows are 0..19 and step s is row 19 + s


def _rows_hidden(spec, rows, n_vis=10):
    """bool [len(rows), n_vis] from a HiddenSpec, for the query rows `rows` (None means nothing is hidden)."""
    out = torch.zeros(len(rows), n_vis, dtype=torch.bool)
    if spec is None:
        return out
    row_from, hid, first = spec
    for k, r in enumerate(rows):
        if r < row_from:
            continue
        out[k] = hid[r - row_from] if hid.dim() == 2 else hid[VIS[0]:VIS[1]]
    return out


def _fastv_with(keep):
    """A FastV-family policy given a kept set directly (no prefill ranking)."""
    def set_keep(pol):
        k = torch.zeros(10, dtype=torch.bool)
        k[keep] = True
        pol.keep = k
        pol._set_active(k)
        return pol
    return set_keep


def test_fastv_cutoff_spec_before_across_and_after_the_cut():
    keep = [0, 4, 7]
    pol = _fastv_with(keep)(FastVCutoff(VIS, P, 0.3, cut_step=5))
    ref = _fastv_with(keep)(FastV(VIS, P, 0.3))
    rows = list(range(0, 30))
    # one call over every row (a teacher-forced pass), in a pruned layer and in a layer below K
    whole = _rows_hidden(pol.hidden(2, 0, 30, 30, "cpu"), rows)
    fast = _rows_hidden(ref.hidden(2, 0, 30, 30, "cpu"), rows)
    cut = P - 1 + 5
    assert torch.equal(whole[:cut], fast[:cut]) and bool(whole[cut:].all())
    low = _rows_hidden(pol.hidden(1, 0, 30, 30, "cpu"), rows)
    assert not bool(low[:cut].any()) and bool(low[cut:].all())
    # one-row decode calls: FastV's spec before the cut, the whole image after it
    assert torch.equal(_rows_hidden(pol.hidden(2, 22, 1, 23, "cpu"), [22]), fast[22:23])
    assert bool(_rows_hidden(pol.hidden(0, 24, 1, 25, "cpu"), [24]).all())
    assert pol.visible_fraction(4) == pytest.approx(0.3) and pol.visible_fraction(5) == 0.0
    with pytest.raises(ValueError):
        FastVCutoff(VIS, P, 0.3, cut_step=-1)


def test_region_window_returns_the_image():
    img = range(*VIS)
    pol = RegionWindow(VIS, P, img, from_step=2, to_step=5)
    rows = list(range(0, 30))
    got = _rows_hidden(pol.hidden(0, 0, 30, 30, "cpu"), rows)
    want = torch.zeros(30, dtype=torch.bool)
    want[P - 1 + 2:P - 1 + 5] = True
    assert torch.equal(got.all(1), want) and torch.equal(got.any(1), want)
    assert pol.hidden(0, P - 1 + 5, 1, P + 5, "cpu") is None                 # decode rows after the window
    assert bool(_rows_hidden(pol.hidden(0, P - 1 + 3, 1, P + 3, "cpu"), [P - 1 + 3]).all())
    assert [pol.visible_fraction(s) for s in (1, 2, 4, 5)] == [1.0, 0.0, 0.0, 1.0]
    one_layer = RegionWindow(VIS, P, img, 2, 5, layers=[1])
    assert one_layer.hidden(0, 0, 30, 30, "cpu") is None and one_layer.hidden(1, 0, 30, 30, "cpu") is not None
    with pytest.raises(ValueError):
        RegionWindow(VIS, P, img, 4, 4)


@pytest.mark.parametrize("from_step", [None, 0, 4])
def test_question_block_hides_the_prompt_text_after_the_image(from_step):
    pol = QuestionBlock(VIS, P, from_step)
    rows = list(range(0, 30))
    got = _rows_hidden(pol.hidden(5, 0, 30, 30, "cpu"), rows).all(1)
    want = torch.zeros(30, dtype=torch.bool)
    want[VIS[1]:P - 1] = True                                                 # rows 13..18: text after the image
    if from_step is not None:
        want[P - 1 + from_step:] = True
    assert torch.equal(got, want)
    for r in range(P - 1, 30):                                                # decode calls one row at a time
        spec = pol.hidden(5, r, 1, r + 1, "cpu")
        assert (spec is not None) == bool(want[r])
    assert pol.hidden(5, 0, VIS[1], VIS[1], "cpu") is None                    # rows up to the image's end: untouched
    with pytest.raises(ValueError):
        QuestionBlock((3, 19), P)                                             # no text between the image and step 0


# ----------------------------------------------------------------------------- the tiny model

N = 16


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    pytest.importorskip("transformers")
    from cuekeep.models import get_adapter
    from cuekeep.testing.tiny_qwen3vl import build
    try:
        d = build(tmp_path_factory.mktemp("tiny_qwen3vl_policies"))
    except Exception as e:
        pytest.skip(f"cannot build the tiny model: {type(e).__name__}: {e}")
    return get_adapter({"family": "qwen3_vl", "id": str(d), "dtype": "float32", "device_map": "cpu",
                        "max_new_tokens": N, "decoding": "greedy"}, "cpu").load()


@pytest.fixture(scope="module")
def prompt(adapter):
    from cuekeep.data.synthetic import load_synthetic
    s = load_synthetic({"n": 1, "size": (352, 288)})[0]
    inp = adapter.build_inputs(s["image"], s["question"])
    (sp,) = adapter.visual_spans(inp)
    return inp, sp, int(inp["input_ids"].shape[1])


def _decode(adapter, inp, policy=None):
    from cuekeep.conditions import VisualKeyMasking
    with torch.inference_mode(), VisualKeyMasking(adapter.model, policy):
        out = adapter.model.generate(**inp, max_new_tokens=N, min_new_tokens=N, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, return_dict_in_generate=True, output_logits=True)
    return out.sequences[0, inp["input_ids"].shape[1]:].tolist(), torch.stack(out.logits)[:, 0]


def _tf_logits(adapter, inp, ids, policy=None):
    from cuekeep.analysis.teacher_forced import final_hidden, tf_kwargs
    h = final_hidden(adapter.model, tf_kwargs(inp, ids), inp["input_ids"].shape[1], len(ids), policy)
    with torch.no_grad():
        return adapter.model.lm_head(h)


def _close(a, b):
    """float32 on the CPU: one row at a time and all rows at once sum in different orders (round-off only)."""
    return torch.allclose(a, b, rtol=1e-4, atol=1e-4 * float(b.abs().max()))


def _make(name, sp, P_):
    vis, img = (sp.start, sp.end), range(sp.start, sp.end)
    return {
        "fastv-cut@0": lambda: FastVCutoff(vis, P_, 0.3, 0),
        "fastv-cut@5": lambda: FastVCutoff(vis, P_, 0.3, 5),
        "window@3-7": lambda: RegionWindow(vis, P_, img, 3, 7),
        "window@0-4": lambda: RegionWindow(vis, P_, img, 0, 4),
        "window@2-6/layers1-2": lambda: RegionWindow(vis, P_, img, 2, 6, layers=[1, 2]),
        "qblock": lambda: QuestionBlock(vis, P_),
        "qblock+img@0": lambda: QuestionBlock(vis, P_, 0),
        "qblock+img@6": lambda: QuestionBlock(vis, P_, 6),
    }[name]


@pytest.mark.integration
@pytest.mark.parametrize("name", ["fastv-cut@0", "fastv-cut@5", "window@3-7", "window@0-4", "window@2-6/layers1-2",
                                  "qblock", "qblock+img@0", "qblock+img@6"])
def test_teacher_forced_pass_matches_decoding(adapter, prompt, name):
    inp, sp, P_ = prompt
    make = _make(name, sp, P_)
    ids, dec = _decode(adapter, inp, make())
    tf = _tf_logits(adapter, inp, ids, make())
    assert _close(tf, dec), (tf - dec).abs().max()
    assert tf.argmax(-1).tolist() == ids


@pytest.mark.integration
def test_what_comes_before_each_change_is_untouched(adapter, prompt):
    inp, sp, P_ = prompt
    vis, img = (sp.start, sp.end), range(sp.start, sp.end)
    ids_f, fv = _decode(adapter, inp, FastV(vis, P_, 0.3))
    ids_c, cut = _decode(adapter, inp, FastVCutoff(vis, P_, 0.3, 5))
    assert torch.equal(cut[:5], fv[:5]) and ids_c[:5] == ids_f[:5]          # bit for bit before the cut
    ids_n, never = _decode(adapter, inp, FastVCutoff(vis, P_, 0.3, N + 10))
    assert torch.equal(never, fv) and ids_n == ids_f                        # a cut after the trace is FastV
    ids_u, un = _decode(adapter, inp)
    ids_m, from3 = _decode(adapter, inp, RegionMask(vis, P_, img, 3))
    ids_w, win = _decode(adapter, inp, RegionWindow(vis, P_, img, 3, 7))
    assert torch.equal(win[:3], un[:3])                                     # before the window: the unmasked model
    assert ids_w[:7] == ids_m[:7] and torch.equal(win[3:7], from3[3:7])     # inside it: hidden from 3, exactly
    # after it the image is back: the teacher-forced logits leave the hidden-from-3 ones
    tf_win = _tf_logits(adapter, inp, ids_m, RegionWindow(vis, P_, img, 3, 7))
    tf_m = _tf_logits(adapter, inp, ids_m, RegionMask(vis, P_, img, 3))
    assert _close(tf_win[:7], tf_m[:7]) and not _close(tf_win[7:], tf_m[7:])
    # the question block changes step 0 already (the prompt text no longer read the image)
    tf_q = _tf_logits(adapter, inp, ids_u, QuestionBlock(vis, P_))
    tf_u = _tf_logits(adapter, inp, ids_u)
    assert float((tf_q[0] - tf_u[0]).abs().max()) > 1e-4
