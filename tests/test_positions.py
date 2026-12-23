"""E027: renumbering the position ids of FastV's kept image tokens.

The layout is checked on small made up grids. The rest runs on tiny random Qwen3-VL and GLM-4.1V models: the
renumbering changes the ids it says it changes, changes nothing when the new layout equals the old one, and gives
the same result when decoding token by token as in one teacher forced pass."""
import pytest

torch = pytest.importorskip("torch")

from cuekeep.conditions.positions import renumbered  # noqa: E402
from cuekeep.eval.answer_format import plain_text  # noqa: E402


def test_layouts_on_a_small_grid():
    keep = torch.zeros(3, 6, dtype=torch.bool)
    keep[0, 1] = keep[0, 4] = keep[2, 0] = keep[2, 3] = keep[2, 5] = True        # row 1 keeps nothing
    rel, offset, info = renumbered(keep, 3, 6, "renum_seq")
    assert rel.tolist() == [[0, 1, 2, 3, 4]] * 3 and offset == 5 - 6
    rel, offset, info = renumbered(keep, 3, 6, "renum_grid")
    assert rel.tolist() == [[0] * 5, [0, 0, 1, 1, 1], [0, 1, 0, 1, 2]]
    assert (info["packed_rows"], info["packed_cols"], offset) == (2, 3, 3 - 6)
    rel, offset, _ = renumbered(keep, 3, 6, "shift_only")
    assert rel.tolist() == [[0] * 5, [0, 0, 2, 2, 2], [1, 4, 0, 3, 5]] and offset == -1
    with pytest.raises(ValueError):
        renumbered(keep, 3, 6, "compact")


def test_glm_answers_are_made_readable_and_others_are_left_alone():
    glm = "<think>x</think>\n<answer>It is at <|begin_of_box|>[[10, 20, 30, 40]]<|end_of_box|></answer>"
    assert plain_text(glm, "glm") == "<think>x</think>\nIt is at \\boxed{[10, 20, 30, 40]}"
    assert plain_text("<|begin_of_box|>(1,2,3,4)<|end_of_box|>", "glm") == "\\boxed{[1, 2, 3, 4]}"
    assert plain_text("<answer><|begin_of_box|>red bus<|end_of_box|></answer>", "glm") == "\\boxed{red bus}"
    assert plain_text(glm) == glm and plain_text(glm, None) == glm


# ----------------------------------------------------------------------------- on tiny models

FAMILIES = ("qwen3_vl", "glm4v")


@pytest.fixture(scope="module", params=FAMILIES)
def adapter(request, tmp_path_factory):
    pytest.importorskip("transformers")
    from cuekeep.models import get_adapter
    from cuekeep.testing import tiny_glm4v, tiny_qwen3vl
    build = {"qwen3_vl": tiny_qwen3vl.build, "glm4v": tiny_glm4v.build}[request.param]
    try:
        path = build(tmp_path_factory.mktemp(f"tiny_{request.param}_pos"))
    except Exception as e:
        pytest.skip(f"cannot build the tiny model: {type(e).__name__}: {e}")
    return get_adapter({"family": request.param, "id": str(path), "dtype": "float32", "device_map": "cpu",
                        "max_new_tokens": 12, "decoding": "greedy"}, "cpu").load()


@pytest.fixture(scope="module")
def prompt(adapter):
    from cuekeep.data.synthetic import load_synthetic
    s = load_synthetic({"n": 1, "size": (448, 288)})[0]
    inp = adapter.build_inputs(s["image"], s["question"])
    (sp,) = adapter.visual_spans(inp)
    assert sp.grid_h != sp.grid_w                          # so that a swapped row and column would show
    return inp, sp, int(inp["input_ids"].shape[1])


def _run(adapter, inp, sp, P, keep_ratio=0.25, mode=None, full_ids=None, record=None):
    """Greedy decoding, or one teacher forced pass over full_ids, under FastV and optionally renumbering.
    Returns the generated tokens (None when teacher forced), the logits of each decode step and the renumbering."""
    from contextlib import nullcontext

    from cuekeep.analysis.capture import pad_like_input_ids
    from cuekeep.conditions import FastV, VisualKeyMasking
    from cuekeep.conditions.positions import Repositioner
    pol = FastV((sp.start, sp.end), P, keep_ratio)
    rep = Repositioner(adapter.model, pol, sp, mode, 2) if mode else None
    with torch.inference_mode(), VisualKeyMasking(adapter.model, pol), (rep or nullcontext()):
        if record is not None:
            handle = rep.layers[2].register_forward_hook(
                lambda m, a, kw, out: record.append(kw["position_embeddings"]), with_kwargs=True)
        if full_ids is None:
            out = adapter.model.generate(**inp, max_new_tokens=12, min_new_tokens=12, do_sample=False,
                                         temperature=None, top_p=None, top_k=None, return_dict_in_generate=True,
                                         output_logits=True)
            tokens, logits = out.sequences[0, P:], torch.stack(out.logits)[:, 0]
        else:
            kw = pad_like_input_ids(dict(inp), full_ids)
            tokens, logits = None, adapter.model(**kw, use_cache=False).logits[0, P - 1:]
        if record is not None:
            handle.remove()
    return tokens, logits, rep


def _close(a, b):
    """float32 on the CPU: decoding and teacher forcing sum in different orders, so they agree to round-off."""
    return torch.allclose(a, b, rtol=1e-4, atol=1e-4 * float(b.abs().max()))


def test_a_layout_equal_to_the_original_changes_nothing(adapter, prompt):
    """With every token kept, the packed grid is the original grid, so renum_grid must reproduce the model exactly."""
    inp, sp, P = prompt
    base_t, base_l, _ = _run(adapter, inp, sp, P, keep_ratio=1.0)
    t, l, rep = _run(adapter, inp, sp, P, keep_ratio=1.0, mode="renum_grid")
    assert rep.info["text_offset"] == 0
    assert torch.equal(t, base_t) and torch.equal(l, base_l)


def test_the_ids_that_reach_the_layers(adapter, prompt):
    """The rotation a pruned layer receives is the one of the renumbered ids, written out here by hand."""
    inp, sp, P = prompt
    for mode in ("renum_seq", "renum_grid", "shift_only"):
        got = []
        _, _, rep = _run(adapter, inp, sp, P, mode=mode, record=got)
        keep = rep.policy.keep.cpu()
        idx = torch.nonzero(keep).flatten()
        rel, offset, _ = renumbered(keep, sp.grid_h, sp.grid_w, mode)
        side = max(sp.grid_h, sp.grid_w)
        assert offset == (rep.info["text_offset"]) and (mode == "renum_grid" or offset == len(idx) - side)
        ids = torch.arange(P).repeat(3, 1, 1)                     # text before the image keeps 0, 1, 2, ...
        s = sp.start
        grid = torch.arange(sp.num_tokens)
        ids[:, 0, sp.start:sp.end] = torch.stack([torch.full_like(grid, s), s + grid // sp.grid_w,
                                                  s + grid % sp.grid_w])
        ids[:, 0, sp.start + idx] = s + rel
        ids[:, 0, sp.end:] = s + side + offset + torch.arange(P - sp.end)
        want = rep.rotary.forward(torch.zeros(1, P, 1), ids)
        assert torch.equal(got[0][0], want[0]) and torch.equal(got[0][1], want[1])
        assert len(got) == 12                                     # the prefill and 11 decode steps
        for step, (cos, sin) in enumerate(got[1:]):               # decode step k sits at token position P + k
            one = torch.full((3, 1, 1), s + side + offset + (P - sp.end) + step)
            want = rep.rotary.forward(torch.zeros(1, 1, 1), one)
            assert torch.equal(cos, want[0]) and torch.equal(sin, want[1])


def test_fastv_hides_tokens_in_this_family(adapter, prompt):
    """The mask under the renumbering works on both families: it changes the output, and decoding under it matches a
    teacher forced pass."""
    inp, sp, P = prompt
    tokens, dec, _ = _run(adapter, inp, sp, P)
    _, everything, _ = _run(adapter, inp, sp, P, keep_ratio=1.0)
    assert not _close(dec[:1], everything[:1])
    _, tf, _ = _run(adapter, inp, sp, P, full_ids=torch.cat([inp["input_ids"], tokens[None]], 1))
    assert _close(tf[:tokens.numel()], dec) and tf[:tokens.numel()].argmax(-1).tolist() == tokens.tolist()


@pytest.mark.parametrize("mode", ["renum_seq", "renum_grid", "shift_only"])
def test_decoding_matches_teacher_forcing(adapter, prompt, mode):
    inp, sp, P = prompt
    tokens, dec, _ = _run(adapter, inp, sp, P, mode=mode)
    _, tf, _ = _run(adapter, inp, sp, P, mode=mode, full_ids=torch.cat([inp["input_ids"], tokens[None]], 1))
    tf = tf[:tokens.numel()]
    assert _close(tf, dec), float((tf - dec).abs().max())
    assert tf.argmax(-1).tolist() == tokens.tolist()
    plain_t, plain_l, _ = _run(adapter, inp, sp, P)          # and the renumbering does reach the output
    assert not _close(plain_l[:1], dec[:1])


# ----------------------------------------------------------------------------- the analysis, on made up runs

def test_box_shift_divergence_holm_and_markers():
    from cuekeep.eval.positions_analysis import box_shift, divergence, holm, markers
    # a 2 x 8 grid keeping columns 1 and 6 of row 1: packed they become row 0, columns 0 and 1
    assert box_shift([9, 14], [2, 8], [1, 2, 6, 7]) == [pytest.approx((1 - 6) / 8), pytest.approx((0 - 1) / 2)]
    assert box_shift([9, 14], [2, 8], [0, 1, 0, 8]) is None                       # the box keeps no token
    assert (divergence([1, 2, 3], [1, 2, 3]), divergence([1, 9, 3], [1, 2, 3]), divergence([1], [1, 2])) == (None, 1, 1)
    assert holm([0.01, 0.04, 0.03]) == [pytest.approx(0.03), pytest.approx(0.06), pytest.approx(0.06)]
    m = markers("Wait, I can\u2019t see it. Maybe the left one. Let me check.")
    assert (m["absent"], m["recheck"], m["hedge"], m["spatial"]) == (1, 2, 1, 1)


def test_the_analysis_on_made_up_runs(tmp_path):
    """Boxes under `grid` are moved by exactly the shift of the tokens, so the slope must be 1, and the flips must
    show up in the tables and in traces.md."""
    import numpy as np

    from cuekeep.eval.positions_analysis import accuracy, analyze_e027, box_shift
    from cuekeep.tracking.records import append_jsonl_gz
    rng = np.random.default_rng(0)
    h, w = 6, 10
    items = []
    for i in range(12):
        r0, c0 = int(rng.integers(0, 4)), int(rng.integers(0, 7))
        rect = [r0, r0 + 2, c0, c0 + 3]
        kept = sorted({r0 * w + c0 + 1, (r0 + 1) * w + c0 + 2, *rng.choice(h * w, 12, replace=False).tolist()})
        items.append((f"refcoco-{i}", [int(k) for k in kept], rect))
    rows, dirs = {}, {}
    for arm in ("orig", "orig-rerun", "grid"):
        key = f"qt-refcoco-{arm}"
        d = dirs[key] = tmp_path / key
        d.mkdir()
        rows[key] = []
        for n, (i, kept, rect) in enumerate(items):
            dx, dy = box_shift(kept, [h, w], rect) if arm == "grid" else (0.0, 0.0)
            box = [1000 * (0.6 + dx) - 50, 1000 * (0.6 + dy) - 50, 1000 * (0.6 + dx) + 50, 1000 * (0.6 + dy) + 50]
            right = not (arm == "grid" and n < 6)
            rows[key].append({"id": i, "correct": right, "score": float(right), "iou": float(right), "parsed": True,
                              "extracted_answer": "box", "gold": [0, 0, 1, 1], "output_tokens": 40 + n,
                              "hit_cap": False, "think_closed": True, "grid": [h, w], "key_rect": rect,
                              "box_rel": box, "gt_box_rel": [550, 550, 650, 650], "dataset": "refcoco"})
            text = "I see it on the left.</think> here" if right else "Wait, it is not visible.</think> there"
            append_jsonl_gz(d / "outputs.jsonl.gz", {"id": i, "text": text})
            append_jsonl_gz(d / "tokens.jsonl.gz", {"id": i, "tokens": [1, 2, 3] if right else [1, 7, 3]})
            append_jsonl_gz(d / "steps.jsonl.gz", {"id": i, "kept": kept, "seen_mass": {"1": [0.5], "18": [0.4, 0.2]},
                                                   "entropy": [1.0]})
    md, summary = analyze_e027(rows, {"id": "E027"}, dirs=dirs)
    line = {row.split("|")[1].strip(): row for row in md.split("Boxes:")[1].splitlines() if row.startswith("| ")}
    assert line["grid"].count("+1.00 [1.00, 1.00]") == 2                           # both axes
    grid_row = next(r for r in md.splitlines() if r.startswith("| grid | 12 |"))
    assert "-50.0 [" in grid_row and "layer 18" in md and "0.300" in grid_row
    assert "Mean IoU: orig 1.000, orig-rerun 1.000, grid 0.500." in md
    partial = {"score": 0.3, "correct": False}
    assert accuracy(partial) == 0.3 and accuracy({"score": None, "correct": True}) == 1.0
    traces = summary["_files"]["traces.md"]
    assert "right -> wrong" in traces and "Wait, it is not visible." in traces
    assert len(summary["_files"]["per_item.jsonl"].splitlines()) == 36
    assert summary["gate/pass"] is None
