"""The "where vs what" conditions on the tiny random Qwen3-VL (E016 to E020). A kept set fixed before the prefill
is masked exactly as FastV masks, DivPrune reads the projector output, and Downsample feeds the target grid."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

pytestmark = pytest.mark.integration
N = 12


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    from cuekeep.models import get_adapter
    from cuekeep.testing.tiny_qwen3vl import build
    try:
        d = build(tmp_path_factory.mktemp("tiny_qwen3vl_ww"))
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
    return s, inp, sp, int(inp["input_ids"].shape[1])


def _decode(adapter, inp, policy=None):
    from cuekeep.conditions import VisualKeyMasking
    with torch.inference_mode(), VisualKeyMasking(adapter.model, policy):
        out = adapter.model.generate(**inp, max_new_tokens=N, min_new_tokens=N, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, return_dict_in_generate=True, output_logits=True)
    return out.sequences[0, inp["input_ids"].shape[1]:].tolist(), torch.stack(out.logits)[:, 0]


def test_a_fixed_set_equal_to_fastv_s_reproduces_fastv(adapter, prompt):
    from cuekeep.conditions.masking import FastV, KeepSet
    _, inp, sp, P = prompt
    f = FastV((sp.start, sp.end), P, 0.25, 2)
    ids_f, lg_f = _decode(adapter, inp, f)
    k = KeepSet((sp.start, sp.end), P, f.keep.clone(), k_layer=2)
    ids_k, lg_k = _decode(adapter, inp, k)
    assert ids_k == ids_f
    assert torch.equal(lg_k, lg_f)                     # the same masks through the same kernels: bit for bit
    assert k.summary()["visible_visual_frac"] == pytest.approx(f.summary()["visible_visual_frac"])


def test_keeping_every_token_is_the_full_model(adapter, prompt):
    from cuekeep.conditions.masking import KeepSet
    _, inp, sp, P = prompt
    ids_0, lg_0 = _decode(adapter, inp, None)
    ids_k, lg_k = _decode(adapter, inp, KeepSet((sp.start, sp.end), P, torch.ones(sp.num_tokens, dtype=torch.bool)))
    assert ids_k == ids_0 and torch.equal(lg_k, lg_0)


def test_divprune_reads_the_projector_output(adapter, prompt):
    from cuekeep.conditions.masking import divprune_keep, keep_count
    from cuekeep.conditions.runner import build_policy, projector_output
    s, inp, sp, P = prompt
    feats = projector_output(adapter, inp)
    assert feats.shape == (sp.num_tokens, adapter.model.config.text_config.hidden_size)
    pol, _ = build_policy({"kind": "divprune", "keep_ratio": 0.25, "k_layer": 2}, s, sp, P, None, feats)
    assert int(pol.keep.sum()) == keep_count(sp.num_tokens, 0.25)
    assert torch.equal(pol.keep, divprune_keep(feats, keep_count(sp.num_tokens, 0.25)))
    with pytest.raises(ValueError):
        build_policy({"kind": "divprune", "keep_ratio": 0.25}, s, sp, P, None, None)


def test_downsample_feeds_the_target_grid_below_the_processor_floor(adapter, prompt):
    from cuekeep.conditions.runner import downsample_grid, downsample_image
    s, _, sp, _ = prompt
    factor = int(adapter.model.config.vision_config.patch_size) * int(adapter.merge)
    img, target = downsample_image(s["image"], sp.grid_h, sp.grid_w, 0.25, factor)
    assert target == downsample_grid(sp.grid_h, sp.grid_w, 0.25) and img.size == (target[1] * factor, target[0] * factor)
    size = adapter.processor.image_processor.size
    floor = min(int(size["shortest_edge"]), img.size[0] * img.size[1])
    inp = adapter.build_inputs(img, s["question"], images_kwargs={"size": {"shortest_edge": floor,
                                                                           "longest_edge": int(size["longest_edge"])}})
    (sp2,) = adapter.visual_spans(inp)
    assert (sp2.grid_h, sp2.grid_w) == target
