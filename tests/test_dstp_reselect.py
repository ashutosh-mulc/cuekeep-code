"""DSTP's re-selection when its trigger fires (arXiv 2604.12358 v2, Eq. 6): the retained and the reserved tokens are
each softmaxed over their own keys (Eq. 4) and concatenated, not one softmax over all of them."""
import math

import pytest

torch = pytest.importorskip("torch")

from cuekeep.conditions.masking import DSTP, TeacherForcedDSTP, reselect_scores  # noqa: E402


class _Mod:
    def __init__(self, scaling):
        self.scaling = scaling


def _softmax(xs):
    z = [math.exp(x) for x in xs]
    return [v / sum(z) for v in z]


# retained tokens 0 and 1 score 2.0 and 1.9. The best reserved token (2) scores 1.8 and the others -5
LOGITS = [2.0, 1.9, 1.8, -5.0, -5.0, -5.0]


def _keys_and_query():
    k = torch.zeros(1, 6, 8)                                  # one head, orthogonal keys: logit of token j = q[j]
    for j in range(6):
        k[0, j, j] = 1.0
    q = torch.zeros(1, 8)
    q[0, :6] = torch.tensor(LOGITS)
    return q, k


def test_reselect_scores_softmaxes_each_set_on_its_own():
    q, k = _keys_and_query()
    keep = torch.tensor([True, True, False, False, False, False])
    want = _softmax(LOGITS[:2]) + _softmax(LOGITS[2:])        # computed here, not with the code under test
    got = reselect_scores(q, k, keep, 1.0)
    assert got.tolist() == pytest.approx(want, abs=1e-6)
    assert sorted(torch.topk(got, 2).indices.tolist()) == [0, 2]                    # a reserved token gets in
    joint = reselect_scores(q, k, keep, 1.0, "joint")
    assert joint.tolist() == pytest.approx(_softmax(LOGITS), abs=1e-6)
    assert sorted(torch.topk(joint, 2).indices.tolist()) == [0, 1]                  # nothing gets in
    with pytest.raises(ValueError, match="reselect"):
        reselect_scores(q, k, keep, 1.0, "other")


def test_reselect_scores_keeps_image_order_with_heads_and_shared_kv_heads():
    g = torch.Generator().manual_seed(3)
    q, k = torch.randn(4, 5, generator=g), torch.randn(2, 7, 5, generator=g)        # 4 query heads, 2 kv heads
    keep = torch.tensor([False, True, False, True, True, False, False])
    got = reselect_scores(q, k, keep, 0.7)
    for part in (keep, ~keep):
        idx = torch.nonzero(part).flatten().tolist()
        want = torch.stack([torch.softmax(0.7 * (k[h // 2][idx] @ q[h]), -1) for h in range(4)]).mean(0)
        assert torch.allclose(got[part], want, atol=1e-6)


def test_reselect_scores_with_nothing_reserved():
    q, k = _keys_and_query()
    got = reselect_scores(q, k, torch.ones(6, dtype=torch.bool), 1.0)
    assert got.tolist() == pytest.approx(_softmax(LOGITS), abs=1e-6)


@pytest.mark.parametrize("reselect,added", [("per_set", [2]), ("joint", [])])
def test_dstp_readmits_by_the_chosen_rule(reselect, added):
    P, vs, ve, d = 9, 1, 7, 8
    k = torch.zeros(1, 1, P, d)
    for j in range(6):
        k[0, 0, vs + j, j] = 1.0
    q = torch.zeros(1, 1, P, d)
    q[0, 0, P - 1, :2] = 4.0                                                        # prefill keeps tokens 0, 1
    pol = DSTP((vs, ve), P, keep_ratio=1 / 3, tau=1.01, window=3, reselect=reselect, apply_from="same")
    pol.observe(1, _Mod(1.0), q, k, 0)
    assert torch.nonzero(pol.keep).flatten().tolist() == [0, 1]
    step = torch.zeros(1, 1, 1, d)
    step[0, 0, 0, :6] = torch.tensor(LOGITS)
    pol.observe(1, _Mod(1.0), step, torch.cat([k, torch.zeros(1, 1, 1, d)], 2), P)
    assert pol.triggers == [1]
    assert torch.nonzero(pol.active() & ~pol.keep).flatten().tolist() == added
    assert pol.summary()["dstp_reselect"] == reselect


def test_dstp_defaults_to_the_papers_rule_and_checks_its_arguments():
    for cls in (DSTP, TeacherForcedDSTP):
        assert cls((0, 4), 6, 0.5).reselect == "per_set"
        assert cls((0, 4), 6, 0.5).apply_from == "next"
        with pytest.raises(ValueError, match="apply_from"):
            cls((0, 4), 6, 0.5, apply_from="other")
        with pytest.raises(ValueError, match="reselect"):
            cls((0, 4), 6, 0.5, reselect="other")
        with pytest.raises(ValueError, match="signal layer"):
            cls((0, 4), 6, 0.5, k_layer=2, signal_layer=2)


def test_every_dstp_config_states_the_papers_rule():
    """A run made before the fix then differs in config, so `./ck run` says so instead of skipping it silently."""
    from cuekeep.tracking import REPO_ROOT, load_config
    exps = REPO_ROOT / "experiments"
    for name in ("E010-no-image-control", "E011-counterfactual-chart-pairs", "E020-where-what-h4-restoration"):
        cfg = load_config(next(exps.glob(name)) / "config.gate.yaml", [])
        specs = [s for s in cfg["conditions"].values() if s["kind"] == "dstp"]
        assert specs and all(s["reselect"] == "per_set" and s["apply_from"] == "next" for s in specs), name
    cfg = load_config(exps / "E015-image-need-by-step-and-layer" / "config.gate.yaml", [])
    assert cfg["dstp"]["reselect"] == "per_set" and cfg["dstp"]["apply_from"] == "next"
