"""E036: the pictures and questions, the masks on both tiny model families, and the G36 verdict on made up rows."""

import random

import pytest

torch = pytest.importorskip("torch")
from cuekeep.data.lookups import FORMAT, INTRO, NAMES, QUESTIONS, K, ask, draw, picture
from cuekeep.eval.lookup_analysis import analyze_g36, shares, verdict

# ----------------------------------------------------------------------------- pictures and questions


def test_every_question_has_eight_right_look_ups():
    for seed in range(200):
        pic = picture(seed)
        assert len(set(pic["names"])) == 20 and len(set(pic["route"])) == K + 1
        assert all(a != b for a, b in pic["points"].items()) and set(pic["points"].values()) <= set(pic["names"])
        for q in QUESTIONS:
            a = ask(pic, q)
            assert len(a["links"]) == K and all(pic["points"][b] == v for b, v, _ in a["links"])
            if q != "list":  # follow the arrows from the start that the text names
                at = a["text"].split("Start at box ")[1][0]
                for box, value, _ in a["links"]:
                    assert box == at
                    at = value
            named = a["text"].split("order: ")[1].split(".")[0].split(", ") if "order: " in a["text"] else []
            assert [m for _, _, m in a["links"]] == [b in named for b, _, _ in a["links"]]
            assert len(named) == {"bare": 0, "all": 20}.get(q, K)


def test_list_and_chain_differ_only_in_the_last_part_and_mention_the_same_boxes():
    for seed in range(50):
        a, b = ask(picture(seed), "list"), ask(picture(seed), "chain")
        assert a["shared"] == b["shared"] and a["text"].startswith(a["shared"]) and b["text"].startswith(a["shared"])
        assert all(m for _, _, m in a["links"]) and b["links"][0][2]
        assert sum(m for _, _, m in b["links"][1:]) == 3 + seed % 2


def test_the_fixed_text_mentions_no_box():
    words = (INTRO + FORMAT).replace("?", " ").replace(".", " ").replace(":", " ").split()
    assert not [w for w in words if len(w) == 1 and w in NAMES]


def test_knowing_the_mentioned_boxes_gives_no_edge_on_mentioned_links():
    """A guesser that names an unvisited mentioned box must stay under the floor, and must not favour mentioned links."""
    rng, hit = random.Random(0), {0: [], 1: []}
    for seed in range(4000):
        pic = picture(seed)
        links, been = ask(pic, "chain")["links"], set()
        for j, (box, value, m) in enumerate(links):
            been.add(box)
            left = [b for b in pic["some"] if b not in been]
            if j:
                hit[m].append(rng.choice(left) == value if left else False)
    edge = 100 * (sum(hit[1]) / len(hit[1]) - sum(hit[0]) / len(hit[0]))
    assert edge < 2 and max(100 * sum(h) / len(h) for h in hit.values()) < 20, edge


def test_the_picture_is_drawn_the_same_twice_and_shows_every_box():
    a, b = draw(picture(3)), draw(picture(3))
    assert a.size == (960, 512) and a.tobytes() == b.tobytes() and a.tobytes() != draw(picture(4)).tobytes()


# ----------------------------------------------------------------------------- masks, on tiny random models


@pytest.fixture(scope="module", params=["qwen3_vl", "glm4v"])
def adapter(request, tmp_path_factory):
    pytest.importorskip("transformers")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as F

    from cuekeep.models import get_adapter
    from cuekeep.testing import tiny_glm4v, tiny_qwen3vl

    build = {"qwen3_vl": tiny_qwen3vl.build, "glm4v": tiny_glm4v.build}[request.param]
    try:
        d = build(tmp_path_factory.mktemp(f"tiny_{request.param}_e036"))
    except Exception as e:
        pytest.skip(f"cannot build the tiny model: {type(e).__name__}: {e}")
    before = dict(F._local_mapping)
    yield get_adapter({"family": request.param, "id": str(d), "dtype": "float32", "device_map": "cpu"}, "cpu").load()
    F._local_mapping.clear()  # leave no entry behind, later tests check that
    F._local_mapping.update(before)


def _values(adapter, pic, image, question, row_of):
    """The logits at the eight values, with the image hidden from row row_of(prompt length, image end, split) on."""
    from cuekeep.analysis.lookup_access import HideFromRow, answer_ids, shared_length
    from cuekeep.analysis.teacher_forced import final_hidden, tf_kwargs

    x = {q: adapter.build_inputs(image, ask(pic, q)["text"]) for q in ("list", "chain", question)}
    split = shared_length(x["list"]["input_ids"], x["chain"]["input_ids"])
    (span,) = adapter.visual_spans(x[question])
    prompt = x[question]["input_ids"].shape[1]
    ids, at = answer_ids(adapter.processor.tokenizer, ask(pic, question)["links"])
    row = row_of(prompt, span.end, split)
    pol = None if row is None else HideFromRow((span.start, span.end), prompt, row)
    return adapter.model.lm_head(final_hidden(adapter.model, tf_kwargs(x[question], ids), prompt, len(ids), pol)[at])


@pytest.mark.integration
def test_the_answer_lines_put_every_value_after_its_arrow(adapter):
    from cuekeep.analysis.lookup_access import answer_ids, letter_ids

    tok = adapter.processor.tokenizer
    links = ask(picture(0), "chain")["links"]
    for opening in ("", "<think>"):
        ids, at = answer_ids(tok, links, opening)
        assert tok.decode(ids) == opening + "".join(f"Box {b} -> {v}\n" for b, v, _ in links)
        assert [ids[i] for i in at] == [letter_ids(tok)[NAMES.index(v)] for _, v, _ in links]


@pytest.mark.integration
def test_hiding_works_as_named_when_the_picture_is_swapped(adapter):
    """The oracle: swap the picture under the same words. What no word can see must change nothing at all."""
    pic, one, other = picture(0), draw(picture(0)), draw(picture(1))

    def never(p, end, split):
        return end

    for q in ("list", "all"):
        assert torch.equal(_values(adapter, pic, one, q, never), _values(adapter, pic, other, q, never))
    for rule in (lambda p, e, s: None, lambda p, e, s: p - 1, lambda p, e, s: s):  # the prompt still carries something
        assert not torch.equal(_values(adapter, pic, one, "list", rule), _values(adapter, pic, other, "list", rule))


@pytest.mark.integration
def test_hidden_is_the_same_mask_as_e028(adapter):
    from cuekeep.analysis.lookup_access import answer_ids
    from cuekeep.analysis.teacher_forced import final_hidden, tf_kwargs
    from cuekeep.conditions.masking import RegionMask

    pic = picture(2)
    x = adapter.build_inputs(draw(pic), ask(pic, "bare")["text"])
    (span,) = adapter.visual_spans(x)
    prompt = x["input_ids"].shape[1]
    ids, at = answer_ids(adapter.processor.tokenizer, ask(pic, "bare")["links"])
    pol = RegionMask((span.start, span.end), prompt, range(span.start, span.end), 0)
    want = adapter.model.lm_head(final_hidden(adapter.model, tf_kwargs(x, ids), prompt, len(ids), pol)[at])
    assert torch.equal(_values(adapter, pic, draw(pic), "bare", lambda p, e, s: p - 1), want)


@pytest.mark.integration
def test_a_row_holds_every_question_and_access_level(adapter):
    from cuekeep.analysis.lookup_access import ACCESS, measure_picture

    row = measure_picture(adapter, picture(5), "<think>")
    assert row["id"] == "lookups-5" and set(row["questions"]) == set(QUESTIONS)
    for q, r in row["questions"].items():
        assert tuple(r["access"]) == ACCESS[q] and all(len(a["said"]) == 8 for a in r["access"].values())
        assert r["gold"] == "".join(v for _, v, _ in ask(picture(5), q)["links"])
    said = [r["access"]["visible"]["said"] for r in row["questions"].values()]
    gold = [r["gold"] for r in row["questions"].values()]
    assert row["visible_right"] == sum(a == b for x, y in zip(said, gold) for a, b in zip(x, y))
    assert 0 <= shares([row], 50)["floor_list"][0] <= 100


# ----------------------------------------------------------------------------- the verdict

G = {
    "n_items": 100, "deciding": ["look-qwen", "look-glm"], "visible_min": 90, "floor_max": 20, "kept": 70, "half": 50,
    "lost": 30, "gain": 20, "n_boot": 500, "seed": 0,
    "names": {"look-qwen": "Qwen Thinking", "look-instruct": "Qwen Instruct", "look-glm": "GLM Thinking"},
}  # fmt: skip


def made_up(n=100, seed=0, visible=1.0, floor=0.05, listed=0.9, tail=0.9, mentioned=0.9, others=0.05):
    """Rows of a model whose true shares are known."""
    rng = random.Random(seed)
    rows = []
    for s in range(n):
        pic, qs = picture(s), {}
        for q in QUESTIONS:
            links = ask(pic, q)["links"]
            p = {
                "visible": [visible] * 8,
                "never": [floor] * 8,
                "hidden": [listed if q == "list" or j == 0 else mentioned if m else others for j, (_, _, m) in enumerate(links)],
                "tail": [tail if q == "list" or j == 0 else mentioned if m else others for j, (_, _, m) in enumerate(links)],
            }  # fmt: skip
            gold = "".join(v for _, v, _ in links)
            said = {a: "".join(v if rng.random() < x else "-" for v, x in zip(gold, xs)) for a, xs in p.items()}
            qs[q] = {"gold": gold, "mentioned": [int(m) for _, _, m in links], "access": {a: {"said": t} for a, t in said.items()}}
        rows.append({"id": f"lookups-{s}", "questions": qs})
    return rows


@pytest.mark.parametrize(
    "label, truth",
    [
        ("mention_rescues", {}),
        ("there_but_unused", {"mentioned": 0.03}),
        ("prompt_holds_little", {"listed": 0.3, "tail": 0.3, "mentioned": 0.3}),
        ("looks_ahead", {"others": 0.9}),
        ("mixed", {"mentioned": 0.5}),
        ("invalid", {"visible": 0.8}),
        ("invalid", {"floor": 0.4}),
    ],
)
def test_each_verdict_is_reached_from_its_truth(label, truth):
    rows = made_up(**truth)
    assert verdict(shares(rows, 500), G)[0] == label
    md, summary = analyze_g36({c: rows for c in G["names"]}, G)
    assert summary["gate/verdict"] == label
    assert summary["gate/pass"] == (label in ("mention_rescues", "there_but_unused"))
    assert f"`{label}`" in md


def test_the_shares_are_counted_right():
    rows = made_up(mentioned=1.0, others=0.0, listed=1.0)
    s = shares(rows, 200)
    assert s["mentioned"] == (100, 100, 100) and s["others"] == (0, 0, 0) and s["gain"] == (100, 100, 100)
    later = [m for r in rows for m in r["questions"]["chain"]["mentioned"][1:]]
    assert sum(later) == 350 and len(later) == 700
    r = rows[0]["questions"]["list"]  # break three of 800 look-ups by hand
    r["access"]["hidden"]["said"] = "---" + r["gold"][3:]
    assert shares(rows, 200)["list"][0] == pytest.approx(100 * 797 / 800)


def test_the_gate_needs_both_families_and_all_pictures():
    a, b = made_up(), made_up(mentioned=0.03)
    assert analyze_g36({"look-qwen": a, "look-glm": b}, G)[1]["gate/verdict"] == "families_differ"
    md, s = analyze_g36({"look-qwen": a, "look-glm": a[:60]}, G)
    assert s["gate/verdict"] == "incomplete" and not s["gate/pass"] and "60 of 100" in md
    assert analyze_g36({"look-qwen": a}, G)[1]["gate/verdict"] == "incomplete"
    # the Instruct model never decides
    assert analyze_g36({"look-qwen": a, "look-glm": a, "look-instruct": b}, G)[1]["gate/pass"]


def test_a_share_near_its_cutoff_is_flagged():
    s = shares(made_up(), 200)
    assert verdict(s, G) == ("mention_rescues", [])
    assert verdict({**s, "mentioned": (72.0, 68.0, 76.0)}, G) == ("mention_rescues", ["mentioned against 70"])


# ----------------------------------------------------------------------------- the runner


def test_a_failed_picture_ends_the_condition_as_failed_and_is_tried_again(tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace

    from cuekeep.tracking import REPO_ROOT
    from cuekeep.tracking.records import read_jsonl

    path = REPO_ROOT / "experiments/E036-named-or-dependent-look-ups-on-real-models/run.py"
    spec = importlib.util.spec_from_file_location("e036_run", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    asked, broken = [], {2}

    def fake(adapter, pic, opening, cell):
        asked.append((pic["seed"], opening, cell))
        if pic["seed"] in broken:
            raise RuntimeError("no memory")
        return {"id": f"lookups-{pic['seed']}"}

    loaded = {}
    monkeypatch.setattr(m, "measure_picture", fake)
    monkeypatch.setattr(m, "model_revision", lambda a: None)
    monkeypatch.setattr(
        m, "get_adapter", lambda c, d: loaded.update(c) or SimpleNamespace(load=lambda: SimpleNamespace(model_id=c["id"]))
    )
    cfg = {
        "condition": "look-glm", "conditions": {"look-glm": {"kind": "lookups", "model": "glm"}}, "device": "cpu",
        "model": {"id": "a", "dtype": "bfloat16", "answer_opening": ""}, "models": {"glm": {"id": "b", "answer_opening": "<think>"}},
        "lookups": {"first_seed": 0, "n_pictures": 4, "n_boxes": 20, "cell": [192, 128]},
    }  # fmt: skip
    run = SimpleNamespace(dir=tmp_path)
    with pytest.raises(RuntimeError, match="1 of 4 pictures failed"):
        m.main(cfg, run)
    assert loaded["id"] == "b" and loaded["dtype"] == "bfloat16" and asked[0] == (0, "<think>", (192, 128))
    broken.clear()
    asked.clear()
    assert m.main(cfg, run)["n"] == 4 and [a[0] for a in asked] == [2]
    assert sorted(r["id"] for r in read_jsonl(tmp_path / "results.jsonl")[0]) == [f"lookups-{i}" for i in range(4)]
