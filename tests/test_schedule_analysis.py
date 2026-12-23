"""G25-G27 (E024-E026): the analyses on synthetic runs with known answers, and the schedule condition in decoding."""
import pytest

from cuekeep.eval import gate_analysis
from cuekeep.eval.schedule_analysis import compare, finished_at, lost_unfinished, right_at
from cuekeep.tracking import REPO_ROOT, load_config


def rows(n_right, n=300, vis=0.42, tokens=2000, unfinished=0, cap=8192):
    """The first n_right problems are right and the last `unfinished` ones hit the cap."""
    return [{"id": f"p{i}", "correct": i < n_right, "output_tokens": cap if i >= n - unfinished else tokens,
             "hit_cap": i >= n - unfinished, "think_closed": i < n - unfinished, "visible_visual_frac": vis}
            for i in range(n)]


class _Analyzers(dict):
    """The analyzers, fed the way `./ck analyze` feeds them: MathVerse runs are keyed "vd/<condition>"."""
    def __missing__(self, gid):
        return lambda runs, g: gate_analysis.ANALYZERS[gid]({f"vd/{k}": v for k, v in runs.items()}, g, dirs={})


ANALYZERS = _Analyzers()


def gate(exp):
    return load_config(next((REPO_ROOT / "experiments").glob(f"{exp}-*")) / "config.gate.yaml", [])["gate"]


def test_accuracy_at_a_cap_ignores_longer_traces():
    r = {"correct": True, "output_tokens": 9000, "hit_cap": False}
    assert not right_at(r, 8192) and right_at(r, 16384) and not finished_at(r, 8192) and finished_at(r, 16384)
    assert not finished_at({"correct": False, "output_tokens": 8192, "hit_cap": True}, 8192)
    c = compare(rows(200), rows(170), 8192)
    assert c["diff"] == pytest.approx(10.0) and (c["only_a"], c["only_b"]) == (30, 0) and c["lo"] > 0
    assert lost_unfinished(rows(200), rows(170, unfinished=110), 8192) == (30, 10)     # lost 170..199, unfinished 190..


@pytest.mark.parametrize("gain,verdict", [(3, "go"), (2, "no_gain"), (-5, "no_gain")])
def test_g25_threshold(gain, verdict):
    out = ANALYZERS["G25"]({"sched256": rows(40 + gain, 100), "fastv-matched": rows(40, 100)}, gate("E024"))[1]
    assert out["gate/verdict"] == verdict and out["gate/pass"] is (verdict == "go")


def test_g25_needs_every_problem_and_matched_budgets():
    g = gate("E024")
    assert ANALYZERS["G25"]({"sched256": rows(60, 100)}, g)[1]["gate/verdict"] == "incomplete"
    assert ANALYZERS["G25"]({"sched256": rows(60, 100), "fastv-matched": rows(40, 99)}, g)[1]["gate/verdict"] == "incomplete"
    out = ANALYZERS["G25"]({"sched256": rows(60, 100, 0.42), "fastv-matched": rows(40, 100, 0.40)}, g)[1]
    assert out["gate/verdict"] == "budget_mismatch" and not out["gate/pass"]


def _main(sched, matched, prompt):
    return {"full": rows(170, vis=1.0), "fastv33": rows(130, vis=0.333), "dstp": rows(140, vis=0.37),
            "sched256": rows(sched), "fastv-matched": rows(matched), "prompt-matched": rows(prompt)}


def test_g26_reads_the_tests_in_order():
    g = gate("E025")
    md, out = ANALYZERS["G26"](_main(165, 140, 145), g)
    assert out["gate/verdict"] == "schedule_wins" and out["gate/pass"] and out["gate/opening_beats_prompt_only"] == "win"
    assert out["full-fastv/points"] == pytest.approx(100 * 40 / 300) and "2048" in md
    out = ANALYZERS["G26"](_main(142, 140, 100), g)[1]                  # primary unresolved: the second test is not read
    assert out["gate/verdict"] == "unresolved" and not out["gate/pass"]
    assert out["gate/opening_beats_prompt_only"] == "not_tested"
    assert ANALYZERS["G26"](_main(110, 140, 140), g)[1]["gate/verdict"] == "schedule_loses"


def test_g27_needs_both_effects():
    g = gate("E026")
    runs = {"full": rows(90, 150, 1.0), "fastv33": rows(70, 150, 0.333), "img-0": rows(45, 150, 0.0),
            "sched256": rows(80, 150), "fastv-matched": rows(75, 150)}
    out = ANALYZERS["G27"](runs, g)[1]
    assert out["gate/verdict"] == "replicates" and out["gate/pass"]
    out = ANALYZERS["G27"]({**runs, "fastv33": rows(88, 150, 0.333)}, g)[1]
    assert out["gate/verdict"] == "partly" and not out["gate/pass"]


def test_fresh_problems_are_disjoint_and_nested():
    from cuekeep.data.mathverse import select_problems
    problems = [str(i) for i in range(1, 789)]
    sel = {e: select_problems(problems, load_config(next((REPO_ROOT / "experiments").glob(f"{e}-*")) / "config.gate.yaml",
                                                    [])["dataset"]) for e in ("E010", "E024", "E025", "E026")}
    assert sel["E024"] == sel["E010"] and len(sel["E025"]) == 300 and sel["E026"] == sel["E025"][:150]
    dev = select_problems(problems, {"role": "dev", "dev_size": 150, "seed": 0, "limit": None})
    assert not set(dev) & set(sel["E025"])


@pytest.mark.integration
@pytest.mark.parametrize("exp", ["E024", "E025", "E026"])
def test_dry_run_reaches_a_complete_verdict(exp, tmp_path):
    """The whole path on the tiny model must end in a readable verdict, not only in finished runs."""
    import json
    import os
    import subprocess
    import sys
    pytest.importorskip("datasets")
    r = subprocess.run([sys.executable, "-m", "cuekeep.cli", "dryrun", exp, "--root", str(tmp_path / "dry")], cwd=REPO_ROOT,
                       capture_output=True, text=True, timeout=900, env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s = json.loads(next((tmp_path / "dry" / "runs").glob(f"{exp}-*/analysis/summary.json")).read_text())
    assert s["gate/complete"] is True and s["gate/verdict"] != "incomplete"
    if exp != "E026":
        assert "sched-matched/points" in s and "gate/budget_gap" in s
