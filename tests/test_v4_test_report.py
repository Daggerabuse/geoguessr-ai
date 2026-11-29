"""scripts/analysis/v4_test_report.py on fake test outputs: no real run file is read."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "v4_test_report", Path(__file__).parents[1] / "scripts/analysis/v4_test_report.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

IDS = ["1", "2", "3"]
RUN = {"prereg_sha256": "p", "code_commit": "c"}
PAIR = ["streetclip", "clip_l14_336"]
MODELS = [{"run_id": f"{bb}_{n}", "backbone": bb, "n": n, "weights_sha256": "w"}
          for n in (50, 500) for bb in PAIR]
REG = {"test": {"images": 3}, "hybrid": {"n": 50}, "models": MODELS, "pair": PAIR,
       "hypotheses": {"primary": [{"id": i} for i in ("P1/change/500K", "P2/keep/500K", "P3/change/50K")],
                      "secondary": [{"id": i} for i in ("S2/reversed/500K", "S3/reversed/50K")]}}


def dump(path, obj):
    path.write_text(json.dumps(obj))


@pytest.fixture
def out(tmp_path):
    for m in MODELS:
        d = tmp_path / m["run_id"]
        d.mkdir()
        dump(d / "dev_check.json", {"ok": True, "top1_same": 1.0, "min": 0.99, "n": 2, "run": RUN})
        dump(d / "test_read_started.json", {"utc": "x", **RUN})
        dump(d / "test_row.json", {"run": RUN, "test_n": 3, "weights_sha256": "w"})
        files = ["test_geo_hits.csv"]
        if m["n"] == 50:
            dump(d / "hybrid_test_row.json", {"run": RUN, "fallback_share": 0.0})
            files.append("hybrid_test_geo_hits.csv")
        for f in files:
            pd.DataFrame({"id": IDS, "km": 1.0, "geoscore": 4996.0}).to_csv(d / f, index=False)
    dump(tmp_path / "dev_precheck.json",
         {"run": RUN, "rows": [{"run_id": m["run_id"], "ok": True} for m in MODELS]})
    return tmp_path


def test_complete_run_passes(out):
    got = r.verify_run(REG, out, RUN, set(IDS))
    assert len(got["dev"]) == 4 and len(got["fallback"]) == 2


@pytest.mark.parametrize("broken", ["missing_hybrid_hits", "short_hits", "other_run", "dev_fail"])
def test_broken_run_stops(out, broken):
    d = out / MODELS[0]["run_id"]
    if broken == "missing_hybrid_hits":
        (d / "hybrid_test_geo_hits.csv").unlink()
    elif broken == "short_hits":
        pd.DataFrame({"id": IDS[:2], "km": 1.0, "geoscore": 1.0}).to_csv(d / "test_geo_hits.csv", index=False)
    elif broken == "other_run":
        dump(d / "test_row.json", {"run": {**RUN, "code_commit": "z"}, "test_n": 3, "weights_sha256": "w"})
    else:
        dump(d / "dev_check.json", {"ok": False, "top1_same": 0.5, "min": 0.99, "n": 2, "run": RUN})
    with pytest.raises(SystemExit):
        r.verify_run(REG, out, RUN, set(IDS))


def table(name, significant):
    ids = [h["id"] for h in REG["hypotheses"][name]]
    return pd.DataFrame({"id": ids, "estimate": -5.0, "significant": significant,
                         "evaluable": True, "n_images": 3})


def test_tables_labels_and_silent_p1():
    p, s = table("primary", [False, True, False]), table("secondary", [False, False])
    good = {"outcomes": {"500K": "kept", "50K": "inconclusive"}, **RUN}
    r.verify_tables(REG, p, s, good, RUN)
    with pytest.raises(SystemExit):
        r.verify_tables(REG, p, s, {**good, "outcomes": {"500K": "narrowed", "50K": "inconclusive"}}, RUN)
    p.loc[0, "evaluable"] = False
    with pytest.raises(SystemExit):
        r.verify_tables(REG, p, s, good, RUN)


def test_gap_table():
    scores = pd.DataFrame({"backbone": PAIR, "n": 50, "predictor": "c", "frozen": [10.0, 4.0], "ft": [9.0, 1.0]})
    g = r.gap_table(scores, PAIR).iloc[0]
    assert (g["frozen_gap"], g["ft_gap"], g["delta"]) == (6.0, 8.0, 2.0)


def test_paired_ci():
    frozen = pd.Series([1.0, 2.0, 3.0], index=IDS)
    creator = pd.Series(["a", "b", "c"], index=IDS)
    got = r.paired_ci(frozen[::-1] + 5.0, frozen, creator, 100, 42)
    assert got == {"diff": 5.0, "diff_lo": 5.0, "diff_hi": 5.0}
    with pytest.raises(SystemExit):
        r.paired_ci(frozen.iloc[:2], frozen, creator, 100, 42)


@pytest.mark.parametrize("seq_p1, mentions", [(0.01, True), (0.5, False)])
def test_seq_caveat(seq_p1, mentions):
    reg = {"hypotheses": {"alpha": 0.05}}
    p = table("primary", [False, True, False]).assign(p_holm=0.2, seq_p_holm=[seq_p1, 0.001, 0.5])
    s = table("secondary", [False, False]).assign(seq_p_holm=1.0)
    assert ("narrowed, within the margin" in r.seq_caveat(reg, p, s)) is mentions
