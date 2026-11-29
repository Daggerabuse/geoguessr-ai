"""V4 TEST outputs -> results/v4: verify the run against the pre-registration
(configs/v4_test_prereg.json, docs/V4_FEASIBILITY.md section 5d) and write V4_TEST_RESULTS.md.
Reads runs/, results/v3 and data/raw/test.csv; no model is run and nothing is scored. Any failed
check stops before anything is written. The analysis is recomputed from the stored per-image files
with v4_test's own functions, only to check that it reproduces the run's tables.

  uv run python scripts/analysis/v4_test_report.py
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from geoguessr_ai import geo_eval as g
from geoguessr_ai import prereg
from geoguessr_ai import v4_test as t
from geoguessr_ai.v2_data import normalize_creators

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/v4_test/v4_test"
NOTEBOOK_LOG = ROOT / "runs/v4_test/notebooka0a1e1cd8b.log"
SEED2_QUOTA = ROOT / "runs/v4_B_session5/v4_runs/quota_times.txt"
V3 = ROOT / "runs/phase3_test_primary/phase3_final"
OUT = ROOT / "results/v4"
PREREG = ROOT / "configs/v4_test_prereg.json"
PREREG_COMMIT = "bf328eb96d9765108b82915c0029a254eea9e22d"
PREREG_SHA = "e0fcbaf9397998b18767559a284e527f1043f7c31ea5097efbcd5262f21449cd"
NUMERIC = ["estimate", "ci_lo", "ci_hi", "ci90_lo", "ci90_hi", "p", "seq_p", "p_holm", "seq_p_holm"]
KEYS = ["backbone", "n", "predictor"]


def check(ok, message: str) -> None:
    if not ok:
        raise SystemExit(f"FAILED: {message}")
    print(f"ok  {message}")


def load(path: Path) -> dict:
    check(path.is_file(), f"{path.parent.name}/{path.name} exists")
    return json.loads(path.read_text())


def hits_name(predictor: str) -> str:
    return "hybrid_test_geo_hits.csv" if predictor == t.HYBRID else "test_geo_hits.csv"


def verify_run(reg: dict, out: Path, run: dict, ids: set) -> dict:
    """Every file the analysis needs exists, names this run and covers every test image."""
    n = reg["test"]["images"]
    pre = load(out / "dev_precheck.json")
    check(pre["run"] == run and sorted(r["run_id"] for r in pre["rows"]) == sorted(m["run_id"] for m in reg["models"])
          and all(r["ok"] for r in pre["rows"]), "dev pre-check (all models before test): all passed")
    dev, fallback = {}, {}
    for m in reg["models"]:
        d, rid = out / m["run_id"], m["run_id"]
        chk, started, row = (load(d / f) for f in ("dev_check.json", "test_read_started.json", "test_row.json"))
        check(chk["ok"] and chk["top1_same"] >= chk["min"] and chk["run"] == run, f"{rid}: dev check passed")
        check({k: started[k] for k in run} == run and row["run"] == run, f"{rid}: one run identity")
        check(row["test_n"] == n and row["weights_sha256"] == m["weights_sha256"],
              f"{rid}: pre-registered weights, {n} test images")
        dev[rid] = chk
        files = ["test_geo_hits.csv"]
        if m["n"] == reg["hybrid"]["n"]:
            hyb = load(d / "hybrid_test_row.json")
            check(hyb["run"] == run, f"{rid}: hybrid from the same run")
            fallback[rid] = hyb["fallback_share"]
            files.append("hybrid_test_geo_hits.csv")
        for f in files:
            check((d / f).is_file(), f"{rid}/{f} exists")
            h = pd.read_csv(d / f, dtype={"id": str}, usecols=["id", "km", "geoscore"])
            check(len(h) == n and set(h["id"]) == ids and bool(np.isfinite(h["geoscore"]).all()),
                  f"{rid}/{f}: every test id once, no missing score")
    return {"dev": dev, "fallback": fallback}


def verify_tables(reg: dict, p: pd.DataFrame, s: pd.DataFrame, outcomes: dict, run: dict) -> None:
    for name, tab in (("primary", p), ("secondary", s)):
        want = [h["id"] for h in reg["hypotheses"][name]]
        check(list(tab["id"]) == want and bool(tab["evaluable"].all())
              and bool((tab["n_images"] == reg["test"]["images"]).all()),
              f"{name}: {len(want)} tests, all evaluable on all images (no silent p = 1)")
    check(outcomes == {"outcomes": t.outcomes(p, s), **run}, "outcomes.json follows from the two tables")


def same_tables(mine: pd.DataFrame, theirs: pd.DataFrame) -> bool:
    return (list(mine["id"]) == list(theirs["id"])
            and list(mine["significant"]) == list(theirs["significant"])
            and bool(np.allclose(mine[NUMERIC], theirs[NUMERIC], rtol=0, atol=1e-8)))


def paired_ci(ft: pd.Series, frozen: pd.Series, creator: pd.Series, n_boot: int, seed: int) -> dict:
    """Mean per-image ft - frozen (indexed by id) with its creator-cluster percentile interval."""
    x = ft - frozen.reindex(ft.index)
    check(len(ft) == len(frozen) and bool(x.notna().all()), "paired difference: the same images on both sides")
    boot = g.bootstrap_means(x.to_numpy(float), creator.loc[x.index].to_numpy(), n_boot, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": float(x.mean()), "diff_lo": float(lo), "diff_hi": float(hi)}


def cell_table(reg: dict, out: Path, v3_test: Path, creator: pd.Series) -> pd.DataFrame:
    """Exploratory: per cell, test means of the frozen (V3) and fine-tuned (V4 B) hits."""
    rows = []
    for c in reg["comparators"]["cells"]:
        m = next(a for a in reg["models"] if (a["backbone"], a["n"]) == (c["backbone"], c["n"]))
        files = {"frozen": t.v3_dir(v3_test, c["backbone"], c["n"], c["predictor"]) / "test_geo_hits.csv",
                 "ft": out / m["run_id"] / hits_name(c["predictor"])}
        r, score = {k: c[k] for k in KEYS}, {}
        for who, f in files.items():
            h = pd.read_csv(f, dtype={"id": str},
                            usecols=["id", "km", "geoscore", "acc_25km", "acc_200km", "acc_750km"]).set_index("id")
            score[who] = h["geoscore"]
            r |= {f"{who}_geoscore": h["geoscore"].mean(), f"{who}_median_km": h["km"].median(),
                  **{f"{who}_{a}": h[a].mean() for a in ("acc_25km", "acc_200km", "acc_750km")}}
        hy = reg["hypotheses"]
        rows.append(r | paired_ci(score["ft"], score["frozen"], creator, hy["n_boot"], hy["seed"]))
    return pd.DataFrame(rows).sort_values(["predictor", "n"], kind="stable", ignore_index=True)


def gap_table(scores: pd.DataFrame, pair: list) -> pd.DataFrame:
    """scores: backbone, n, predictor, frozen, ft -> the pair's gaps and their difference."""
    s, l = (scores[scores["backbone"] == b].set_index(["predictor", "n"])[["frozen", "ft"]] for b in pair)
    g = (s - l).dropna().rename(columns={"frozen": "frozen_gap", "ft": "ft_gap"})
    g["delta"] = g["ft_gap"] - g["frozen_gap"]
    return g.reset_index()


def dev_scores(reg: dict, dev_frozen: pd.DataFrame, split: str) -> pd.DataFrame:
    """cell_zeroshot dev point estimates: frozen from V3's dev table, fine-tuned from the prereg."""
    rows = []
    for m in reg["models"]:
        f = dev_frozen[(dev_frozen["backbone"] == m["backbone"]) & (dev_frozen["n"] == m["n"])
                       & (dev_frozen["ordering"] == "bal") & (dev_frozen["split"] == split)
                       & (dev_frozen["predictor"] == f"geo_{t.CELL}")]
        rows.append({"backbone": m["backbone"], "n": m["n"], "predictor": t.CELL,
                     "frozen": f["geoscore"].item(), "ft": m[f"{split}_geoscore"]})
    return pd.DataFrame(rows)


def md(header: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(map(str, r)) + " |"
                      for r in [header, ["---"] * len(header), *rows]])


def pv(p: float) -> str:
    return f"{p:.4f}"


def test_rows(tab: pd.DataFrame, labels: dict | None = None) -> str:
    head = ["id", "test", "estimate", "95% CI", "90% CI", "p", "Holm p", "Holm p < 0.05",
            "seq. Holm p (sensitivity)"]
    rows = [[r.id, r.test, f"{r.estimate:+.1f}", f"[{r.ci_lo:+.1f}, {r.ci_hi:+.1f}]",
             f"[{r.ci90_lo:+.1f}, {r.ci90_hi:+.1f}]", pv(r.p), pv(r.p_holm),
             "yes" if r.significant else "no", pv(r.seq_p_holm)] for r in tab.itertuples()]
    if labels:
        head.append("prereg outcome label")
        for row in rows:
            n = "500K" if row[0].endswith("500K") else "50K"
            row.append(f"{n}: **{labels[n]}**")
    return md(head, rows)


def seq_caveat(reg: dict, p: pd.DataFrame, s: pd.DataFrame) -> str:
    """What the 500K label would be had sequence clusters decided; empty if it would not differ."""
    a = p.set_index("id")
    sig = {i: bool(v < reg["hypotheses"]["alpha"])
           for tab in (p, s) for i, v in zip(tab["id"], tab["seq_p_holm"])}
    other = t.outcome(a.at["P1/change/500K", "estimate"], sig["P1/change/500K"], sig["P2/keep/500K"],
                      sig["S2/reversed/500K"])
    if other == t.outcomes(p, s)["500K"]:
        return ""
    return (f"Caveat: with sequence clusters instead of creator clusters, the label would be "
            f"*{other}* (P1 Holm p {a.at['P1/change/500K', 'seq_p_holm']:.4f} instead of "
            f"{a.at['P1/change/500K', 'p_holm']:.4f}). Creator clusters were pre-registered to decide; "
            f"sequence clusters decide nothing.")


def lessons(gaps: pd.DataFrame, dev: dict, cells: pd.DataFrame) -> str:
    """Post-hoc reading of dev next to test at 50K. Stops if the numbers no longer say this."""
    def at50(tab, col):
        return tab[(tab["predictor"] == t.CELL) & (tab["n"] == 50_000)][col]

    d_test = at50(gaps, "delta").item()
    d_un, d_seen = (at50(dev[k][1], "delta").item() for k in ("dev_unseen", "dev_seen"))
    cost = {k: (at50(dev[k][0], "ft") - at50(dev[k][0], "frozen")).abs() for k in ("dev_unseen", "dev_seen")}
    cost["test"] = at50(cells, "diff").abs()
    check(abs(d_un - d_test) < abs(d_seen - d_test)
          and all(cost["test"].max() < cost[k].min() for k in ("dev_unseen", "dev_seen")),
          "the dev-vs-test lessons match the numbers")
    span = {k: f"{c.min():.0f}–{c.max():.0f}" for k, c in cost.items()}
    return (f"**Dev vs test at 50K (post-hoc, descriptive).** dev_seen misled on the gap change: it showed "
            f"Δ = {d_seen:+.0f}, while test has {d_test:+.0f}. dev_unseen ({d_un:+.0f}) was close to test, "
            f"although its interval was too wide to settle anything. The fine-tuning cost was much smaller on "
            f"test ({span['test']} GeoScore) than on dev_unseen ({span['dev_unseen']}) or dev_seen "
            f"({span['dev_seen']}), so dev_unseen did not track test on that.")


def render(reg, p, s, outcomes, cells, gaps, dev, checks, prov) -> str:
    o = outcomes["outcomes"]
    hy = reg["hypotheses"]
    claims = "\n".join(f"- `{h['id']}`: {h['claim']}" for h in hy["primary"] + hy["secondary"])
    cell_rows = [[r.predictor, r.n, r.backbone, f"{r.frozen_geoscore:.0f}", f"{r.ft_geoscore:.0f}",
                  f"{r.diff:+.1f} [{r.diff_lo:+.1f}, {r.diff_hi:+.1f}]",
                  f"{r.frozen_median_km:.0f} / {r.ft_median_km:.0f}",
                  f"{r.frozen_acc_25km:.3f} / {r.ft_acc_25km:.3f}",
                  f"{r.frozen_acc_200km:.3f} / {r.ft_acc_200km:.3f}",
                  f"{r.frozen_acc_750km:.3f} / {r.ft_acc_750km:.3f}"] for r in cells.itertuples()]
    gap_rows = [[r.predictor, r.n, f"{r.frozen_gap:+.1f}", f"{r.ft_gap:+.1f}", f"{r.delta:+.1f}"]
                for r in gaps.itertuples()]
    dt = gaps[gaps["predictor"] == t.CELL].set_index("n")
    dev_gaps = {k: v[1] for k, v in dev.items()}
    dev_rows = []
    for n in sorted(dt.index):
        for col, name in (("frozen_gap", "frozen gap"), ("ft_gap", "fine-tuned gap"), ("delta", "Δ")):
            dev_rows.append([n, name, *[f"{g.set_index('n').at[n, col]:+.1f}" for g in dev_gaps.values()],
                             f"{dt.at[n, col]:+.1f}"])
    repro = [[rid, c["n"], f"{c['top1_same']:.4f}", c["min"], "pass" if c["ok"] else "FAIL"]
             for rid, c in checks["dev"].items()]
    return f"""# V4 test results (recipe B; OSV-5M official test split)

Written by `scripts/analysis/v4_test_report.py`. Gap = StreetCLIP − L/14-336 GeoScore on the same
images. Δ = fine-tuned gap − frozen gap. The margin is {hy['margin']:g} GeoScore, α = {hy['alpha']}.
CIs: paired creator-cluster bootstrap, {hy['n_boot']} resamples, seed {hy['seed']}. The CIs are not
adjusted for multiplicity. Sequence-cluster p-values are a sensitivity column and decide nothing.

## Pre-registration

- `configs/v4_test_prereg.json`, sha256 `{prov['prereg_sha256']}`
- Commit `{prov['prereg_commit']}`; training commit `{reg['train_commit']}`
- First test session started {prov['embedding_started_utc']}
- Kaggle notebook of the test pass: <https://www.kaggle.com/code/daggerabuse/geoguessr-ai-v4-pre-registered-test-pass>

## Outcomes

- **500K: {o['500K']}**. {seq_caveat(reg, p, s)}
- **50K: {o['50K']}**

## Primary family (Holm over {len(p)})

{test_rows(p, o)}

## Secondary family (its own Holm over {len(s)}; never changes a primary verdict)

{test_rows(s)}

`S1` never yields the label *kept* (pre-registered), whatever its p-value.

Claims, as pre-registered:

{claims}

## Exploratory: test GeoScore per model (outside the pre-registration)

**Exploratory, not pre-registered:** no hypothesis, no p-value, no multiplicity correction, no verdict.
Frozen = V3's frozen hits, fine-tuned = V4 recipe B. B − V3 is the paired per-image difference with a 95%
creator-cluster bootstrap interval ({hy['n_boot']} resamples, seed {hy['seed']}); it does not cover
training seeds. Pairs are frozen / fine-tuned.

{md(["predictor", "N", "backbone", "frozen", "fine-tuned", "B − V3 [95% CI]", "median km", "acc 25 km", "acc 200 km", "acc 750 km"], cell_rows)}

{md(["predictor", "N", "frozen gap", "fine-tuned gap", "Δ"], gap_rows)}

## Exploratory: dev next to test (`cell_zeroshot`, point estimates)

Dev intervals are in `docs/V4_FEASIBILITY.md`, section 5c.

{md(["N", "quantity", *dev_gaps, "test"], dev_rows)}

{lessons(gaps, dev, cells)}

## Reproduction and integrity checks (all passed, otherwise this file is not written)

{md(["model", "dev images", "top-1 cell same", "minimum", "result"], repro)}

- The dev check of all four models passed before any model read the test split.
- All four models scored {reg['test']['images']:,} images, each test id once.
- Both {reg['hybrid']['n']} hybrids completed; fallback share at most {max(checks['fallback'].values()):.6f}.
- The {len(reg['comparators']['cells'])} V3 comparator hit files (local copy) reproduce V3's committed table.
- `v4_test.py` and the rest of `src/geoguessr_ai/` are unchanged since the pre-registration commit.
- Job 6 (seed 43) finished after the pre-registration commit.
- All {len(p) + len(s)} tests are evaluable; `--missing-as-p1` was not used.
- Recomputing the analysis locally from the per-image files reproduces both tables and the labels.

## Limitations (declared before test)

""" + "\n".join(f"- {x}" for x in reg["limitations"]) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, check=True).stdout
    reg = json.loads(PREREG.read_text())
    run = {"prereg_sha256": PREREG_SHA, "code_commit": PREREG_COMMIT}

    check(prereg.sha256(PREREG) == PREREG_SHA, "local pre-registration has the expected sha256")
    check(not git("diff", "--name-only", PREREG_COMMIT, "--", "configs/v4_test_prereg.json",
                  "src/geoguessr_ai"), "prereg and src/geoguessr_ai unchanged since bf328eb")
    prov = load(RUN / "prereg_provenance.json")
    commit_time = int(git("log", "-1", "--format=%ct", PREREG_COMMIT))
    check(prov["prereg_sha256"] == PREREG_SHA and prov["prereg_commit"] == PREREG_COMMIT
          and prov["prereg_commit_time"] == commit_time < prov["embedding_started"],
          "provenance: right file and commit, committed before the test session")
    check(t.session_end(SEED2_QUOTA, reg["seed2_required_before_test"]["k"]) > commit_time,
          "job 6 finished after the pre-registration commit")
    log = NOTEBOOK_LOG.read_text(encoding="utf-8")
    check("gate passed" in (RUN / "gate.log").read_text() and "ALL DONE" in log
          and not any(w in log for w in ("Traceback", "RESUME NEEDED", "STOPPED (", "missing-as-p1")),
          "gate passed; notebook ALL DONE, no Traceback/RESUME/STOPPED")
    check("(exit 0," in (RUN / "quota_times.txt").read_text(), "session exit 0")

    d = normalize_creators(pd.read_csv(ROOT / "data/raw/test.csv", dtype=str, keep_default_na=False,
                                       usecols=["id", "sequence", "creator_id"])).set_index("id")
    check(len(d) == reg["test"]["images"], "local test.csv has every test image")
    checks = verify_run(reg, RUN, run, set(d.index))
    t.check_comparators(reg, PREREG, V3)
    print("ok  V3 comparators reproduce V3's committed table")

    p, s = (pd.read_csv(RUN / f"{k}.csv") for k in ("primary", "secondary"))
    outcomes = load(RUN / "outcomes.json")
    verify_tables(reg, p, s, outcomes, run)
    for name, tab in (("primary", p), ("secondary", s)):
        mine = t.family(reg["hypotheses"][name], reg, RUN, V3, d)
        check(same_tables(mine, tab), f"{name}.csv reproduced locally")

    cells = cell_table(reg, RUN, V3, d["creator_id"])
    gaps = gap_table(cells.rename(columns={"frozen_geoscore": "frozen", "ft_geoscore": "ft"}), reg["pair"])
    for h in reg["hypotheses"]["primary"]:  # the estimates are contrasts of the per-cell means
        n, pred = h["terms"][0]["n"], h["terms"][0]["predictor"]
        delta = gaps[(gaps["n"] == n) & (gaps["predictor"] == pred)]["delta"].item()
        check(abs(delta - p.set_index("id").at[h["id"], "estimate"]) < 1e-6,
              f"{h['id']}: estimate = contrast of the per-cell means")
    dev_frozen = pd.read_csv(ROOT / "results/v3/phase3_dev_predictors.csv")
    dev = {}
    for sp in ("dev_unseen", "dev_seen"):
        scores = dev_scores(reg, dev_frozen, sp)
        dev[sp] = (scores, gap_table(scores, reg["pair"]))

    text = render(reg, p, s, outcomes, cells, gaps, dev, checks, prov)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "V4_TEST_RESULTS.md").write_text(text, encoding="utf-8", newline="\n")
    for src, dst in (("primary.csv", "test_primary.csv"), ("secondary.csv", "test_secondary.csv"),
                     ("outcomes.json", "test_outcomes.json"),
                     ("prereg_provenance.json", "test_prereg_provenance.json")):
        shutil.copyfile(RUN / src, OUT / dst)
    cells.to_csv(OUT / "test_exploratory_cells.csv", index=False)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
