"""Every number that depends on the trust labels, with ONE consensus rule for both properties:
ensemble standard deviation below 0.05 (eV/atom for formation energy, eV for band gap). Agreement is unchanged
(the fixed rule, 70 percent of atoms or the sign of the mean attribution), on the test and external sets.

Writes results/tables/numbers.json and element_rules.json. Importable: test, ext, num, rules.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "results" / "tables"
OUT.mkdir(exist_ok=True)
CUT, TOL = 0.05, {"ef": 0.05, "bg": 0.25}
PROP = {"ef": "formation_energy_per_atom", "bg": "band_gap"}
stats = json.load(open(ROOT / "data" / "property_stats.json"))


def scen(conf, agreed):
    return np.where(conf & agreed, "A", np.where(conf, "B", np.where(agreed, "C", "D")))


tp = pd.read_csv(RES / "test_predictions.csv")
raw = pd.read_csv(RES / "external_ood" / "ext_predictions.csv")
test, ext, num = {}, {}, {}
for k, p in PROP.items():
    x = pd.read_csv(RES / "xai_results" / f"xai_{p}.csv")
    assert np.allclose(x["prediction"], tp[p + "_pred"], atol=1e-4)
    test[k] = x.assign(true=tp[p + "_true"], err=(tp[p + "_true"] - x["prediction"]).abs(),
                       sigma=x["uncertainty"], agreed=x["scenario"].isin(["A", "C"]))
    ext[k] = pd.DataFrame({"pred": raw[p + "_pred"], "label": raw[p + "_label"], "err": raw[p + "_abs_err"],
                           "sigma": raw[p + "_std"], "cv": raw[p + "_cv"],
                           "agreed": raw[p + "_scenario_fixed"].isin(["A", "C"])})
    for df in (test[k], ext[k]):
        df["scen"] = scen((df["sigma"] < CUT).values, df["agreed"].values)

for k, p in PROP.items():
    for name, df in (("test", test[k]), ("ext", ext[k])):
        err, s, tau = df["err"].values, df["scen"].values, TOL[k]
        base = (err <= tau).mean()

        def block(m):
            return {"n": int(m.sum()), "share": round(100 * m.mean(), 1), "mae": round(float(err[m].mean()), 3),
                    "within": round(100 * float((err[m] <= tau).mean()), 1),
                    "ef": round(float((err[m] <= tau).mean() / base), 2),
                    "mae_over_sd": round(float(err[m].mean() / stats[p]["std"]), 3)}

        d = {S: block(s == S) for S in "ABCD"}
        d.update(AB=block(np.isin(s, ["A", "B"])), CD=block(np.isin(s, ["C", "D"])), all=block(np.ones(len(s), bool)))
        hi, good = df["sigma"].values < CUT, err <= tau
        a, b, c, e = (hi & good).sum(), (hi & ~good).sum(), (~hi & good).sum(), (~hi & ~good).sum()
        d["odds_ratio"] = round(float(a * e / (b * c)), 1)
        d["spearman_sigma_err"] = round(float(spearmanr(df["sigma"], err).correlation), 2)
        d["spearman_cv_err"] = round(float(spearmanr(df["cv"], err).correlation), 2)
        num[f"{k}_{name}"] = d
    e = ext[k]
    for key, m in (("spearman_all", np.ones(len(e), bool)), ("spearman_conf", (e["sigma"] < CUT).values),
                   ("spearman_A", (e["scen"] == "A").values)):
        num[f"{k}_ext"][key] = round(float(spearmanr(e["pred"][m], e["label"][m]).correlation), 3)
    num[f"{k}_ext"]["JARVIS_metals_in_A"] = int(((e["scen"] == "A") & (e["label"] == 0)).sum())

# relative-spread definition, for the Supporting Information comparison
for k in PROP:
    for name, df in (("test", test[k]), ("ext", ext[k])):
        conf = (df["cv"] < 0.10).values
        ag, err, tau = df["agreed"].values, df["err"].values, TOL[k]
        A = conf & ag
        hi = conf
        num[f"{k}_{name}"]["cv_rule"] = {
            "A_share": round(100 * float(A.mean()), 1), "A_n": int(A.sum()), "A_mae": round(float(err[A].mean()), 3),
            "A_within": round(100 * float((err[A] <= tau).mean()), 1),
            "A_ef": round(float((err[A] <= tau).mean() / (err <= tau).mean()), 2),
            "AB_mae": round(float(err[hi].mean()), 3), "CD_mae": round(float(err[~hi].mean()), 3)}
# why the relative spread misorders formation energy: it divides by the size of the prediction
e = ext["ef"]
rel, ab = (e["cv"] < 0.10).values, (e["sigma"] < CUT).values
num["ef_reversal"] = {name: {"n": int(m.sum()), "median_sigma": round(float(e["sigma"][m].median()), 3),
                             "median_abs_pred": round(float(e["pred"][m].abs().median()), 2),
                             "mae": round(float(e["err"][m].mean()), 3)}
                      for name, m in (("cv_high_sigma_low", rel & ~ab), ("cv_low_sigma_low", ~rel & ab))}

# band-gap error by JARVIS gap range
e, A = ext["bg"], (ext["bg"]["scen"] == "A").values
lab, err = e["label"].values, e["err"].values
num["gap_bins"] = [[name, int(m.sum()), int((m & A).sum()), round(100 * float((m & A).sum() / m.sum()), 1),
                    round(float(err[m].mean()), 2), round(float(err[m & A].mean()), 2), round(float(err[m & ~A].mean()), 2)]
                   for name, m in (("0 (metal)", lab == 0), ("0 to 0.5", (lab > 0) & (lab <= .5)),
                                   ("0.5 to 1.5", (lab > .5) & (lab <= 1.5)), ("1.5 to 3", (lab > 1.5) & (lab <= 3)),
                                   ("above 3", lab > 3))]

# element rules over the Scenario A test predictions (mean per structure, then over structures)
detail = json.load(open(RES / "xai_results" / "xai_detailed.json"))
old = json.load(open(RES / "xai_results" / "xai_summary.json"))["formation_energy_per_atom_element_rules"]
rules = {}
for k, p in PROP.items():
    acc = {}
    for row, s in zip(detail, test[k]["scen"]):
        if s != "A":
            continue
        by = {}
        for el, v in zip(row["elements"], row[p + "_attrs"]):
            by.setdefault(el, []).append(v)
        for el, v in by.items():
            acc.setdefault(el, []).append(float(np.mean(v)))
    rules[k] = {el: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v),
                     "metal": old[el]["is_metal"] if el in old else None} for el, v in acc.items()}

(OUT / "numbers.json").write_text(json.dumps(num, indent=1))
(OUT / "element_rules.json").write_text(json.dumps(rules, indent=1))

if __name__ == "__main__":
    for key, v in num.items():
        print(key, json.dumps(v))
