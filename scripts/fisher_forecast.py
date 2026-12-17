#!/usr/bin/env python
"""Fisher forecast of a run config: the one Fisher every comparison of the paper uses (docs/pipeline.md §6).

Everything comes from the run config: the parameters the run samples (the model's scalar latents but the config's
fixed ones) with the priors of its latents, the final grid's cell, the held galaxy noise, the bias evolution, and
kappa's geometry, noise and line of sight (as signal with cl_out_mode exact). The point is the truth cosmology with
the true-IC Newton biases (scripts/galaxy_likelihood_profile.py --mode newton, default
figures/galaxy_likelihood_profile/<config>_newton.json).

- Galaxies (login node, minutes): P and P+B (fisher.galaxy_pb_fisher, tree level), kappa alone
  (C_l^kk, fisher.angular_fisher_cosmo), joint = galaxies + kappa's increment F[galaxy shells + kappa] - F[galaxy
  shells]. The parameters the run samples that the tree-level n-point model does not hold (order-3 biases, the
  per-shell mean densities) are listed and left out.

    python scripts/fisher_forecast.py --config CFG [--newton JSON]

Output: figures/fisher_forecast/<config>.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from desi_cmb_fli import fisher as fi
from desi_cmb_fli.model import default_config, get_model_from_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/fisher_forecast"
# value of a bias term the model does not sample (feature off)
OFF = {
    "b2": 0.0,
    "bs2": 0.0,
    "bn2": 0.0,
    "bnpar": 0.0,
    "b1_alpha": 0.0,
    "bfog": 0.0,
    "b2_slope": 1.0,
    "b1_curv": 0.0,
}
OUTSIDE_NPOINT = ("b3", "bds2", "bs3")  # one loop in P, beyond tree level in B
KAPPA_SEES = (
    "Omega_m",
    "sigma8",
    "b1",
    "bn2",
    "b1_alpha",
    "b1_curv",
)  # what the angular spectra depend on


def load(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    # the model's priors under the config's, as get_model_from_config merges them
    cfg["latents"] = {
        p: {**d, **cfg.get("latents", {}).get(p, {})} for p, d in default_config["latents"].items()
    }
    model, _ = get_model_from_config(cfg)
    fixed = list(cfg.get("mcmc", {}).get("fixed_params", []))
    return cfg, model, [p for p in model.sampled_scalar_latents() if p not in fixed], fixed


def newton_point(cfg, cfg_path, newton_path, galaxies):
    """The truth cosmology, and with galaxies the biases of the true-IC Newton fit at the true amplitude."""
    truth = {**cfg.get("truth_params", {}), **cfg.get("abacus_truth_params", {})}
    point = {p: float(truth[p]) for p in ("Omega_m", "sigma8")}
    if not galaxies:
        return point, None
    path = Path(
        newton_path or ROOT / f"figures/galaxy_likelihood_profile/{Path(cfg_path).stem}_newton.json"
    )
    if not path.exists():
        raise SystemExit(
            f"no Newton fit {path}: run scripts/galaxy_likelihood_profile.py --mode newton, or --newton"
        )
    return point | {k: float(v) for k, v in json.loads(path.read_text())["biases_A1"].items()}, str(
        path
    )


def npoint(cfg, model, sampled, fixed, point):
    cmb, gxy = bool(model.cmb_enabled), bool(model.galaxies_enabled)
    outside = [p for p in sampled if p in OUTSIDE_NPOINT or p.startswith("ngbar_")]
    unknown = [p for p in sampled if p not in fi.PB_PARAMS and p not in outside]
    if unknown:  # a sampled parameter the n-point model has no term for: say so rather than hold it
        raise SystemExit(f"no n-point Fisher term for {unknown}")
    free = [p for p in sampled if p in fi.PB_PARAMS]
    lat = cfg["latents"]
    prior = fi.prior_fisher(lat, free)
    z_source = float(cfg.get("cmb_lensing", {}).get("z_source", 1089.28))
    bgs = fi.BackgroundCache(z_source=z_source)
    # a free parameter at the point, one the config holds at the run's value, a bias term the model lacks off, the
    # biases of a kappa-only model at its fiducial (they do not enter kappa)
    fid = {
        p: point[p]
        if p in free and p in point
        else float(model.loc_fid[p])
        if p in free or p in fixed or (p not in OFF and p in model.loc_fid)
        else OFF.get(p, 0.0)
        for p in fi.PB_PARAMS
    } | {"fNL": 0.0}
    fid["z_b1"] = fi.bias_reference_z(bgs(fid), fi.HUGE_LRG)
    res = {"free": free, "outside_npoint": outside, "fiducial": fid, "levels": {}}

    def store(name, F, names):
        C = np.linalg.inv(F)
        ic = [list(names).index(p) for p in ("Omega_m", "sigma8") if p in names]
        res["levels"][name] = {
            "params": list(names),
            "sigma": {p: float(np.sqrt(C[i, i])) for i, p in enumerate(names)},
            "cov_Om_s8": C[np.ix_(ic, ic)].tolist(),
        }
        print(
            f"  {name:14s} " + " ".join(f"{p} {np.sqrt(C[i, i]):.4g}" for i, p in enumerate(names)),
            flush=True,
        )

    if gxy:
        if "s_e" in sampled or "s_ed" in sampled:
            raise SystemExit(
                "n-point Fisher with the galaxy noise sampled: not implemented (the runs hold it)"
            )
        s_e = float(model.loc_fid["s_e"]) if model.gxy_stoch_noise else 1.0
        cell = float(cfg["model"]["cell_size"])
        bias_evol = model.bias_evolution if model.bias_evolves else "none"
        print(
            f"galaxies: cell {cell:g}, s_e {s_e:.4f}, bias_evolution {bias_evol}; free {free}; "
            f"outside the n-point model {outside}; point {fid}",
            flush=True,
        )
        FP, FB = fi.galaxy_pb_fisher(
            bgs, fid, free, fi.HUGE_LRG, cell, s_e=s_e, bias_evolution=bias_evol
        )
        store("galaxies P", FP + prior, free)
        store("galaxies P+B", FP + FB + prior, free)
    if cmb:
        c = cfg["cmb_lensing"]
        kappa = fi.kappa_geometry(cfg)
        kw = {
            "noise_scaling": float(c.get("cmb_noise_scaling", 1.0)),
            "nell": np.loadtxt(c["cmb_noise_nell"]),
            "los": "signal" if c.get("cl_out_mode") == "exact" else "noise",
        }
        p2 = ("Omega_m", "sigma8")
        Fk = fi.angular_fisher_cosmo(bgs, fid, fi.HUGE_LRG, kappa, "k", params=p2, **kw)
        store("kappa", Fk + fi.prior_fisher(lat, p2), p2)
        if gxy:
            ks = [p for p in free if p in KAPPA_SEES]
            dk = fi.angular_fisher_cosmo(
                bgs, fid, fi.HUGE_LRG, kappa, "gk", params=tuple(ks), **kw
            ) - fi.angular_fisher_cosmo(bgs, fid, fi.HUGE_LRG, kappa, "g", params=tuple(ks), **kw)
            dF = np.zeros((len(free), len(free)))
            ik = [free.index(p) for p in ks]
            dF[np.ix_(ik, ik)] = dk
            store("joint P", FP + dF + prior, free)
            store("joint P+B", FP + FB + dF + prior, free)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--newton",
        default=None,
        help="true-IC Newton fit (default: the config's, see the docstring)",
    )
    args = ap.parse_args()
    cfg, model, sampled, fixed = load(args.config)
    point, newton = newton_point(cfg, args.config, args.newton, model.galaxies_enabled)
    OUT.mkdir(parents=True, exist_ok=True)
    head = {"config": args.config, "newton": newton, "sampled": sampled}
    res = npoint(cfg, model, sampled, fixed, point)
    out = OUT / f"{Path(args.config).stem}.json"
    out.write_text(json.dumps(head | res, indent=1) + "\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
