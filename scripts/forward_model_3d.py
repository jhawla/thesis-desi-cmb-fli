"""Every intermediate product of one evaluation of the field-level model, for the 3D viewer.

One evaluation of the model of a run (its ``config/config.yaml`` and the observation and selection in
its ``config/truth.npz``) at an initial field drawn from the prior and every scalar at its ``loc_fid``.
The model is traced (numpyro) conditioned on the run's data; the steps between its recorded sites are
recomputed with the functions and inputs of ``FieldLevelModel.evolve`` and ``likelihood``, and each
recomputation is checked against the traced site (``exactness`` in meta.json). The outputs are the
data of ``figures/forward_model_3d/index.html`` (docs/pipeline.md 6):

    python scripts/forward_model_3d.py --run $SCRATCH/outputs/run_<ts>_<jobid> --seed 0

On a compute node: a full-resolution evaluation does not fit a login node.
"""

import argparse
import json
import time
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml
from numpyro.handlers import condition, seed, trace

from desi_cmb_fli.bricks import (
    add_png,
    band_limit,
    fNL_bias,
    get_cosmology,
    lagrangian_fog_velocity,
    lagrangian_weights,
    lin_power_interp,
    los_second_derivative,
    quenched_bias_relation,
    regular_pos,
    rsd,
    tophysical_mesh,
    tophysical_pos,
)
from desi_cmb_fli.cmb_lensing import compute_out_terms, convergence_Born_spherical, cut_shells
from desi_cmb_fli.metrics import spectrum
from desi_cmb_fli.model import get_model_from_config
from desi_cmb_fli.nbody import a2g, chi2a, lpt
from desi_cmb_fli.utils import chreshape, r2chshape, restore_model_state_from_truth
from desi_cmb_fli.validation import conditioning_params

jax.config.update("jax_enable_x64", True)  # as run_inference.py

REPO = Path(__file__).resolve().parents[1]
TERMS = ("b1", "b2", "bs2", "bn2", "b3", "bds2", "bs3")


def rel_err(x, ref):
    x, ref = np.asarray(x, dtype=float), np.asarray(ref, dtype=float)
    return float(np.max(np.abs(x - ref)) / max(np.max(np.abs(ref)), 1e-300))


def planes(field, phys_axis):
    """The three planes of a cubic field through the grid node nearest the observer."""
    i = [int(np.argmin(np.abs(c))) for c in phys_axis]
    f = np.asarray(field)
    return [f[i[0], :, :], f[:, i[1], :], f[:, :, i[2]]], i


def axis_coords(model, shape):
    """Observer-centred coordinate (Mpc/h) of the grid nodes along each axis (cell2phys_pos)."""
    box, center = np.asarray(model._sim_shape, float), np.asarray(model._sim_center, float)
    return [np.arange(n) * box[d] / n - box[d] / 2 + center[d] for d, n in enumerate(shape)]


class Blob:
    """Arrays appended to one binary file, indexed in meta.json."""

    def __init__(self, path):
        self.path, self.parts, self.size = path, [], 0

    def add(self, arr, dtype):
        a = np.ascontiguousarray(np.asarray(arr, dtype=dtype))
        pad = (-self.size) % 4
        if pad:
            self.parts.append(b"\0" * pad)
            self.size += pad
        entry = {
            "file": self.path.name,
            "offset": self.size,
            "dtype": np.dtype(dtype).name,
            "shape": list(a.shape),
        }
        self.parts.append(a.tobytes())
        self.size += a.nbytes
        return entry

    def write(self):
        self.path.write_bytes(b"".join(self.parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--run", type=Path, required=True, help="run directory (config/config.yaml, truth.npz)"
    )
    ap.add_argument(
        "--seed", type=int, default=0, help="seed of the initial field drawn from the prior"
    )
    ap.add_argument("--out", type=Path, default=REPO / "figures" / "forward_model_3d")
    ap.add_argument(
        "--slab", type=int, default=4, help="Lagrangian particle layers through the observer"
    )
    ap.add_argument(
        "--stride", type=int, default=2, help="lattice stride of the whole-box particle sample"
    )
    ap.add_argument("--tex", type=int, default=384, help="width of the per-shell kappa textures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    clock = {}

    def tick(name, t0):
        clock[name] = round(time.time() - t0, 2)
        print(f"  {name}: {clock[name]} s", flush=True)
        return time.time()

    t = time.time()
    cfg = yaml.safe_load(open(args.run / "config" / "config.yaml"))
    truth = dict(np.load(args.run / "config" / "truth.npz"))
    model, _ = get_model_from_config(cfg)
    restore_model_state_from_truth(model, truth)
    gxy, cmb = bool(model.galaxies_enabled), bool(model.cmb_enabled)
    data = {}
    if gxy:
        data["obs"] = jnp.asarray(truth["obs"])
    if cmb:
        data["kappa_obs"] = jnp.asarray(truth["kappa_obs_packed"])
    base = conditioning_params(model)
    model.reset()
    latents = model.reparam(base, inv=True)  # every scalar at loc_fid; the field is drawn
    t = tick("model", t)

    tr = trace(
        seed(
            condition(condition(model._model, data=data), data=latents), rng_seed=jr.key(args.seed)
        )
    ).get_trace()
    t = tick("trace", t)
    val = {k: s["value"] for k, s in tr.items()}
    loglik = {}
    for name, s in tr.items():
        if s["type"] == "sample":
            lp = s["fn"].log_prob(s["value"])
            loglik[name] = float(jnp.sum(lp))
    log_terms = {
        "galaxies": loglik.get("obs"),
        "kappa": loglik.get("kappa_obs"),
        "field prior": loglik.get(model.groups["init"][0] + "_"),
        "scalar priors and Jacobians": float(
            sum(
                v
                for k, v in loglik.items()
                if k not in ("obs", "kappa_obs", model.groups["init"][0] + "_")
            )
        ),
    }

    # --- the steps of evolve(), with its calls and inputs ---
    cosmo = {k: val[k] for k in model.groups["cosmo"]}
    bias = {k: val[k] for k in model.groups["bias"]}
    png = {k: val[k] for k in model.groups.get("png", [])}
    cosmology = get_cosmology(**cosmo)
    init_mesh = val[model.groups["init"][0]]
    evol, ptcl, init_shape = (
        tuple(int(s) for s in x) for x in (model.evol_shape, model.ptcl_shape, model.init_shape)
    )
    center, bshape = model._sim_center, model._sim_shape
    init_evol_grid = chreshape(init_mesh, r2chshape(evol))
    pos0 = regular_pos(evol, ptcl)
    _, _, _, a0 = tophysical_pos(
        pos0,
        center,
        bshape,
        evol,
        cosmology,
        a_obs=model.a_obs,
        curved_sky=model.curved_sky,
        los=model.los,
    )
    fNL_bp, fNL_bpd, init_evol = 0.0, 0.0, init_evol_grid
    if model.png_type is not None:
        fNL_bp, fNL_bpd = fNL_bias(
            png.get("fNL", 0.0),
            bias["b1"],
            bias["b2"],
            p=1.0,
            png_type=model.png_type,
            fNL_bp=png.get("fNL_bp", 0.0),
            fNL_bpd=png.get("fNL_bpd", 0.0),
        )
        init_evol = add_png(cosmology, png.get("fNL", 0.0), init_evol_grid, bshape)
        init_evol = chreshape(chreshape(init_evol, r2chshape(init_shape)), r2chshape(evol))
    cosmology._workspace = {}
    dpos1, _ = lpt(
        cosmology, init_mesh=init_evol, pos=pos0, a=a0, order=1, grad_fd=False, lap_fd=False
    )
    cosmology._workspace = {}
    dpos, vel = lpt(
        cosmology,
        init_mesh=init_evol,
        pos=pos0,
        a=a0,
        order=model.lpt_order,
        grad_fd=False,
        lap_fd=False,
    )
    pos = pos0 + dpos
    exact = {"lpt_pos": rel_err(pos, val["lpt_pos"])}
    t = tick("lpt", t)

    cell_evol = np.asarray(bshape) / np.asarray(evol)
    phys0 = np.asarray(
        tophysical_pos(
            pos0,
            center,
            bshape,
            evol,
            cosmology,
            a_obs=model.a_obs,
            curved_sky=model.curved_sky,
            los=model.los,
        )[0]
    )
    psi1, psi2 = np.asarray(dpos1) * cell_evol, (np.asarray(dpos) - np.asarray(dpos1)) * cell_evol

    out_g = {}
    if gxy:
        bias_w = {k: v for k, v in bias.items() if k not in ("bnpar", "bfog")}
        a_b1 = model.a_fid if model.bias_evolves else None
        w = lagrangian_weights(
            cosmology,
            a0,
            pos0,
            bshape,
            **bias_w,
            init_mesh=init_evol_grid,
            fNL_bp=fNL_bp,
            fNL_bpd=fNL_bpd,
            png_type=model.png_type,
            a_b1=a_b1,
        )
        exact["gxy_weights"] = rel_err(w, val["gxy_weights"])
        # Each operator's share: the weights at each particle's own biases with one term on.
        b_eff = {k: bias_w.get(k) for k in TERMS}
        if a_b1 is not None:
            g = a2g(cosmology, a0).squeeze()
            ratio = a2g(cosmology, jnp.asarray(a_b1)) / g
            b1_a = (1 + bias_w["b1"]) * ratio ** (
                bias_w.get("b1_alpha", 0.0) + bias_w.get("b1_curv", 0.0) * jnp.log(ratio)
            ) - 1
            (b2_a, bs2_a), (b2_r, bs2_r) = (
                quenched_bias_relation(b1_a),
                quenched_bias_relation(bias_w["b1"]),
            )
            b_eff.update(
                b1=b1_a,
                b2=bias_w["b2"] + bias_w.get("b2_slope", 1.0) * (b2_a - b2_r),
                bs2=bias_w["bs2"] + bs2_a - bs2_r,
            )
        terms = {}
        for name in TERMS:
            if b_eff[name] is None:
                continue
            one = {
                k: (b_eff[k] if k == name else (None if k in ("b3", "bds2", "bs3") else 0.0))
                for k in TERMS
            }
            terms[name] = (
                lagrangian_weights(
                    cosmology,
                    a0,
                    pos0,
                    bshape,
                    **one,
                    init_mesh=init_evol_grid,
                    png_type=None,
                    a_b1=None,
                )
                - 1.0
            )
        exact["bias terms sum"] = rel_err(1.0 + sum(terms.values()), w)
        t = tick("bias", t)

        _, _, los_part, a_part = tophysical_pos(
            pos,
            center,
            bshape,
            evol,
            cosmology,
            a_obs=model.a_obs,
            curved_sky=model.curved_sky,
            los=model.los,
        )
        fog, rsd_los = 0.0, None if model.los is None else los_part
        if model.los is not None:
            fog = lagrangian_fog_velocity(
                cosmology, a0, pos0, bshape, bias.get("bnpar", 0.0), init_evol_grid
            )
        d_kaiser = rsd(cosmology, vel, rsd_los, a_part, bshape, evol)
        d_rsd = rsd(cosmology, vel, rsd_los, a_part, bshape, evol, dvel=fog)
        pos_rsd = pos + d_rsd
        exact["rsd_pos"] = rel_err(pos_rsd, val["rsd_pos"])
        ppc = float(np.prod(model.ptcl_shape) / np.prod(model.paint_shape))
        paint = model.paint_and_deconv(pos_rsd, weights=w, from_shape=evol, crop=False) / ppc
        paint_fog = paint
        if model.gxy_fog:
            los_paint, _ = tophysical_mesh(
                center,
                bshape,
                model.paint_shape,
                cosmology,
                a_obs=model.a_obs,
                curved_sky=model.curved_sky,
                los=model.los,
            )
            paint_fog = paint + 0.5 * bias.get("bfog", 0.0) * los_second_derivative(
                paint, los_paint, bshape
            )
        exact["gxy_mesh"] = rel_err(band_limit(paint_fog, model._sim_mesh), val["gxy_mesh"])
        t = tick("rsd and paint", t)

        sel_p, sel = getattr(model, "selec_paint", None), getattr(model, "selec_mesh", None)
        intens = (
            band_limit(paint_fog * sel_p, model._sim_mesh)
            if sel_p is not None
            else val["gxy_mesh"] * (1.0 if sel is None else sel)
        )
        nbar = model.gxy_count * (1.0 if sel is None else jnp.asarray(sel))
        alpha = jnp.ones(model.mesh_shape)
        ngb = model.gxy_ngbar_free and getattr(model, "gxy_shell_id", None) is not None
        if ngb:
            alpha = model._ngbar_alpha_field(
                jnp.stack([val[f"ngbar_{b}"] for b in range(model.n_gxy_shells)])
            )
        mean = model.gxy_count * alpha * intens
        fn = tr["obs"]["fn"]
        base_fn = getattr(fn, "base_dist", fn)
        exact["galaxy mean"] = rel_err(mean, base_fn.loc)
        mask = np.asarray(getattr(model, "gxy_occ_mask3d", np.ones(model.mesh_shape, bool)), bool)
        sigma = np.asarray(base_fn.scale)
        resid = np.where(mask, (np.asarray(data["obs"]) - np.asarray(mean)) / sigma, np.nan)
        lp_cell = np.where(mask, np.asarray(base_fn.log_prob(data["obs"])), np.nan)
        out_g = {
            "w": w,
            "terms": terms,
            "d_kaiser": d_kaiser,
            "d_fog": d_rsd - d_kaiser,
            "paint": paint,
            "paint_fog": paint_fog,
            "sel_p": sel_p,
            "intens": intens,
            "nbar": nbar,
            "alpha": alpha,
            "mean": mean,
            "sigma": sigma,
            "resid": resid,
            "lp_cell": lp_cell,
            "mask": mask,
        }
        t = tick("galaxy likelihood", t)

    out_k = {}
    if cmb:
        pos_cmb = pos * jnp.asarray(
            np.asarray(model.mesh_shape) / np.asarray(evol), dtype=pos.dtype
        )
        shells = convergence_Born_spherical(
            cosmology,
            pos_cmb,
            model.box_shape,
            model.mesh_shape,
            model.observer_position,
            model.cmb_r_shells,
            model.cmb_d_r,
            model.cmb_proj_nside,
            model.cmb_proj_sim_mask,
            model.cmb_z_source,
            model.t_enter,
            model.t_exit,
            return_full=True,
            shell_weights=model.cmb_shell_weights,
            per_shell=True,
        )
        nside_p = int(model.cmb_proj_nside)
        taper = model.cmb_shell_taper
        if taper is None:
            taper = np.ones((len(model.cmb_r_shells), 2 * nside_p + 1))
        cut = jnp.stack(
            [cut_shells(shells[s : s + 1], taper[s : s + 1], nside_p) for s in range(len(shells))]
        )
        exact["kappa_pred"] = rel_err(cut.sum(0), val["kappa_pred"])
        cl_out = None
        if model.full_los_correction:
            cl_out, gain = compute_out_terms(
                cosmology,
                model.ell_1d,
                model.chi_high_z_max,
                model.cmb_shells,
                mode=model.cl_out_mode,
                cl_cached=model.cl_out_cached,
                gain_cached=model.cmb_out_gain,
                window2=model.cmb_los_window2 * model.cmb_los_limber,
            )
            _, km = cut_shells(shells, taper, nside_p, gain, model.cmb_gain_rows)
            exact["kappa_mean"] = rel_err(km, val["kappa_mean"])
        if model.cmb_likelihood_mode != "diagonal":
            raise NotImplementedError(
                "per-multipole outputs need cmb_lensing.likelihood_mode: diagonal"
            )
        fn = tr["kappa_obs"]["fn"]
        u_obs, u_mean, u_sd = (np.asarray(x) for x in (data["kappa_obs"], fn.loc, fn.scale))
        l_of_u, half = np.asarray(model.cmb_l_of_u).astype(int), np.asarray(model.cmb_u_half)
        lmax = int(model.cmb_lmax)
        n_l = np.bincount(l_of_u, minlength=lmax + 1)
        per_l = lambda x: np.bincount(l_of_u, weights=x, minlength=lmax + 1) / np.maximum(n_l, 1)  # noqa: E731
        out_k = {
            "shells": shells,
            "cut": cut,
            "cl_out": cl_out,
            "nside_p": nside_p,
            "cl_mean": per_l((u_mean / half) ** 2),
            "cl_obs": per_l((u_obs / half) ** 2),
            "cl_var": per_l((u_sd / half) ** 2),
            "chi2_l": per_l(((u_obs - u_mean) / u_sd) ** 2),
            "lp_l": np.bincount(
                l_of_u, weights=np.asarray(fn.log_prob(data["kappa_obs"])), minlength=lmax + 1
            ),
        }
        t = tick("kappa", t)

    # --- outputs ---
    print("exactness (max |recomputed - traced| / max |traced|):", exact, flush=True)
    blob_f, blob_p, blob_k, blob_v = (
        Blob(args.out / f) for f in ("fields.bin", "particles.bin", "kappa.bin", "volumes.bin")
    )
    fields, grids = {}, {}

    def grid(name, shape, note):
        shape = [int(s) for s in shape]
        cell = float(np.asarray(bshape)[0] / shape[0])
        grids[name] = {"shape": shape, "cell": cell, "k_nyquist": float(np.pi / cell), "note": note}

    grid("init", init_shape, "the inferred linear field")
    grid("evol", evol, "2LPT and the bias operators (Fourier-padded); one particle per cell")
    grid(
        "paint", model.paint_shape, "galaxy painting (CIC, interlaced), FoG counterterm, selection"
    )
    grid("final", model.mesh_shape, "galaxy likelihood: one Gaussian per cell")

    def add_field(name, arr, shape_name, label, cmap, sym=False, unit="", volume=False):
        arr = np.asarray(arr, dtype=float)
        coords = axis_coords(model, arr.shape)
        pl, idx = planes(arr, coords)
        fin = arr[np.isfinite(arr)]
        if sym:
            v = float(np.percentile(np.abs(fin), 99.5)) if fin.size else 1.0
            lo, hi = -v, v
        else:
            lo, hi = (
                (float(np.percentile(fin, 0.5)), float(np.percentile(fin, 99.5)))
                if fin.size
                else (0, 1)
            )
        fields[name] = {
            "grid": shape_name,
            "label": label,
            "cmap": cmap,
            "unit": unit,
            "range": [lo, hi],
            "plane_index": idx,
            "plane_coord": [float(coords[d][idx[d]]) for d in range(3)],
            "axis0": [float(coords[d][0]) for d in range(3)],
            "stats": {
                "mean": float(np.mean(fin)),
                "std": float(np.std(fin)),
                "min": float(np.min(fin)),
                "max": float(np.max(fin)),
            },
            "planes": [blob_f.add(p, np.float32) for p in pl],
        }
        if volume:  # every cell, 8 bits over [min, max] for the 3D view; 0 = outside the survey
            lo8, hi8 = float(np.min(fin)), float(np.max(fin))
            q = np.clip(np.round((arr - lo8) / (hi8 - lo8) * 254) + 1, 1, 255)
            fields[name]["volume"] = {
                **blob_v.add(np.where(np.isfinite(arr), q, 0), np.uint8),
                "lo": lo8,
                "hi": hi8,
            }

    latent = np.asarray(val[model.groups["init"][0] + "_"])
    add_field(
        "latent",
        latent,
        "init",
        "sampled latent: the Fourier modes of the field in the sampler's units (real packing of the Hermitian modes, not a map; prior std the Kaiser scale)",
        "RdBu_r",
        sym=True,
    )
    delta_l = np.asarray(jnp.fft.irfftn(init_mesh))
    add_field(
        "delta_L",
        delta_l,
        "init",
        "linear density at a = 1 on the init grid",
        "RdBu_r",
        sym=True,
        volume=True,
    )
    add_field(
        "delta_L_evol",
        np.asarray(jnp.fft.irfftn(init_evol_grid)),
        "evol",
        "the same field Fourier-padded onto the evolution grid",
        "RdBu_r",
        sym=True,
    )
    add_field(
        "matter",
        np.asarray(val["matter_mesh"]) - 1.0,
        "final",
        "painted matter delta_m (diagnostic only: the kappa likelihood integrates the particles)",
        "RdBu_r",
        sym=True,
        volume=True,
    )
    if gxy:
        add_field(
            "gxy_paint",
            np.asarray(out_g["paint"]) - 1.0,
            "paint",
            "weighted particles painted, 1 + delta_g - 1",
            "RdBu_r",
            sym=True,
        )
        add_field(
            "gxy_paint_fog",
            np.asarray(out_g["paint_fog"]) - 1.0,
            "paint",
            "after the FoG counterterm (1 + bfog d_par^2 / 2)",
            "RdBu_r",
            sym=True,
            volume=True,
        )
        if out_g["sel_p"] is not None:
            add_field(
                "selection", out_g["sel_p"], "paint", "selection S on the paint grid", "viridis"
            )
        add_field(
            "mean",
            np.where(out_g["mask"], np.asarray(out_g["mean"]), np.nan),
            "final",
            "predicted counts n_bar alpha <(1 + delta_g) S> in the observed cells",
            "viridis",
            unit="galaxies per cell",
            volume=True,
        )
        add_field(
            "obs",
            np.where(out_g["mask"], np.asarray(data["obs"]), np.nan),
            "final",
            "observed counts (the run's data)",
            "viridis",
            unit="galaxies per cell",
            volume=True,
        )
        add_field(
            "sigma",
            np.where(out_g["mask"], out_g["sigma"], np.nan),
            "final",
            "noise std s_e (1 + s_ed delta_m) sqrt(n_bar S)",
            "viridis",
            unit="galaxies per cell",
        )
        add_field(
            "resid",
            out_g["resid"],
            "final",
            "(observed - predicted) / std",
            "RdBu_r",
            sym=True,
            volume=True,
        )
        add_field("lp_cell", out_g["lp_cell"], "final", "log-likelihood per cell", "viridis")
        if ngb:
            add_field(
                "alpha",
                np.where(out_g["mask"], np.asarray(out_g["alpha"]), np.nan),
                "final",
                "free mean density per radial shell (ngbars)",
                "viridis",
            )

    # Particles: every particle of the Lagrangian layers nearest the observer, and a lattice sample.
    nx, ny, nz = ptcl
    kz = np.argsort(np.abs(phys0.reshape(nx, ny, nz, 3)[0, 0, :, 2]))[: args.slab]
    kz = np.sort(kz)
    idx_slab = (np.arange(nx * ny)[:, None] * nz + kz[None, :]).reshape(-1)
    s = args.stride
    ii = np.arange(0, nx, s)
    idx_box = ((ii[:, None, None] * ny + ii[None, :, None]) * nz + ii[None, None, :]).reshape(-1)
    zp = 1.0 / np.asarray(a0).reshape(-1) - 1.0
    cell_v = cell_evol

    def part_set(idx, full):
        d = {} if not full else {"q": blob_p.add(phys0[idx], np.float32)}
        d |= {
            "z": blob_p.add(zp[idx], np.float16),
            "psi1": blob_p.add(psi1[idx], np.float16),
            "psi2": blob_p.add(psi2[idx], np.float16),
        }
        if gxy:
            d["w"] = blob_p.add(np.asarray(out_g["w"])[idx], np.float16)
            d["rsd"] = blob_p.add(np.asarray(out_g["d_kaiser"])[idx] * cell_v, np.float16)
            d["fog"] = blob_p.add(np.asarray(out_g["d_fog"])[idx] * cell_v, np.float16)
            if full:
                d["terms"] = {
                    k: blob_p.add(np.asarray(v)[idx], np.float16) for k, v in out_g["terms"].items()
                }
        return {"n": int(idx.size), "arrays": d}

    particles = {
        "slab": part_set(idx_slab, True),
        "box": {
            **part_set(idx_box, False),
            "lattice": {  # q of the sample: origin + (i, j, k) step, k fastest
                "m": int(ii.size),
                "origin": [float(x) for x in phys0[0]],
                "step": float(cell_evol[0] * s),
            },
        },
        "slab_layers_z": [float(phys0.reshape(nx, ny, nz, 3)[0, 0, k, 2]) for k in kz],
        "stride": s,
        "n_total": int(nx * ny * nz),
        "stats": {
            "psi1_rms": float(np.sqrt(np.mean(np.sum(psi1**2, -1)))),
            "psi2_rms": float(np.sqrt(np.mean(np.sum(psi2**2, -1)))),
        },
    }
    if gxy:
        wa = np.asarray(out_g["w"])
        particles["stats"].update(
            w_mean=float(wa.mean()),
            w_std=float(wa.std()),
            w_negative=float(np.mean(wa < 0)),
            rsd_rms=float(
                np.sqrt(np.mean(np.sum((np.asarray(out_g["d_kaiser"]) * cell_v) ** 2, -1)))
            ),
            fog_rms=float(np.sqrt(np.mean(np.sum((np.asarray(out_g["d_fog"]) * cell_v) ** 2, -1)))),
            terms_std={k: float(np.std(np.asarray(v))) for k, v in out_g["terms"].items()},
        )
    t = tick("particles", t)

    kap = {}
    if cmb:
        nside_p = out_k["nside_p"]
        W = args.tex
        th = (np.arange(W // 2) + 0.5) / (W // 2) * np.pi
        ph = (np.arange(W) + 0.5) / W * 2 * np.pi
        eq = hp.ang2pix(nside_p, th[:, None], ph[None, :])
        proj = hp.projector.MollweideProj(xsize=1000)
        moll = proj.projmap(
            np.arange(hp.nside2npix(nside_p), dtype=float),
            lambda x, y, z: hp.vec2pix(nside_p, x, y, z),
        )
        moll = np.where(np.isfinite(moll), moll, -1).astype(np.int32)
        shells, cutm = np.asarray(out_k["shells"]), np.asarray(out_k["cut"])
        kobs = np.asarray(truth["kappa_obs"], dtype=float)
        lmax = int(model.cmb_lmax)

        def band(m):  # what the likelihood reads: the a_lm to l = lmax (2 nside)
            return hp.alm2map(hp.map2alm(m, lmax=lmax, iter=0), nside_p, lmax=lmax)

        native = {
            "kappa_pred": np.asarray(val["kappa_pred"]),
            "kappa_mean": np.asarray(val["kappa_mean"]),
            "kappa_obs": kobs,
            "kappa_resid": kobs - np.asarray(val["kappa_mean"]),
        }
        maps = {k: band(v) for k, v in native.items()}
        maps.update({k + "_native": v for k, v in native.items()})
        shells_bl, cut_bl = (np.stack([band(m) for m in x]) for x in (shells, cutm))
        kap = {
            "nside_proj": nside_p,
            "nside": int(model.cmb_nside),
            "lmax": lmax,
            "r_shells": [float(r) for r in model.cmb_r_shells],
            "d_r": float(model.cmb_d_r),
            "z_shells": [float(1 / a - 1) for a in np.asarray(chi2a(cosmology, model.cmb_r_shells))],
            "shell_weights": model.cmb_shell_weights,
            "chi_max_model": float(model.cmb_chi_max_model),
            "chi_high_z_max": float(getattr(model, "chi_high_z_max", 0) or 0),
            "tex": [W // 2, W],
            "shells_raw": blob_k.add(shells_bl[:, eq], np.float16),
            "shells_cut": blob_k.add(cut_bl[:, eq], np.float16),
            "shells_raw_native": blob_k.add(shells[:, eq], np.float16),
            "shells_cut_native": blob_k.add(cutm[:, eq], np.float16),
            "shell_std": [
                [float(np.std(a)), float(np.std(b))] for a, b in zip(shells_bl, cut_bl, strict=True)
            ],
            "shell_std_native": [
                [float(np.std(a)), float(np.std(b))] for a, b in zip(shells, cutm, strict=True)
            ],
            "taper_lmax": [int(np.max(np.flatnonzero(r > 1e-3))) for r in np.asarray(taper)],
            "moll": blob_k.add(moll, np.int32),
            "maps": {
                k: {**blob_k.add(v, np.float16), "std": float(np.std(v))} for k, v in maps.items()
            },
            "maps_eq": {k: blob_k.add(v[eq], np.float16) for k, v in maps.items()},
            "ell": list(range(lmax + 1)),
            "nell": [float(x) for x in np.asarray(model.nell_1d)[: lmax + 1]],
            "cl_out": None
            if out_k["cl_out"] is None
            else [float(x) for x in np.asarray(out_k["cl_out"])[: lmax + 1]],
            "cl_mean": out_k["cl_mean"].tolist(),
            "cl_obs": out_k["cl_obs"].tolist(),
            "cl_var": out_k["cl_var"].tolist(),
            "chi2_l": out_k["chi2_l"].tolist(),
            "loglik_l": out_k["lp_l"].tolist(),
        }
        t = tick("kappa outputs", t)

    # Power spectrum of the linear field against the model's P_lin(k, a = 1).
    kf = 2 * np.pi / float(np.asarray(bshape)[0])
    k_edges = np.arange(0.5 * kf, float(grids["init"]["k_nyquist"]) + kf, kf)
    kk, pk = spectrum(delta_l, box_shape=np.asarray(bshape), kedges=k_edges)
    pth = np.asarray(lin_power_interp(cosmology)(jnp.asarray(kk)))

    blob_f.write(), blob_p.write(), blob_k.write(), blob_v.write()
    from matplotlib import colormaps

    meta = {
        "run": args.run.name,
        "config": cfg.get("slurm", {}).get("job_name", ""),
        "seed": args.seed,
        "box": [float(b) for b in bshape],
        "observer": [float(x) for x in model.observer_position],
        "grids": grids,
        "fields": fields,
        "particles": particles,
        "kappa": kap,
        "params": {
            k: float(np.asarray(val[k])) for k in sorted(base) if k in val and np.ndim(val[k]) == 0
        },
        "fixed": list(cfg.get("mcmc", {}).get("fixed_params", [])),
        "loglik": log_terms,
        "exactness": exact,
        "gxy": {
            "chi_range": [float(x) for x in np.asarray(truth.get("chi_range_gxy", [0, 0]))],
            "count_per_cell": float(model.gxy_count),
            "bias_order": int(getattr(model, "bias_order", 2)),
            "n_cells_used": int(out_g["mask"].sum()) if gxy else 0,
        },
        "pk_linear": {
            "k": np.asarray(kk).tolist(),
            "measured": np.asarray(pk).ravel().tolist(),
            "theory": pth.tolist(),
        },
        "lpt_order": int(model.lpt_order),
        "timings_cpu_s": clock,
        "cmaps": {
            n: (np.asarray(colormaps[n](np.linspace(0, 1, 256)))[:, :3] * 255)
            .round()
            .astype(int)
            .ravel()
            .tolist()
            for n in ("viridis", "RdBu_r", "magma")
        },
    }
    (args.out / "meta.json").write_text(json.dumps(meta))
    print(
        f"wrote {args.out}: "
        + ", ".join(
            f"{p.name} {p.stat().st_size / 1e6:.1f} MB" for p in sorted(args.out.glob("*.*"))
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
