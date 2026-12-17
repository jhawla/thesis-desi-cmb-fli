import json
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from jax import numpy as jnp
from jax_cosmo import Cosmology, constants
from jaxpm.painting import cic_read, scatter

from desi_cmb_fli.nbody import a2chi, a2f, a2g, chi2a, invlaplace_kernel, paint_kernel, rfftk
from desi_cmb_fli.utils import (
    cgh2rg,
    ch2rshape,
    chreshape,
    get_scaled_shape,
    r2chshape,
    radecrad2cart,
    rg2cgh,
    safe_div,
    std2trunc,
    trunc2std,
)

# [Planck2015 XIII](https://arxiv.org/abs/1502.01589) Table 4 final column (best fit)
Planck15 = partial(
    Cosmology,
    Omega_c=0.2589,
    Omega_b=0.04860,
    Omega_k=0.0,
    h=0.6774,
    n_s=0.9667,
    sigma8=0.8159,
    w0=-1.0,
    wa=0.0,
)

# [Planck 2018 VI](https://arxiv.org/abs/1807.06209) Table 2 final column (best fit)
Planck18 = partial(
    Cosmology,
    # Omega_m = 0.3111
    Omega_c=0.2607,
    Omega_b=0.0490,
    Omega_k=0.0,
    h=0.6766,
    n_s=0.9665,
    sigma8=0.8102,
    w0=-1.0,
    wa=0.0,
)

# AbacusSummit fiducial cosmology (from cosmoprimo.fiducial)
AbacusSummit0 = partial(
    Cosmology,
    Omega_c=0.26447041,
    Omega_b=0.04930169,
    Omega_k=0.0,
    h=0.6736,
    n_s=0.9649,
    sigma8=0.8076353990239834,
    w0=-1.0,
    wa=0.0,
)


def _tophat8_variance(k, pow):
    """sigma_8^2 of ``pow`` sampled at the log-spaced ``k`` (trapezoid in ln k)."""
    x = 8.0 * k
    w = 3.0 * (jnp.sin(x) - x * jnp.cos(x)) / x**3
    f = k**3 * pow * w**2 / (2.0 * jnp.pi**2)
    dlnk = jnp.diff(jnp.log(k))
    return jnp.sum(0.5 * (f[1:] + f[:-1]) * dlnk)


# ACE linear P_cb(k) emulator (jaxmapse network `mnuw0wacdm_class`, data/ace_pk_lin_cb), evaluated
# here without jaxmapse/flax. Inputs follow AbacusSummit c000: one 0.06 eV neutrino inside Omega_m,
# shape taken at the CLASS redshift of the Abacus ICs (z = 1); validated for Omega_m in
# ACE_OMEGA_M_RANGE (docs/pipeline.md §2.1, §7.11).
ACE_DIR = Path(__file__).resolve().parents[2] / "data/ace_pk_lin_cb"
ACE_MNU, ACE_Z = 0.06, 1.0
ACE_OMEGA_M_RANGE = (0.2, 0.55)


@lru_cache(maxsize=1)
def _ace_network():
    setup = json.loads((ACE_DIR / "nn_setup.json").read_text())
    w = np.load(ACE_DIR / "weights.npy")
    sizes = [setup["n_input_features"]]
    sizes += [
        setup["layers"][f"layer_{i + 1}"]["n_neurons"] for i in range(setup["n_hidden_layers"])
    ]
    sizes += [setup["n_output_features"]]
    layers, i = [], 0
    for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
        layers.append(
            (
                w[i : i + n_in * n_out].reshape(n_in, n_out),
                w[i + n_in * n_out : i + n_in * n_out + n_out],
            )
        )
        i += n_in * n_out + n_out
    assert i == w.size
    load = {
        name: np.load(ACE_DIR / f"{name}.npy")
        for name in ("k", "inminmax", "outminmax", "pca_mean", "pca_projection")
    }
    return layers, load


def _ace_log_transfer(omega_b, omega_c, omega_nu, k):
    """jaxmapse's analytic transfer baseline (``lcdm_transfer_function``), as ln T; k in 1/Mpc."""
    lk = jnp.log10(k)
    d = omega_c + omega_nu - omega_b
    inner = jnp.cos(
        lk / ((1.1964213875807956**-2.3661897652294015) / jnp.cos(lk / -1.8173117588773222))
    )
    t1 = ((0.731102574104348**lk + d) / 0.17522861267519874) ** lk
    t2 = 63.65597287231169 ** (lk + 0.0472474783701488) * (
        0.9899093975978591 ** (lk / (inner / 0.20037856443385513)) / d**0.7767030041348179
    )
    return (
        0.4971733969600907
        - 24.849067935704547
        - jnp.log(t1 + t2 + 0.14823981687164764 * (omega_b + omega_c + omega_nu))
    )


def _ace_power(cosmo, k):
    """
    Linear P_cb(k) [(Mpc/h)^3] of the ACE emulator at ``ACE_Z``, as jaxmapse returns it with D = 1
    and the A_s of AbacusSummit c000 (both drop out of the sigma8 renormalisation); ``k`` in h/Mpc.
    """
    layers, net = _ace_network()
    h = cosmo.h
    omega_b, omega_nu = cosmo.Omega_b * h**2, ACE_MNU / 93.14
    omega_c = cosmo.Omega_c * h**2 - omega_nu
    x = jnp.stack(
        [
            jnp.asarray(v, dtype=jnp.result_type(float))
            for v in (ACE_Z, 100.0 * h, omega_b, omega_c, ACE_MNU, cosmo.w0, cosmo.wa)
        ]
    )
    x = (x - net["inminmax"][:, 0]) / (net["inminmax"][:, 1] - net["inminmax"][:, 0])
    for j, (w, b) in enumerate(layers):
        x = x @ w + b
        if j < len(layers) - 1:
            x = jnp.tanh(x)
    x = x * (net["outminmax"][:, 1] - net["outminmax"][:, 0]) + net["outminmax"][:, 0]
    ratio = net["pca_mean"] + net["pca_projection"] @ x
    kg = net["k"]  # 1/Mpc
    # primordial A_s (k/0.05)^(n_s-1) k^-3 (k c)^4 with c in m/s, in logs: (k c)^4 overflows float32
    logp = (
        jnp.log(ratio)
        + 2 * _ace_log_transfer(omega_b, omega_c, omega_nu, kg)
        + np.log(2.083e-9 * 2.99792458e8**4)
        + (cosmo.n_s - 1) * np.log(kg / 0.05)
        + np.log(kg)
        + 3 * jnp.log(h)
    )
    return jnp.exp(jnp.interp(jnp.log(k), jnp.log(kg / h), logp))


def _is_one(a):
    return isinstance(a, int | float) and a == 1.0


def lin_power_interp(cosmo=Cosmology, a=1.0, n_interp=256):
    """
    Return a light emulation of the linear matter power spectrum: the ACE emulator's P_cb(k),
    normalised to the sigma8 of ``cosmo`` with the top hat at a = 1, grown to ``a`` with the
    background emulator's D(a).
    """
    ks = jnp.logspace(-4, 1, n_interp)
    pows = _ace_power(cosmo, ks)
    pows = pows * cosmo.sigma8**2 / _tophat8_variance(ks, pows)
    if not _is_one(a):
        pows = pows * a2g(cosmo, jnp.asarray(a)) ** 2
    logpows = jnp.log(pows)

    # Interpolate log P in k (semilogy); zero outside [ks[0], ks[-1]] (k = 0). The outside k are
    # moved inside before the interpolation and masked after: a -inf fill gives NaN second
    # derivatives (0 * inf in Hessian-vector products).
    def pow_fn(x):
        flat = x.reshape(-1)
        inside = (flat >= ks[0]) & (flat <= ks[-1])
        logp = jnp.interp(jnp.where(inside, flat, ks[0]), ks, logpows)
        return jnp.where(inside, jnp.exp(logp), 0.0).reshape(x.shape)

    return pow_fn


def lin_power_mesh(cosmo: Cosmology, mesh_shape, box_shape, a=1.0, n_interp=256):
    """
    Return linear matter power spectrum field.
    """
    pow_fn = lin_power_interp(cosmo, a=a, n_interp=n_interp)
    kvec = rfftk(mesh_shape)
    kmesh = (
        sum(
            (ki * (m / box_l)) ** 2
            for ki, m, box_l in zip(kvec, mesh_shape, box_shape, strict=False)
        )
        ** 0.5
    )
    return pow_fn(kmesh) * (mesh_shape / box_shape).prod()  # from [Mpc/h]^3 to cell units


def _kmesh_phys(mesh_shape, box_shape):
    """
    Return |k| field in physical h/Mpc units for an rfftn-shaped mesh.

    Our ``rfftk`` returns wavevectors in cell units, so physical wavenumbers are
    recovered as ``ki * (mesh_shape / box_shape)`` (same convention as ``lin_power_mesh``).
    """
    kvec = rfftk(mesh_shape)
    return (
        sum(
            (ki * (m / box_l)) ** 2
            for ki, m, box_l in zip(kvec, mesh_shape, box_shape, strict=False)
        )
        ** 0.5
    )


def trans_phi2delta_interp(cosmo: Cosmology, a=1.0, n_interp=256):
    """
    Return a light emulation of the transfer function M(k) from the primordial
    potential phi to the linear matter density field: delta(k) = M(k) phi(k).

    jax_cosmo has no A_s, so fallback on
    https://arxiv.org/pdf/1904.08859:

        M(k) = 2 rh^2 k^2 T_lin(k) D_norm(a) / (3 Omega_m)

    with T_lin(k) = sqrt(P_lin(k) / k^{n_s}) normalized to 1 as k -> 0, and
    D_norm(a) = D(a) / D(a_norm) * a_norm with a_norm in the matter-dominated era.
    """
    pow_fn = lin_power_interp(cosmo, a, n_interp=n_interp)
    ks = jnp.logspace(-4, 1, n_interp)
    pow_large = ks**cosmo.n_s  # primordial power spectrum on large scales
    pow_lin = pow_fn(ks)
    trans_lin = (pow_lin / pow_large / (pow_lin[0] / pow_large[0])) ** 0.5

    z_norm = 10.0  # in matter-dominated era
    a_norm = 1.0 / (1.0 + z_norm)
    normalized_growth_factor = a2g(cosmo, a) / a2g(cosmo, a_norm) * a_norm
    trans = (
        2.0 * constants.rh**2 * ks**2 * trans_lin * normalized_growth_factor / (3.0 * cosmo.Omega_m)
    )
    return lambda x: jnp.interp(x.reshape(-1), ks, trans, left=0.0, right=0.0).reshape(x.shape)


def add_png(cosmo: Cosmology, fNL, init_mesh, box_shape):
    """
    Add local-type Primordial Non-Gaussianity (PNG) to the linear matter density field.

    Faithful port of montecosmo: in the primordial potential,
    phi -> phi + fNL (phi^2 - <phi^2>), then map back to the density field.

    ``init_mesh`` is the Gaussian linear density field in Fourier space (rfftn, cell units).
    """
    mesh_shape = ch2rshape(init_mesh.shape)
    kmesh = _kmesh_phys(mesh_shape, box_shape)
    trans_phi2delta = trans_phi2delta_interp(cosmo)(kmesh)

    phi = jnp.fft.irfftn(safe_div(init_mesh, trans_phi2delta))
    phi2 = phi**2
    phi = phi + fNL * (phi2 - phi2.mean())
    init_mesh = trans_phi2delta * jnp.fft.rfftn(phi)

    return init_mesh


def b_phi(b1, p=1.0, delta_c=1.686):
    """
    Primordial scale-dependent bias parameter b_phi = 2 delta_c (b1 + 1 - p).

    ``b1`` is the Lagrangian linear bias (b1E = 1 + b1), matching ``lagrangian_weights``.
    p=1 for halos, p~1.6 for recent mergers, p~0.55 for stellar-mass-selected samples.
    See [Giannantonio&Porciani](http://arxiv.org/abs/0911.0017), [Barreira2022](https://arxiv.org/pdf/2107.06887).
    """
    return 2 * delta_c * (b1 + 1 - p)


def b_phi_delta(b1, b2, delta_c=1.686):
    """
    Primordial-density scale-dependent bias parameter b_{phi delta} = 2 (delta_c b2 - b1).

    See [Giannantonio&Porciani](http://arxiv.org/abs/0911.0017), [Barreira2022](https://arxiv.org/pdf/2107.06887).
    """
    return 2 * (delta_c * b2 - b1)


def fNL_bias(fNL, b1, b2, p=1.0, png_type=None, fNL_bp=0.0, fNL_bpd=0.0):
    """
    Return the effective scale-dependent bias amplitudes (fNL_bp, fNL_bpd)
    = (fNL b_phi, fNL b_{phi delta}) entering the galaxy bias.

    - png_type='fNL': derive them from the bias via the universality relation
      (b_phi = 2 delta_c (b1+1-p), b_phi_delta = 2 (delta_c b2 - b1)).
    - png_type='fNL_bias': use the free latents ``fNL_bp``, ``fNL_bpd`` directly.
    """
    if png_type == "fNL":
        return fNL * b_phi(b1, p), fNL * b_phi_delta(b1, b2)
    if png_type == "fNL_bias":
        return fNL_bp, fNL_bpd
    return 0.0, 0.0


def kaiser_posterior(delta_obs, cosmo: Cosmology, bE, a, box_shape, gxy_count, los=None):
    """
    Return posterior mean and std fields of the linear matter field (at a=1) given the observed field,
    by assuming Kaiser model. All fields are in fourier space.

    Noise level is fixed to 1 / gxy_count (pure shot noise).
    """
    # Compute linear matter power spectrum
    mesh_shape = ch2rshape(delta_obs.shape)
    pmeshk = lin_power_mesh(cosmo, mesh_shape, box_shape)
    boost = kaiser_boost(cosmo, a, bE, mesh_shape, los)

    gxy_count = jnp.asarray(gxy_count)
    noise = jnp.where(gxy_count > 0, 1.0 / gxy_count, jnp.inf)
    stds = (pmeshk / (1 + boost**2 * pmeshk / noise)) ** 0.5
    means = stds**2 / noise * boost * delta_obs
    return means, stds


def get_cosmology(**cosmo) -> Cosmology:
    """
    Return full cosmology object from cosmological params.

    The reference cosmology is AbacusSummit0 so that the fiducial background
    matches the AbacusSummit c000 mocks and the Abacus-calibrated background
    emulator (see nbody._is_abacus_background).
    """
    ref_cosmo = AbacusSummit0
    kwargs = ref_cosmo.keywords.copy()
    valid_keys = set(kwargs) | {"Omega_m"}
    nuisance_keys = {
        "b1",
        "b1_alpha",
        "b2",
        "bs2",
        "bn2",
        "bnpar",
        "bfog",
        "b2_slope",
        "b1_curv",
        "b3",
        "bds2",
        "bs3",
        "fNL",
        "fNL_bp",
        "fNL_bpd",
        "s_e",
        "s_ed",
        "s_ek2",
    }
    unknown = set(cosmo) - valid_keys - nuisance_keys
    unknown = {k for k in unknown if not str(k).startswith("ngbar")}  # per-shell ngbars
    if unknown:
        raise ValueError(f"Unknown cosmology parameter(s): {sorted(unknown)}")

    if "Omega_m" in cosmo:
        kwargs["Omega_c"] = cosmo["Omega_m"] - kwargs["Omega_b"]

    for key, value in cosmo.items():
        if key in kwargs:
            kwargs[key] = value

    return Cosmology(**kwargs)


def regular_pos(mesh_shape: tuple, ptcl_shape: tuple | None = None):
    """
    Return regularly spaced particle positions in cell coordinates.
    """
    if ptcl_shape is None:
        ptcl_shape = mesh_shape

    pos = [
        jnp.linspace(0, float(m), int(p), endpoint=False)
        for m, p in zip(mesh_shape, ptcl_shape, strict=False)
    ]
    return jnp.stack(jnp.meshgrid(*pos, indexing="ij"), axis=-1).reshape(-1, 3)


def cic_paint_2d(mesh, positions, weight):
    """
    CIC (Cloud-In-Cell) painting onto a 2D grid.

    Parameters
    ----------
    mesh : array [Nx, Ny]
        2D grid to paint onto (typically zero-initialized).
    positions : array [N, 2]
        Particle positions in pixel units.
    weight : array [N]
        Per-particle weights.

    Returns
    -------
    mesh : array [Nx, Ny]
        Painted 2D grid.
    """
    nx, ny = mesh.shape
    pos_floor = jnp.floor(positions).astype(int)
    frac = positions - pos_floor

    # 4 CIC neighbors: (0,0), (1,0), (0,1), (1,1)
    dx = jnp.stack([1.0 - frac[:, 0], frac[:, 0]], axis=-1)  # (N, 2)
    dy = jnp.stack([1.0 - frac[:, 1], frac[:, 1]], axis=-1)  # (N, 2)

    # Non-periodic BC: particles outside the grid are discarded (not wrapped).
    for di in range(2):
        for dj in range(2):
            ix = pos_floor[:, 0] + di
            iy = pos_floor[:, 1] + dj
            valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            w = jnp.where(valid, weight * dx[:, di] * dy[:, dj], 0.0)
            ix = jnp.clip(ix, 0, nx - 1)
            iy = jnp.clip(iy, 0, ny - 1)
            mesh = mesh.at[ix, iy].add(w)

    return mesh


def cell2phys_pos(pos, box_center, box_shape, mesh_shape):
    """
    Convert cell coordinates to physical coordinates in Mpc/h.
    """
    pos = pos * (box_shape / mesh_shape)
    pos = pos - box_shape / 2.0
    pos = pos + box_center
    return pos


def phys2cell_pos(pos, box_center, box_shape, mesh_shape):
    """
    Convert physical coordinates in Mpc/h to cell coordinates.
    """
    pos = pos - box_center
    pos = pos + box_shape / 2.0
    pos = pos / (box_shape / mesh_shape)
    return pos


def cell2phys_vel(vel, box_shape, mesh_shape):
    """
    Convert cell velocities to physical velocities in Mpc/h.
    """
    return vel * (box_shape / mesh_shape)


def phys2cell_vel(vel, box_shape, mesh_shape):
    """
    Convert physical velocities in Mpc/h to cell velocities.
    """
    return vel / (box_shape / mesh_shape)


def radius_mesh(box_center, box_shape, mesh_shape, curved_sky=True, los=None):
    """
    Return radial comoving distance for each mesh cell center.
    """
    pos = regular_pos(mesh_shape)
    pos = cell2phys_pos(pos, box_center, box_shape, mesh_shape).reshape(tuple(mesh_shape) + (3,))

    if curved_sky:
        return jnp.linalg.norm(pos, axis=-1)

    if los is None:
        los = safe_div(box_center, jnp.linalg.norm(box_center))
    los = jnp.asarray(los) / jnp.linalg.norm(los)
    return jnp.abs((pos * los).sum(-1))


def tophysical_pos(
    pos, box_center, box_shape, mesh_shape, cosmo: Cosmology, a_obs=None, curved_sky=True, los=None
):
    """
    Return physical positions, radial distance, line-of-sight, and scale factor.
    """
    pos = cell2phys_pos(pos, box_center, box_shape, mesh_shape)
    if curved_sky:
        los_vec = safe_div(pos, jnp.linalg.norm(pos, axis=-1, keepdims=True))
        rpos = jnp.linalg.norm(pos, axis=-1, keepdims=True)
    else:
        if los is None:
            los = safe_div(box_center, jnp.linalg.norm(box_center))
        los = jnp.asarray(los) / jnp.linalg.norm(los)
        los_vec = los
        rpos = jnp.abs((pos * los).sum(-1, keepdims=True))

    if a_obs is None:
        a = chi2a(cosmo, rpos)
    else:
        a = a_obs
    return pos, rpos, los_vec, a


def tophysical_mesh(
    box_center, box_shape, mesh_shape, cosmo: Cosmology, a_obs=None, curved_sky=True, los=None
):
    """
    Return line-of-sight and scale-factor mesh.
    """
    pos = regular_pos(mesh_shape)
    pos = cell2phys_pos(pos, box_center, box_shape, mesh_shape).reshape(tuple(mesh_shape) + (3,))

    if curved_sky:
        los_mesh = safe_div(pos, jnp.linalg.norm(pos, axis=-1, keepdims=True))
        rmesh = jnp.linalg.norm(pos, axis=-1)
    else:
        if los is None:
            los = safe_div(box_center, jnp.linalg.norm(box_center))
        los = jnp.asarray(los) / jnp.linalg.norm(los)
        los_mesh = los
        rmesh = jnp.abs((pos * los).sum(-1))

    if a_obs is None:
        a = chi2a(cosmo, rmesh)
    else:
        a = a_obs
    return los_mesh, a


def samp2base(params: dict, config, inv=False, temp=1.0) -> dict:
    """
    Transform sample params into base params.
    """
    out = {}
    for in_name, value in params.items():
        name = in_name if inv else in_name[:-1]
        out_name = in_name + "_" if inv else in_name[:-1]

        conf = config[name]
        low, high = conf.get("low", -jnp.inf), conf.get("high", jnp.inf)
        loc_fid, scale_fid = conf["loc_fid"], conf["scale_fid"]
        scale_fid *= temp**0.5

        # Reparametrize
        if not inv:
            if low != -jnp.inf or high != jnp.inf:
                out[out_name] = std2trunc(value, loc_fid, scale_fid, low, high)
            else:
                out[out_name] = value * scale_fid + loc_fid
        else:
            if low != -jnp.inf or high != jnp.inf:
                out[out_name] = trunc2std(value, loc_fid, scale_fid, low, high)
            else:
                out[out_name] = (value - loc_fid) / scale_fid
    return out


def samp2base_mesh(init: dict, precond=False, transfer=None, inv=False, temp=1.0) -> dict:
    """
    Transform sample mesh into base mesh, i.e. initial wavevector coefficients at a=1.
    """
    assert len(init) <= 1, "init dict should only have one or zero key"
    for in_name, mesh in init.items():
        out_name = in_name + "_" if inv else in_name[:-1]
        transfer *= temp**0.5

        # Reparametrize
        if not inv:
            if precond == "direct":
                # Sample in direct space
                mesh = jnp.fft.rfftn(mesh)

            elif precond in ["fourier", "kaiser", "kaiser_dyn"]:
                # Sample in fourier space
                mesh = rg2cgh(mesh)

            mesh *= transfer  # ~ CN(0, P)
        else:
            mesh = safe_div(mesh, transfer)

            if precond == "direct":
                mesh = jnp.fft.irfftn(mesh)

            elif precond in ["fourier", "kaiser", "kaiser_dyn"]:
                mesh = cgh2rg(mesh)

        return {out_name: mesh}
    return {}


def quenched_bias_relation(b1):
    """Lagrangian ``b2`` and ``bs2`` of quenched galaxies against their Lagrangian ``b1``: Table 1 of
    Shiferaw, Kokron & Wechsler (arXiv:2412.06886), ``b2 = 0.40 b1² − 0.06 b1 − 0.09`` and
    ``bs2 = −0.12 b1² + 0.04 b1 + 0.03``. Their ``b2`` multiplies ``δ² − σ²``, ours ``(δ² − ⟨δ²⟩)/2``:
    the ``b2`` returned is twice theirs; ``bs2`` has the same convention (docs/pipeline.md 2.4)."""
    return 2 * (0.40 * b1**2 - 0.06 * b1 - 0.09), -0.12 * b1**2 + 0.04 * b1 + 0.03


def lagrangian_weights(
    cosmo: Cosmology,
    a,
    pos,
    box_shape,
    b1,
    b2,
    bs2,
    bn2,
    init_mesh,
    fNL_bp=0.0,
    fNL_bpd=0.0,
    png_type=None,
    b1_alpha=0.0,
    a_b1=None,
    b3=None,
    bds2=None,
    bs3=None,
    b2_slope=1.0,
    b1_curv=0.0,
):
    """
    Return Lagrangian bias expansion weights as in [Modi+2020](http://arxiv.org/abs/1910.07097).
    .. math::

        w = 1 + b_1 \\delta + \\frac{b_2}{2} \\left(\\delta^2 - \\braket{\\delta^2}\\right) + b_{s^2} \\left(s^2 - \\braket{s^2}\\right) + b_{\\nabla^2} \\nabla^2 \\delta + b_{\\phi} f_\\mathrm{NL} \\phi + b_{\\phi \\delta} f_\\mathrm{NL} \\left(\\phi \\delta - \\braket{\\phi \\delta}\\right)

    When ``png_type`` is set, ``init_mesh`` must be the original Gaussian linear field
    (before ``add_png``), so the primordial potential phi is recovered correctly.

    With ``a_b1`` set, the linear Eulerian bias evolves as
    ``1 + b1(a) = (1 + b1) (D(a_b1) / D(a))**(b1_alpha + b1_curv ln(D(a_b1) / D(a)))`` (``b1_curv`` 0: a
    power law), and ``b2``, ``bs2`` follow it through the
    quenched-galaxy relations (``quenched_bias_relation``): ``b_X(a) = b_X + f_X(b1(a)) − f_X(b1)``,
    the ``b2`` change times ``b2_slope`` (1: the relation). ``b1``, ``b2``, ``bs2`` are the biases at
    ``a_b1`` (docs/pipeline.md 2.4).

    With ``b3``, ``bds2``, ``bs3`` given (``model.bias_order: 3``), the third-order terms of montecosmo,
    ``b3 (delta^3 - 3 <delta^2> delta)/6 + bds2 delta (s^2 - <s^2>) + bs3 3 det(s)``, each at its
    particle's a (``D(a)^3``); left at None they are not computed (docs/pipeline.md 2.4).
    """
    delta_k = init_mesh
    delta = jnp.fft.irfftn(delta_k)
    growths = a2g(cosmo, a)
    if jnp.ndim(growths) > 1:
        growths = growths.squeeze()
    # Smooth field to mitigate negative weights or TODO: use gaussian lagrangian biases
    # k_nyquist = jnp.pi * jnp.min(mesh_shape / box_shape)
    # delta_k = delta_k * jnp.exp( - kk_box / k_nyquist**2)
    # delta = jnp.fft.irfftn(delta_k)

    mesh_shape = delta.shape
    kvec = rfftk(mesh_shape)
    kk_box = sum(
        (ki * (m / box_l)) ** 2 for ki, m, box_l in zip(kvec, mesh_shape, box_shape, strict=False)
    )  # minus laplace kernel in h/Mpc physical units

    # Init weights
    weights = 1.0

    # Apply b1, punctual term. The operators are taken at each particle's a; their means are
    # subtracted at that a (D(a)^n times the mean of the a = 1 operator), so that no term moves the
    # mean density across the light cone (docs/pipeline.md 2.4)
    delta_read = cic_read(delta, pos)
    delta_part = delta_read * growths
    if a_b1 is not None:
        ratio = a2g(cosmo, jnp.asarray(a_b1)) / growths
        b1_a = (1 + b1) * ratio ** (b1_alpha + b1_curv * jnp.log(ratio)) - 1
        (b2_a, bs2_a), (b2_ref, bs2_ref) = quenched_bias_relation(b1_a), quenched_bias_relation(b1)
        b1, b2, bs2 = b1_a, b2 + b2_slope * (b2_a - b2_ref), bs2 + bs2_a - bs2_ref
    weights = weights + b1 * delta_part

    # Apply primordial non-Gaussianity scale-dependent bias terms
    if png_type is not None:
        trans_phi2delta = trans_phi2delta_interp(cosmo)(kk_box**0.5)
        phi = jnp.fft.irfftn(safe_div(delta_k, trans_phi2delta))

        # Apply bphi, primordial term (phi is primordial: no growth factor)
        phi_part = cic_read(phi, pos)
        weights = weights + fNL_bp * phi_part

        # Apply bphidelta, primordial-density cross term
        phi_delta_read = phi_part * delta_read
        weights = weights + fNL_bpd * (phi_delta_read - phi_delta_read.mean()) * growths

    # Apply b2, punctual term (montecosmo convention: b2/2 * (delta^2 - <delta^2>))
    delta2_read = delta_read**2
    weights = weights + b2 * (delta2_read - delta2_read.mean()) * growths**2 / 2

    # Apply bshear2, non-punctual term. Use physical wavevectors so the ratios
    # k_i k_j / k^2 stay correct even for anisotropic cells.
    kvec_phys = [
        ki * (m / box_l) for ki, m, box_l in zip(kvec, mesh_shape, box_shape, strict=False)
    ]
    pot_k = delta_k * invlaplace_kernel(kvec_phys)

    third_order = b3 is not None or bds2 is not None or bs3 is not None
    shear2, s = 0, {}
    for i, ki in enumerate(kvec_phys):
        # Add diagonal terms
        sij = jnp.fft.irfftn(-(ki**2) * pot_k - delta_k / 3)
        shear2 = shear2 + sij**2
        if third_order:
            s[(i, i)] = sij
        for j in range(i + 1, 3):
            # Add strict-up-triangle terms (counted twice)
            sij = jnp.fft.irfftn(-ki * kvec_phys[j] * pot_k)
            shear2 = shear2 + 2 * sij**2
            if third_order:
                s[(i, j)] = sij

    shear2_read = cic_read(shear2, pos)
    shear2_ren = shear2_read - shear2_read.mean()
    weights = weights + bs2 * shear2_ren * growths**2

    if third_order:
        # Third order (montecosmo): renormalised cube, delta times the renormalised s^2 (the mean of
        # bs2's operator), and 3 det(s) by the Sarrus rule; each operator at its particle's a.
        if b3 is not None:
            weights = (
                weights
                + b3 * (delta_read**3 - 3 * delta2_read.mean() * delta_read) * growths**3 / 6
            )
        if bds2 is not None:
            weights = weights + bds2 * delta_read * shear2_ren * growths**3
        if bs3 is not None:
            a_, b_, c_ = s[(0, 0)], s[(1, 1)], s[(2, 2)]
            d_, e_, f_ = s[(0, 1)], s[(0, 2)], s[(1, 2)]
            shear3 = 3 * (
                a_ * (b_ * c_ - f_**2) - d_ * (d_ * c_ - e_ * f_) + e_ * (d_ * f_ - b_ * e_)
            )
            weights = weights + bs3 * cic_read(shear3, pos) * growths**3

    # Apply bnabla2, non-punctual term
    delta_nl = jnp.fft.irfftn(-kk_box * delta_k)

    delta_nl_part = cic_read(delta_nl, pos) * growths
    weights = weights + bn2 * delta_nl_part

    return weights


def lagrangian_fog_velocity(cosmo: Cosmology, a, pos, box_shape, bnpar, init_mesh):
    r"""
    Finger-of-God higher-derivative velocity term (b_{\nabla_\parallel}).
    """
    delta_k = init_mesh
    mesh_shape = ch2rshape(init_mesh.shape)
    growths = a2g(cosmo, a)
    if jnp.ndim(growths) > 1:
        growths = growths.squeeze()
    kvec = rfftk(mesh_shape)
    grad_parts = []
    for ki, m, box_l in zip(kvec, mesh_shape, box_shape, strict=False):
        k_phys = ki * (m / box_l)  # physical wavevector component in h/Mpc
        grad = jnp.fft.irfftn(1j * k_phys * delta_k)
        grad_parts.append(cic_read(grad, pos))
    grad_pos = jnp.stack(grad_parts, axis=-1)  # (N, 3) = grad(delta_L) at particle positions
    g = jnp.asarray(growths)
    g = g[..., None] if g.ndim else g
    return bnpar * grad_pos * g


def rsd(cosmo: Cosmology, vel, los, a, box_shape, mesh_shape, dvel=0.0):
    """
    Redshift-Space Distortion (RSD) displacement from cosmology and growth-time integrator velocity.
    Computed with respect to scale factor(s) and line-of-sight(s).

    ``dvel`` is an optional extra physical-velocity 3-vector (per particle) added before the
    LOS projection — used for the Finger-of-God b_nabla_parallel term (see
    ``lagrangian_fog_velocity``). It is projected onto the same observer-dependent ``los``.

    No RSD if los is None.
    """
    if los is None:
        return jnp.zeros_like(vel)

    los = jnp.asarray(los)
    vel = cell2phys_vel(vel, box_shape, mesh_shape)

    growth = a2g(cosmo, a) * a2f(cosmo, a)
    if jnp.ndim(growth) == 1:
        growth = growth[:, None]
    vel = vel * growth

    vel = vel + dvel  # Finger-of-God higher-derivative velocity (physical h/Mpc)

    dpos = (vel * los).sum(-1, keepdims=True) * los
    return phys2cell_vel(dpos, box_shape, mesh_shape)


def los_second_derivative(mesh, los, box_shape):
    """
    Second derivative of ``mesh`` along the line of sight, n_i n_j d_i d_j mesh, in (h/Mpc)^2.

    ``los`` is one unit 3-vector or a mesh of them (..., 3); along radial lines of sight this is
    d^2/dr^2. The derivatives are spectral (one rfftn, six irfftn).
    """
    shape = mesh.shape
    kvec = [ki * (m / bl) for ki, m, bl in zip(rfftk(shape), shape, box_shape, strict=True)]
    mesh_k = jnp.fft.rfftn(mesh)
    out = jnp.zeros(shape, dtype=mesh.dtype)
    for i in range(3):
        for j in range(i, 3):
            nn = (1.0 if i == j else 2.0) * los[..., i] * los[..., j]
            out = out + nn * jnp.fft.irfftn(-kvec[i] * kvec[j] * mesh_k, s=shape)
    return out


def naive_mu2_delta(delta_k, los, mesh_shape):
    """
    Return mu^2 * delta for a possibly spatially varying line-of-sight field.

    This implements n_i n_j d_i d_j nabla^{-2} delta in real space.
    """
    los = jnp.asarray(los)
    if los.ndim == 1:
        los = los / jnp.linalg.norm(los)
    else:
        los = safe_div(los, jnp.linalg.norm(los, axis=-1, keepdims=True))

    kvec = rfftk(mesh_shape)
    pot_k = delta_k * invlaplace_kernel(kvec)

    mu2_delta = jnp.zeros(tuple(mesh_shape))
    for i, ki in enumerate(kvec):
        mu2_delta = mu2_delta + los[..., i] ** 2 * jnp.fft.irfftn(-(ki**2) * pot_k)
        for j in range(i + 1, 3):
            mu2_delta = mu2_delta + 2.0 * los[..., i] * los[..., j] * jnp.fft.irfftn(
                -ki * kvec[j] * pot_k
            )

    return mu2_delta


def kaiser_boost(
    cosmo: Cosmology,
    a,
    bE,
    mesh_shape,
    los: np.ndarray = None,
    fNL_bp=0.0,
    png_type=None,
    box_shape=None,
):
    """
    Return Eulerian Kaiser boost including linear growth, Eulerian linear bias, RSD,
    and (optionally) the local-PNG scale-dependent bias fNL_bp / M(k).

    No RSD if los is None.
    """
    if los is None:
        boost = a2g(cosmo, a) * bE
    else:
        los = jnp.asarray(los)
        los = safe_div(los, jnp.linalg.norm(los))
        kvec = rfftk(mesh_shape)
        kmesh = sum(kk**2 for kk in kvec) ** 0.5  # in cell units
        mumesh = sum(ki * losi for ki, losi in zip(kvec, los, strict=False))
        mumesh = safe_div(mumesh, kmesh)

        boost = a2g(cosmo, a) * (bE + a2f(cosmo, a) * mumesh**2)

    if png_type is not None:
        trans = trans_phi2delta_interp(cosmo)(_kmesh_phys(mesh_shape, box_shape))
        boost = boost + safe_div(fNL_bp, trans)  # delta += fNL_bp * phi in Fourier space
    return boost


def kaiser_model(
    cosmo: Cosmology,
    a,
    bE,
    init_mesh,
    los: np.ndarray = None,
    fNL_bp=0.0,
    png_type=None,
    box_shape=None,
):
    """
    Kaiser model, with linear growth, Eulerian linear bias, RSD, and (optionally) the
    local-PNG scale-dependent bias fNL_bp / M(k).
    """
    mesh_shape = ch2rshape(init_mesh.shape)

    # Fast path: scalar time and fixed LOS (standard snapshot Kaiser in Fourier space).
    if jnp.ndim(a) == 0 and (los is None or jnp.ndim(los) == 1):
        boost = kaiser_boost(cosmo, a, bE, mesh_shape, los, fNL_bp, png_type, box_shape)
        return 1 + jnp.fft.irfftn(init_mesh * boost)  # 1 + delta

    delta_lin = jnp.fft.irfftn(init_mesh)
    if los is None:
        mu2_delta = jnp.zeros_like(delta_lin)
    elif jnp.ndim(los) == 1:
        los = jnp.asarray(los)
        los = safe_div(los, jnp.linalg.norm(los))
        kvec = rfftk(mesh_shape)
        kmesh = sum(kk**2 for kk in kvec) ** 0.5
        mumesh = sum(ki * losi for ki, losi in zip(kvec, los, strict=False))
        mumesh = safe_div(mumesh, kmesh)
        mu2_delta = jnp.fft.irfftn(mumesh**2 * init_mesh)
    else:
        mu2_delta = naive_mu2_delta(init_mesh, los, mesh_shape)

    delta = bE * delta_lin + a2f(cosmo, a) * mu2_delta
    delta = a2g(cosmo, a) * delta

    if png_type is not None:
        trans = trans_phi2delta_interp(cosmo)(_kmesh_phys(mesh_shape, box_shape))
        phi = jnp.fft.irfftn(safe_div(init_mesh, trans))
        delta = delta + fNL_bp * phi  # scale-dependent bias (lightcone / curved-sky)
    return 1 + delta


# =====================================================================
# Abacus catalog loading
# =====================================================================


def paint_arbitrary(mesh, positions, weights=None, chunk_size=None):
    """CIC-paint an arbitrary set of N particles into a mesh.

    Parameters
    ----------
    mesh : jnp.ndarray
        Zero-initialised mesh of shape ``(Nx, Ny, Nz)``.
    positions : array (N, 3)
        Particle positions in cell units (float).
    weights : array (N,) or scalar, optional
        Per-particle weights.  If None, every particle contributes 1.
    chunk_size : int, optional
        Particles per interior scatter pass.  ``enmesh`` allocates an
        ``[chunk_size, 8, 3]`` float array, so lowering this bounds the peak
        memory of very large catalogs; the passes run inside one ``scan``, so
        the cost is compile-time-free.  Defaults to the jaxpm value (2**24).

    Returns
    -------
    jnp.ndarray  shape (Nx, Ny, Nz)
    """
    positions = jnp.asarray(positions)
    pmid = jnp.floor(positions).astype(jnp.int32) % jnp.array(mesh.shape)
    disp = positions - jnp.floor(positions)
    val = 1.0 if weights is None else jnp.asarray(weights)
    kw = {} if chunk_size is None else {"chunk_size": int(chunk_size)}
    return scatter(pmid, disp, mesh, val=val, **kw)


INTERLACE_ORDER = 2


def lattice_aliases(ptcl, paint, final, interlace_order=INTERLACE_ORDER, m_max=3):
    """Harmonics of a particle lattice that CIC painting aliases into the final grid (one axis).

    Harmonic ``m`` of ``ptcl`` particles per side, folded by ``n`` paint periods, lands at index
    ``a = m * ptcl - n * paint``; interlacing of order ``p`` cancels the folds with ``n`` not a
    multiple of ``p``; the Fourier crop keeps ``|a| <= final / 2`` (the Nyquist plane included).
    Returns the surviving ``(m, n, a)``. ``a = 0`` (the lattice commensurate with the paint grid):
    the displaced lattice's echo lands on the field's own wavevector and adds to it in phase, which
    biases the galaxy amplitude (the model refuses it for m <= 2). ``a != 0``: the echo lands on another
    wavevector, a pattern damped by the displacements (docs/pipeline.md 2.5, 7.16).
    """
    out = []
    for m in range(1, m_max + 1):
        for n in range(0, m * ptcl // paint + 2):
            a = m * ptcl - n * paint
            if n % interlace_order == 0 and abs(a) <= final // 2:
                out.append((m, n, a))
    return out


KAPPA_LATTICE_MAX_SPACING = (
    25.0  # Mpc/h: the particle spacing the κ lattice template is debiased at (§7.15)
)


def interlace_accumulate(shifted, pos_paint, weights=None, chunk_size=None):
    """Add one batch of positions to the per-shift painted meshes.

    ``shifted`` is a list of ``INTERLACE_ORDER`` real meshes on the paint grid, one per
    interlacing shift; start it with ``[jnp.zeros(paint_shape)] * INTERLACE_ORDER``. Painting is
    linear in the positions, so a catalogue too large to hold at once can be streamed through this
    and finished with ``interlace_finalize`` — the result is identical to one call on the whole
    catalogue. See docs/pipeline.md "Survey mask & radial selection from randoms".
    """
    pos_paint = jnp.asarray(pos_paint)
    if shifted is None:
        raise ValueError("shifted must be a list of meshes; build it with jnp.zeros(paint_shape)")
    if pos_paint.shape[0] == 0:
        return list(shifted)
    out = []
    for i_shift, mesh in enumerate(shifted):
        shift = i_shift / INTERLACE_ORDER  # 0.0, then 0.5
        out.append(paint_arbitrary(mesh, pos_paint + shift, weights, chunk_size=chunk_size))
    return out


def interlace_combine_k(shifted, paint_shape):
    """Interlace and CIC-deconvolve the per-shift meshes, in Fourier on the paint grid."""
    kvec = rfftk(paint_shape)
    kvec_sum = sum(kvec)  # precomputed — constant across interlace shifts
    meshk = jnp.zeros(r2chshape(paint_shape), dtype=complex)
    for i_shift, mesh_i in enumerate(shifted):
        shift = i_shift / INTERLACE_ORDER
        phase = jnp.exp(1j * shift * kvec_sum)
        meshk = meshk + jnp.fft.rfftn(mesh_i) * phase / INTERLACE_ORDER
    return meshk / paint_kernel(kvec, order=2)


def interlace_combine(shifted, paint_shape):
    """Interlaced, CIC-deconvolved mesh on the paint grid: total weight per paint cell."""
    return jnp.fft.irfftn(interlace_combine_k(shifted, paint_shape), s=paint_shape)


def band_limit(mesh, final_shape):
    """Fourier-crop a mesh onto the final grid, preserving its mean.

    This is the cell-averaging operator: it is what turns a field known at paint resolution
    into the per-final-cell average the likelihood compares to the data.
    """
    final_shape = tuple(int(s) for s in final_shape)
    mesh = jnp.asarray(mesh)
    if tuple(mesh.shape) == final_shape:
        return mesh
    meshk = chreshape(jnp.fft.rfftn(mesh), r2chshape(final_shape))
    return jnp.fft.irfftn(meshk, s=final_shape)


def interlace_finalize(shifted, paint_shape, final_shape):
    """Combine the per-shift meshes: interlace, CIC-deconvolve and Fourier-crop.

    Conserves the total weight, so the result is a count per *final* cell.
    """
    meshk = interlace_combine_k(shifted, paint_shape)
    meshk = meshk * jnp.prod(jnp.array(paint_shape) / jnp.array(final_shape))
    meshk = chreshape(meshk, r2chshape(final_shape))
    return jnp.fft.irfftn(meshk, s=final_shape)


def interlace_paint_deconv(pos_paint, paint_shape, final_shape, weights=None):
    """CIC paint with interlacing (order 2), CIC deconvolution, and Fourier crop.

    Shared implementation used by both ``FieldLevelModel.paint_and_deconv`` and
    ``catalog2mesh``.  Positions must already be in ``paint_shape`` cell units.
    """
    shifted = [jnp.zeros(paint_shape) for _ in range(INTERLACE_ORDER)]
    shifted = interlace_accumulate(shifted, pos_paint, weights)
    return interlace_finalize(shifted, paint_shape, final_shape)


def radecz2cart(cosmo: Cosmology, radecz: dict):
    """
    Convert {RA, DEC, Z} dictionary (degrees / redshift) to Cartesian (Mpc/h).

    Follows montecosmo convention: comoving distance via ``a2chi``.
    """
    ra = jnp.asarray(radecz["RA"], dtype=float)
    dec = jnp.asarray(radecz["DEC"], dtype=float)
    radius = a2chi(cosmo, 1.0 / (1.0 + jnp.asarray(radecz["Z"], dtype=float)))
    return radecrad2cart(ra, dec, radius)


def catalog2positions(
    path: str | Path,
    cosmo: Cosmology,
    observer_position,
    box_shape,
    mesh_shape,
    z_range: tuple[float, float] | None = None,
):
    """Read a galaxy catalog and return positions in cell-units, filtered to the box.

    This is the low-level reader used by both ``catalog2mesh`` (single-file
    painting) and ``load_abacus_galaxy_observation`` (multi-file accumulation
    before a single deconvolution pass).

    The observer is placed at ``observer_position`` within the simulation box
    (in Mpc/h).  Typically ``observer_position = [Lx/2, Ly/2, 0]`` so the
    box occupies ``[0, Lx] x [0, Ly] x [0, Lz]`` in comoving Cartesian
    coordinates with the observer at the z=0 face.

    Parameters
    ----------
    observer_position : array-like (3,)
        Observer position in Mpc/h inside the simulation box.
    z_range : tuple[float, float] | None
        If provided, keep only objects with z_min <= z < z_max.
        Used to avoid double-counting at AbacusLensing shell boundaries.

    Returns
    -------
    pos : jnp.ndarray, shape (N, 3)
        Galaxy positions in cell-unit coordinates.
    n_in_box : int
        Number of galaxies inside the volume.
    chi_inbox_min, chi_inbox_max : float
        Comoving distance range of accepted galaxies.
    """
    path = Path(path)
    if path.suffix == ".asdf":
        import asdf as _asdf

        with _asdf.open(str(path)) as f:
            data = {
                "RA": np.array(f["data"]["RA"]),
                "DEC": np.array(f["data"]["DEC"]),
                "Z": np.array(f["data"].get("Z_RSD", f["data"].get("Z_COSMO"))),
            }
            if z_range is not None and "Z_COSMO" in f["data"]:
                data["Z_COSMO"] = np.array(f["data"]["Z_COSMO"])
    else:
        import fitsio

        raw = fitsio.read(str(path), columns=["RA", "DEC", "Z"])
        data = {name: raw[name] for name in ("RA", "DEC", "Z")}

    if z_range is not None:
        z_min, z_max = z_range
        z_dedup = data.get("Z_COSMO", data["Z"])
        z_sel = (z_dedup >= z_min) & (z_dedup < z_max)
        data = {k: v[z_sel] for k, v in data.items()}

    pos = radecz2cart(cosmo, data)

    box_shape_arr = jnp.asarray(box_shape, dtype=float)
    mesh_shape_arr = jnp.asarray(mesh_shape, dtype=float)
    box_center = box_shape_arr / 2.0 - jnp.asarray(observer_position, dtype=float)

    chi_all = jnp.linalg.norm(pos, axis=-1)
    pos = phys2cell_pos(pos, box_center, box_shape_arr, mesh_shape_arr)

    inside = jnp.all((pos >= 0) & (pos < mesh_shape_arr - 1), axis=-1)

    chi_in = chi_all[inside]
    pos = pos[inside]
    n_in_box = int(inside.sum())
    chi_inbox_min = float(jnp.min(chi_in)) if n_in_box > 0 else 0.0
    chi_inbox_max = float(jnp.max(chi_in)) if n_in_box > 0 else 0.0

    return pos, n_in_box, chi_inbox_min, chi_inbox_max


def randoms_num_rows(path: str | Path) -> int | None:
    """Row count of a FITS randoms table, or None for ASDF (read in one pass)."""
    path = Path(path)
    if path.suffix == ".asdf":
        return None

    import fitsio

    with fitsio.FITS(str(path)) as f:
        return int(f[1].get_nrows())


def randoms2positions(
    path: str | Path,
    cosmo: Cosmology,
    observer_position,
    box_shape,
    mesh_shape,
    z_range: tuple[float, float] | None = None,
    row_range: tuple[int, int] | None = None,
):
    """Read randoms and return positions in cell-units, filtered to the box.

    Same geometry pipeline as ``catalog2positions``.  ASDF files carry the
    randoms alongside the galaxies in ``RAND_RA/DEC/Z`` columns; standalone
    FITS randoms files use plain ``RA/DEC/Z``.

    Parameters
    ----------
    observer_position : array-like (3,)
        Observer position in Mpc/h inside the simulation box.
    z_range : tuple[float, float] | None
        If provided, keep only objects with z_min <= z < z_max.
    row_range : tuple[int, int] | None
        FITS only: read rows ``[start, stop)`` instead of the whole table,
        so multi-billion-row randoms can be streamed in chunks.

    Returns
    -------
    pos : jnp.ndarray, shape (N, 3)
        Random positions in cell-unit coordinates.
    n_in_box : int
        Number of randoms inside the volume.
    """
    path = Path(path)
    if path.suffix == ".asdf":
        import asdf as _asdf

        with _asdf.open(str(path)) as f:
            data = {
                "RA": np.array(f["data"]["RAND_RA"]),
                "DEC": np.array(f["data"]["RAND_DEC"]),
                "Z": np.array(f["data"]["RAND_Z"]),
            }
    else:
        import fitsio

        names = ("RA", "DEC", "Z")
        with fitsio.FITS(str(path)) as f:
            rows = None if row_range is None else np.arange(*row_range)
            raw = f[1].read(columns=list(names), rows=rows)
        data = {name: raw[name] for name in names}

    if z_range is not None:
        z_min, z_max = z_range
        z_sel = (data["Z"] >= z_min) & (data["Z"] < z_max)
        data = {k: v[z_sel] for k, v in data.items()}

    pos = radecz2cart(cosmo, data)

    box_shape_arr = jnp.asarray(box_shape, dtype=float)
    mesh_shape_arr = jnp.asarray(mesh_shape, dtype=float)
    box_center = box_shape_arr / 2.0 - jnp.asarray(observer_position, dtype=float)

    pos = phys2cell_pos(pos, box_center, box_shape_arr, mesh_shape_arr)
    inside = jnp.all((pos >= 0) & (pos < mesh_shape_arr - 1), axis=-1)

    pos = pos[inside]
    n_in_box = int(inside.sum())
    return pos, n_in_box


def paint_catalog_fits(
    path: str | Path,
    cosmo: Cosmology,
    observer_position,
    box_shape,
    mesh_shape,
    paint_oversamp: float = 1.0,
):
    """Paint a galaxy FITS catalog (RA/DEC/Z) onto a 3-D mesh.

    FITS → Cartesian → cell coords → CIC.
    Galaxies outside the mesh are silently discarded (non-periodic boundaries).

    When ``paint_oversamp > 1.0`` the painting is done on an oversampled grid
    and then passed through the same interlace + deconvolution + Fourier-crop
    pipeline as ``model.paint_and_deconv``.

    Parameters
    ----------
    path : str or Path
        Path to a FITS file with columns ``RA``, ``DEC``, ``Z``.
    cosmo : Cosmology
        Fiducial cosmology for the redshift→distance conversion.
    observer_position : array-like (3,)
        Observer position in Mpc/h inside the simulation box.
    box_shape : array-like (3,)
        Physical box size in Mpc/h.
    mesh_shape : array-like (3,)
        Number of cells along each axis.
    paint_oversamp : float, optional
        Oversampling factor for the paint grid.  ``1.0`` (default) = plain CIC.
        ``2.0`` = interlace + deconvolve (recommended).

    Returns
    -------
    mesh : jnp.ndarray, shape ``mesh_shape``
        Painted galaxy count field.
    n_in_box : int
        Number of galaxies that fell inside the mesh volume.
    mesh_plain : jnp.ndarray, shape ``mesh_shape``
        Plain CIC count field (always ≥ 0, used for occupancy masking).
    chi_inbox_min, chi_inbox_max : float
        Minimum and maximum comoving distance of galaxies inside the mesh.
    """
    path = Path(path)
    pos, n_in_box, chi_inbox_min, chi_inbox_max = catalog2positions(
        path=path,
        cosmo=cosmo,
        observer_position=observer_position,
        box_shape=box_shape,
        mesh_shape=mesh_shape,
    )

    final_shape = tuple(int(n) for n in mesh_shape)
    mesh_plain = paint_arbitrary(jnp.zeros(final_shape), pos)

    if paint_oversamp <= 1.0:
        return mesh_plain, n_in_box, mesh_plain, chi_inbox_min, chi_inbox_max

    paint_shape = get_scaled_shape(tuple(int(n) for n in mesh_shape), paint_oversamp)
    scale = jnp.asarray([paint_shape[i] / final_shape[i] for i in range(3)], dtype=pos.dtype)
    pos_paint = pos * scale  # positions in paint_shape cell units
    mesh = interlace_paint_deconv(pos_paint, paint_shape, final_shape)

    return mesh, n_in_box, mesh_plain, chi_inbox_min, chi_inbox_max
