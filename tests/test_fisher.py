"""Fisher forecasts of the density scan (desi_cmb_fli.fisher) against closed forms.

A toy background (constant power, no growth, no RSD, M(k) = c k^2) makes the 3-D galaxy Fisher
integrable by hand: each check is the textbook mode-counting result for one parameter.
"""

import numpy as np
import pytest
import yaml

from desi_cmb_fli import fisher as fi

P0, C_M = 2.0e4, 50.0


class ToyBackground:
    """chi = 1000 + 1000 z, D = 1, f = 0, P_lin = P0, M(k) = C_M k^2."""

    def __init__(self):
        self._z = np.linspace(0.0, 3.0, 3001)
        self._chi = 1000.0 + 1000.0 * self._z

    def chi_of_z(self, z):
        return 1000.0 + 1000.0 * np.asarray(z)

    def z_of_chi(self, chi):
        return (np.asarray(chi) - 1000.0) / 1000.0

    def growth_rate(self, z):
        return 0.0 * np.asarray(z)

    def plin(self, k, z):
        return P0 + 0.0 * k * z

    def m_phi(self, k, z):
        return C_M * k**2 + 0.0 * z

    def w_kappa(self, chi):
        return 1e-4 * np.ones_like(chi)


def survey(n_total):
    return {
        "zmin": 0.405,
        "zmax": 1.095,
        "fsky": 1.0,
        "N_gal": n_total,  # the histogram edges
        "zbins": 0.405 + (np.arange(15) + 0.5) * 0.046,
        "nbins": np.full(15, n_total / 15.0),
    }


def shell_volume(s):
    lo, hi = 1000.0 * (1 + s["zmin"]), 1000.0 * (1 + s["zmax"])
    return 4 * np.pi / 3 * (hi**3 - lo**3)


KMIN, KMAX = 2e-3, 3e-2
CUBE_K3 = 6 / np.pi  # (2 kmax)^3 / (4 pi kmax^3 / 3): the grid's Fourier cube against its sphere


def test_the_cube_mode_fraction_is_the_share_of_directions_inside_the_cube():
    rng = np.random.default_rng(0)
    n = rng.normal(size=(400000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    x = np.array([0.5, 1.0, 1.2, 1.4, 1.5, 1.65, 1.75])
    mc = [(xi * np.abs(n).max(axis=1) <= 1).mean() for xi in x]
    np.testing.assert_allclose(fi.cube_mode_fraction(x), mc, atol=3e-3)
    assert fi.cube_mode_fraction(np.sqrt(3.0) + 1e-6) == 0.0


def test_b1_information_is_the_mode_count():
    """No shot noise, no RSD: P = b^2 P0, so F_b1b1 = N_modes (2/b)^2, the modes of the grid's
    Fourier cube outside k_min: V ((6/pi) kmax^3 - kmin^3) / (3 pi^2 b^2)."""
    s, b1 = survey(1e14), 1.2
    F = fi.galaxy_fisher_3d(
        ToyBackground(), s, b1, 0.0, KMAX, kmin=KMIN, rsd=False, n_chi=400, n_k=2000
    )
    expected = shell_volume(s) * (CUBE_K3 * KMAX**3 - KMIN**3) / (3 * np.pi**2 * (1 + b1) ** 2)
    np.testing.assert_allclose(F[1, 1], expected, rtol=2e-3)


def test_fnl_information_follows_the_inverse_square_response():
    """dP/dfNL = 2 b P0 b_phi / (C_M k^2): F_fNLfNL = V b_phi^2 / (pi^2 b^2 C_M^2) int c dk / k^2,
    (1/kmin - 1/kmax) inside the sphere plus the corners of the cube."""
    s, b1 = survey(1e14), 1.2
    F = fi.galaxy_fisher_3d(
        ToyBackground(), s, b1, 0.0, KMAX, kmin=KMIN, rsd=False, n_chi=400, n_k=4000
    )
    bphi, b = 2 * fi.DELTA_C * b1, 1 + b1
    x = np.linspace(1.0, np.sqrt(3.0), 4001)
    corners = np.trapezoid(fi.cube_mode_fraction(x) / x**2, x) / KMAX
    expected = shell_volume(s) * bphi**2 / (np.pi**2 * b**2 * C_M**2) * (1 / KMIN - 1 / KMAX + corners)
    np.testing.assert_allclose(F[0, 0], expected, rtol=2e-3)


def test_shot_noise_limited_information_scales_as_the_density_squared():
    s = survey(10.0)  # nbar P ~ 1e-5
    F1 = fi.galaxy_fisher_3d(ToyBackground(), s, 1.2, 50.0, KMAX, kmin=KMIN, density_scale=1.0)
    F2 = fi.galaxy_fisher_3d(ToyBackground(), s, 1.2, 50.0, KMAX, kmin=KMIN, density_scale=2.0)
    np.testing.assert_allclose(F2, 4 * F1, rtol=1e-4)


def test_the_density_is_the_catalogue_histogram_piecewise():
    """n(z) is flat over each bin up to its edges, not interpolated between bin centres."""
    bg, s = ToyBackground(), survey(1.5e7)
    z = np.array([0.406, 0.428, 0.45, 1.094])
    n = fi.nbar_of_chi(bg, bg.chi_of_z(z), s)
    expected = 1e6 / 0.046 / 1000.0 / (4 * np.pi * bg.chi_of_z(z) ** 2)
    np.testing.assert_allclose(n, expected, rtol=1e-6)
    assert fi.nbar_of_chi(bg, bg.chi_of_z(np.array([0.40, 1.10])), s).max() == 0.0


def test_galaxy_fisher_is_symmetric_positive_definite():
    F = fi.galaxy_fisher_3d(ToyBackground(), survey(2e7), 1.2, 78.0, KMAX, kmin=KMIN)
    np.testing.assert_allclose(F, F.T)
    assert np.all(np.linalg.eigvalsh(F) > 0)


def test_kappa_adds_nothing_when_its_noise_is_infinite():
    kappa = {
        "chi_min": 292.6,
        "chi_box": 3750.0,
        "chi_high_z_max": 3942.0,
        "lmax": 16,
        "n_shells": 8,
        "shell_weights": "linear",
    }
    nell = np.column_stack([np.arange(2.0, 200.0), np.full(198, 1e-8)])
    kw = {"b1": 1.2, "bn2": 78.0, "n_shells": 4, "nell": nell}
    dF = fi.kappa_fisher_increment(ToyBackground(), survey(2e7), kappa, noise_scaling=1.0, **kw)
    dF_inf = fi.kappa_fisher_increment(
        ToyBackground(), survey(2e7), kappa, noise_scaling=1e12, **kw
    )
    np.testing.assert_allclose(dF, dF.T, atol=1e-12 * np.abs(dF).max())
    assert np.all(np.linalg.eigvalsh(dF) > -1e-10 * np.abs(dF).max())
    assert np.abs(dF).max() > 0
    assert np.abs(dF_inf).max() < 1e-6 * np.abs(dF).max()


def test_paired_ratio_recovers_a_known_width_ratio():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(4, 20000))
    j = 0.8 * g + 0.1 * rng.normal(size=g.shape)  # sigma ratio sqrt(0.64 + 0.01)
    j[:, :10000] += 50.0  # a burn-in the estimator must discard
    r, err, per_chain = fi.paired_sigma_ratio(g, j, burn_in=0.5)
    assert per_chain.shape == (4,)
    np.testing.assert_allclose(r, np.sqrt(0.65), rtol=0.01)
    assert err < 0.01


def test_scalar_chains_are_read_back_in_physical_units(tmp_path):
    """Sampled latents are (x - loc_fid) / scale_fid; n_batches keeps the first batches only."""
    cdir = tmp_path / "config"
    cdir.mkdir()
    lat = {p: {"loc_fid": 1.0 + i, "scale_fid": 2.0 + i} for i, p in enumerate(fi.PARAMS)}
    yaml.safe_dump({"latents": lat}, open(cdir / "model.yaml", "w"))
    for b in range(3):
        np.savez(
            cdir / f"samples_batch_{b}.npz",
            **{p + "_": np.full((4, 5), float(b)) for p in fi.PARAMS},
        )
    out = fi.load_scalar_chains(tmp_path, n_batches=2)
    assert fi.n_batches(tmp_path) == 3
    for p in fi.PARAMS:
        assert out[p].shape == (4, 10)
        np.testing.assert_allclose(out[p][:, 5:], 1.0 * lat[p]["scale_fid"] + lat[p]["loc_fid"])


def test_chain_fisher_is_the_inverse_covariance():
    rng = np.random.default_rng(1)
    cov = np.array([[4.0, 0.3, 1.0], [0.3, 0.5, 0.2], [1.0, 0.2, 9.0]])
    x = rng.multivariate_normal(np.zeros(3), cov, size=(4, 50000))
    chains = {p: x[..., i] for i, p in enumerate(fi.PARAMS)}
    np.testing.assert_allclose(np.linalg.inv(fi.chain_fisher(chains)), cov, rtol=0.03, atol=0.02)
    assert fi.sigma(fi.chain_fisher(chains)) == pytest.approx(2.0, rel=0.02)


# ---- cosmology ------------------------------------------------------------------------------


class ToySigma8Background(ToyBackground):
    """The toy with every power (galaxy and kappa) scaled by (sigma8 / 0.8)^2."""

    def __init__(self, sigma8=0.8):
        super().__init__()
        self.s2 = (sigma8 / 0.8) ** 2

    def plin(self, k, z):
        return self.s2 * super().plin(k, z)


def toy_cache():
    return fi.BackgroundCache(factory=lambda om, s8: ToySigma8Background(s8))


KAPPA = {"chi_min": 292.6, "chi_box": 3750.0, "chi_high_z_max": 3942.0,
         "lmax": 16, "n_shells": 8, "shell_weights": "linear"}
NELL = np.column_stack([np.arange(2.0, 200.0), np.full(198, 1e-8)])
FID = {"Omega_m": 0.3, "sigma8": 0.8, "b1": 1.2, "bn2": 78.0, "fNL": 0.0}


def test_angular_cosmo_fisher_reproduces_the_kappa_increment_at_fixed_cosmology():
    """On (fNL, b1, bn2) the spectra are quadratic, so central differences are exact and
    F[gk] - F[g] is kappa_fisher_increment."""
    s, bgs = survey(2e7), toy_cache()
    chi_lo, chi_hi = 1000.0 * (1 + s["zmin"]), 1000.0 * (1 + s["zmax"])
    ell_min = max(2, int(np.ceil(2 * np.pi / shell_volume(s) ** (1 / 3) * 0.5 * (chi_lo + chi_hi))))
    kw = {"params": fi.PARAMS, "nell": NELL, "n_shells": 4, "ell_min": ell_min}
    dF = fi.angular_fisher_cosmo(bgs, FID, s, KAPPA, "gk", **kw) - fi.angular_fisher_cosmo(
        bgs, FID, s, KAPPA, "g", **kw
    )
    ref = fi.kappa_fisher_increment(ToyBackground(), s, KAPPA, 1.2, 78.0, n_shells=4, nell=NELL)
    np.testing.assert_allclose(dF, ref, rtol=1e-6, atol=1e-9 * np.abs(ref).max())


def test_sigma8_information_of_kappa_alone():
    """C = S (sigma8/0.8)^2: F = sum (2l+1)/2 (2 S / (sigma8 (S + N + L)))^2."""
    F = fi.angular_fisher_cosmo(toy_cache(), FID, survey(2e7), KAPPA, "k", params=("sigma8",),
                                nell=NELL)
    bg, ells = ToyBackground(), np.arange(2, 17)
    S, L = fi.kappa_spectra(bg, ells, KAPPA)
    expected = np.sum((2 * ells + 1) / 2 * (2 * S / (0.8 * (S + 1e-8 + L))) ** 2)
    np.testing.assert_allclose(F[0, 0], expected, rtol=1e-6)


def test_a_power_mismatch_along_a_derivative_shifts_that_parameter_by_its_size():
    """kappa alone: data with C(sigma8 + eps) - C(sigma8) beyond the model shift sigma8 by eps to
    first order; no mismatch, no shift (kappa alone and joint)."""
    bg, ells, eps = ToyBackground(), np.arange(0, 17), 0.01
    dC = 2 * eps / 0.8 * fi.kappa_spectra(bg, np.maximum(ells, 1), KAPPA)[0]
    kw = {"nell": NELL, "n_shells": 4}
    F, b = fi.angular_fisher_cosmo(toy_cache(), FID, survey(2e7), KAPPA, "k", params=("sigma8",),
                                   mismatch=dC, **kw)
    np.testing.assert_allclose(b / F[0], eps, rtol=1e-6)
    for probes, params in (("k", ("sigma8",)), ("gk", ("sigma8", "b1"))):
        _, b0 = fi.angular_fisher_cosmo(toy_cache(), FID, survey(2e7), KAPPA, probes,
                                        params=params, mismatch=0 * dC, **kw)
        assert np.all(b0 == 0)


def toy_limber(bg, ells, lo, hi):
    chi = np.linspace(lo, hi, 4000)
    return np.array([np.trapezoid(bg.w_kappa(chi) ** 2 / chi**2 * bg.plin((ell + 0.5) / chi, 0), chi)
                     for ell in ells])


def test_the_per_shell_cut_moves_kappa_power_from_signal_to_noise():
    """With the cut, the shells keep less and the removed part joins the line of sight; every shell
    removed when no distance resolves any multipole: the covariance holds all the map's matter."""
    bg, ells = ToyBackground(), np.arange(2, 17)
    full = toy_limber(bg, ells, 292.6, 3942.0)
    kept, los = fi.kappa_spectra(bg, ells, {**KAPPA, "k_cut": 1e-4})
    np.testing.assert_allclose(kept, 0.0, atol=1e-30)
    np.testing.assert_allclose(los, full, rtol=1e-3)
    kept0, los0 = fi.kappa_spectra(bg, ells, KAPPA)
    kept, los = fi.kappa_spectra(bg, ells, {**KAPPA, "k_cut": 0.01})
    assert np.all((kept > 0) & (kept <= kept0)) and np.all(los >= los0)
    assert np.any(kept < 0.5 * kept0) and np.any(los > 1.5 * los0)  # the multipoles a shell cuts


def test_the_tents_leave_their_end_ramps_to_the_covariance():
    """Without the cut the line-of-sight term is the matter beyond the box plus the tents' end
    ramps (one d_r at each end held partly), and the shells hold the rest."""
    bg, ells = ToyBackground(), np.arange(2, 17)
    kept, los = fi.kappa_spectra(bg, ells, KAPPA)
    beyond = toy_limber(bg, ells, 3750.0, 3942.0)
    assert np.all(los > 1.01 * beyond)
    assert np.all(kept < toy_limber(bg, ells, 292.6, 3750.0))
    fine = {**KAPPA, "n_shells": 40}  # held is 1 between the end apexes up to the shells' Riemann steps
    held = fi.held_fraction(bg, fine, np.array([292.6, 1000.0, 2000.0, 3000.0, 3750.0, 3800.0]), [2])[0]
    np.testing.assert_allclose(held, [0.0, 1.0, 1.0, 1.0, 0.0, 0.0], atol=0.02)


def test_the_los_ratio_multiplies_only_the_covariance_term():
    bg, ells = ToyBackground(), np.arange(2, 17)
    r = np.linspace(2.0, 1.0, 17)
    kept0, los0 = fi.kappa_spectra(bg, ells, KAPPA)
    kept, los = fi.kappa_spectra(bg, ells, {**KAPPA, "los_ratio": r})
    np.testing.assert_allclose(kept, kept0, rtol=1e-12)
    np.testing.assert_allclose(los, los0 * r[ells], rtol=1e-12)


def test_the_window_multiplies_both_kappa_terms_by_its_square():
    """The model map and the covariance term carry the projection sphere's window alike."""
    bg, ells = ToyBackground(), np.arange(2, 17)
    w = np.linspace(1.0, 0.8, 17)
    for k_cut in (0.0, 0.01):
        bare = fi.kappa_spectra(bg, ells, {**KAPPA, "k_cut": k_cut})
        windowed = fi.kappa_spectra(bg, ells, {**KAPPA, "k_cut": k_cut, "window": w})
        for b, x in zip(bare, windowed, strict=True):
            np.testing.assert_allclose(x, b * w[ells] ** 2, rtol=1e-12)


def test_galaxies_alone_leave_b1_and_sigma8_degenerate_and_kappa_breaks_it():
    """C_gg ~ (1+b1)^2 sigma8^2 is one combination; C_kg ~ (1+b1) sigma8^2 is another."""
    fid = {**FID, "bn2": 0.0}
    kw = {"params": ("sigma8", "b1"), "nell": NELL, "n_shells": 4}
    Fg = fi.angular_fisher_cosmo(toy_cache(), fid, survey(2e7), KAPPA, "g", **kw)
    Fgk = fi.angular_fisher_cosmo(toy_cache(), fid, survey(2e7), KAPPA, "gk", **kw)
    corr = lambda F: np.linalg.det(F) / (F[0, 0] * F[1, 1])  # noqa: E731
    assert corr(Fg) < 1e-8
    assert corr(Fgk) > 1e-3


def pk_fisher(fid, params, s):
    """The power-spectrum Fisher of ``galaxy_pb_fisher`` on the toy, the grid's Nyquist KMAX, and its k_min."""
    FP, _ = fi.galaxy_pb_fisher(toy_cache(), fid, params, s, np.pi / KMAX, bias_evolution="none",
                                bispectrum=False, n_chi=40, n_kp=3000)
    return FP, 2 * np.pi / shell_volume(s) ** (1 / 3)


def test_sigma8_information_of_the_galaxies_is_the_mode_count():
    """No shot noise, no RSD: P = b^2 sigma8^2 P0, so F = V ((6/pi) kmax^3 - kmin^3) / (3 pi^2 sigma8^2)
    over the grid's Fourier cube."""
    s = survey(1e14)
    F, kmin = pk_fisher(FID, ("sigma8",), s)
    expected = shell_volume(s) * (CUBE_K3 * KMAX**3 - kmin**3) / (3 * np.pi**2 * 0.8**2)
    np.testing.assert_allclose(F[0, 0], expected, rtol=2e-3)


def test_the_finger_of_god_term_is_bnpar_k2_mu2():
    """No growth rate, no shot noise: dP/dbnpar = 2 b P k^2 mu^2 / b^2 at bnpar 0, so
    F = V (4 / b^2) (2/5) int k^6 c dk / (8 pi^2), int_0^sqrt3 x^6 c dx = 38 / (15 pi) for the cube."""
    s, fid = survey(1e14), {**FID, "bn2": 0.0, "bnpar": 0.0}
    F, kmin = pk_fisher(fid, ("bnpar",), s)
    b = 1 + fid["b1"]
    k6 = 38 / (15 * np.pi) * KMAX**7 - kmin**7 / 7
    expected = shell_volume(s) * 4 / b**2 * 2 / 5 * k6 / (8 * np.pi**2)
    np.testing.assert_allclose(F[0, 0], expected, rtol=3e-3)


def test_the_fog_damping_is_bnpar_up_to_b_over_2_without_growth_rate():
    """No growth rate: (b + bnpar k^2 mu^2)(1 - bfog k^2 mu^2 / 2) at 0 gives dP/dbfog = -(b/2) dP/dbnpar,
    so F_bfog = (b/2)^2 F_bnpar and the two are degenerate (the growth rate is what separates them)."""
    s, fid = survey(1e14), {**FID, "bn2": 0.0, "bnpar": 0.0, "bfog": 0.0}
    F, _ = pk_fisher(fid, ("bnpar", "bfog"), s)
    b = 1 + fid["b1"]
    np.testing.assert_allclose(F[1, 1], (b / 2) ** 2 * F[0, 0], rtol=1e-6)
    np.testing.assert_allclose(F[0, 1], -(b / 2) * F[0, 0], rtol=1e-6)


class GrowingToy(ToyBackground):
    """The toy with D = 1 / (1 + z)."""

    def growth(self, z):
        return 1.0 / (1.0 + np.asarray(z))


def test_eulerian_biases_at_the_reference_redshift_are_the_second_order_advection():
    th = {"b1": 1.2, "b2": 0.4, "bs2": -0.1, "b1_alpha": 1.0, "b1_curv": -2.0, "b2_slope": 1.3, "z_b1": 0.8}
    b1E, b2E, bs2E = fi.eulerian_biases(GrowingToy(), th, 0.8)
    assert np.isclose(b1E, 2.2) and np.isclose(b2E, 0.4 + 8 / 21 * 1.2) and np.isclose(bs2E, -0.1 - 2 / 7 * 1.2)
    b1E_z, _, _ = fi.eulerian_biases(GrowingToy(), th, 0.4)
    assert np.isclose(b1E_z, 2.2 * (1.4 / 1.8) ** (1.0 - 2.0 * np.log(1.4 / 1.8)))


def test_the_equilateral_matter_bispectrum_kernel_is_four_sevenths():
    assert np.isclose(2 * fi._f2(-0.5, 1.0, 1.0), 4 / 7)


def test_the_bispectrum_alone_sees_the_quadratic_biases():
    toy = GrowingToy()
    fid = {"Omega_m": 0.3, "sigma8": 0.8, "b1": 1.0, "b2": 0.5, "bs2": -0.2, "z_b1": 0.75}
    params = ["b1", "b2", "bs2"]
    FP, FB = fi.galaxy_pb_fisher(lambda th: toy, fid, params, survey(2e7), 50.0, s_e=1.0, bias_evolution="none",
                                 n_k=8, n_chi=2, n_mu=4, n_phi=4, n_kp=40, n_mup=8)
    for F in (FP, FB):
        np.testing.assert_allclose(F, F.T)
    assert FP[0, 0] > 0 and np.allclose(FP[1:], 0) and np.allclose(FP[:, 1:], 0)
    # with a constant power in real space sum_perm mu_ij (k_i/k_j + k_j/k_i) = -3, so b1 is degenerate with b2, bs2
    assert np.all(np.linalg.eigvalsh(FB[1:, 1:]) > 0)
    assert np.linalg.eigvalsh(FB)[0] < 1e-9 * np.abs(FB).max()
