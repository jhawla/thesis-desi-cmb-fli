"""The galaxy likelihood on the Fourier sphere |k| < k_N (gxy_kmax_sphere, docs/pipeline.md 3.1)."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

from desi_cmb_fli.model import FieldLevelModel, FourierSphereGaussian, default_config, sphere_kmask

jax.config.update("jax_enable_x64", True)
SHAPE, BOX = (12, 12, 12), np.array([120.0] * 3)


def test_on_every_mode_it_is_the_per_cell_gaussian_but_the_mean_mode():
    """With every mode but k = 0 kept, unit power and no cell outside the survey, the log-density is
    the per-cell Normal's without the k = 0 mode: its chi^2 term, and a share (n-1)/n of the
    normalisation and of the log-determinant."""
    kmask, kw, k2 = sphere_kmask(SHAPE, BOX)
    rng = np.random.default_rng(0)
    loc, val = jnp.asarray(rng.normal(size=SHAPE)), jnp.asarray(rng.normal(size=SHAPE))
    scale = jnp.asarray(1 + 0.2 * rng.random(SHAPE))
    d = FourierSphereGaussian(
        loc,
        scale,
        jnp.ones(k2.shape),
        jnp.ones(SHAPE, bool),
        jnp.asarray(k2 > 0),
        jnp.asarray(kw),
        jnp.zeros(SHAPE),
    )
    r = (val - loc) / scale
    n = r.size
    expected = (
        dist.Normal(loc, scale).log_prob(val).sum()
        + 0.5 * r.mean() ** 2 * n
        + 0.5 / n * (n * np.log(2 * np.pi) + 2 * jnp.log(scale).sum())
    )
    assert np.isclose(float(d.log_prob(val)), float(expected), rtol=1e-10)


def test_its_draws_have_the_noise_power():
    kmask, kw, k2 = sphere_kmask(SHAPE, BOX)
    power = 1 + 3 * jnp.asarray(k2)
    d = FourierSphereGaussian(
        jnp.zeros(SHAPE),
        jnp.ones(SHAPE),
        power,
        jnp.ones(SHAPE, bool),
        jnp.asarray(kmask),
        jnp.asarray(kw),
        jnp.zeros(SHAPE),
    )
    s = d.sample(jax.random.PRNGKey(1), (300,))
    pk = (jnp.abs(jnp.fft.rfftn(s, axes=(-3, -2, -1))) ** 2).mean(0) / np.prod(SHAPE)
    assert abs(float((pk[kmask] / power[kmask]).mean()) - 1) < 0.02


def test_the_sphere_keeps_the_modes_below_the_nyquist_only():
    kmask, _, k2 = sphere_kmask(SHAPE, BOX)
    k_nyq = np.pi * SHAPE[0] / BOX[0]
    assert np.all(k2[kmask] < k_nyq**2) and not kmask.flat[0]
    assert 0.4 < kmask.mean() < 0.6  # pi/6 of the cube, in the rfft half


def test_a_sphere_model_predicts_and_differentiates():
    cfg = default_config | {
        "mesh_shape": (16, 16, 16),
        "box_shape": (100.0, 100.0, 100.0),
        "gxy_kmax_sphere": True,
    }
    model = FieldLevelModel(**cfg)
    assert "s_ek2" in model.groups["stoch"]
    assert "s_ek2" not in FieldLevelModel(**(cfg | {"gxy_kmax_sphere": False})).groups["stoch"]
    scalars = {"Omega_m": 0.3, "sigma8": 0.8, "b1": 1.0, "s_ek2": 20.0}
    truth = model.predict(samples=scalars, frombase=True, hide_base=False, hide_samp=False)
    assert np.all(np.isfinite(np.asarray(truth["obs"])))
    model.reset()
    model.condition({"obs": truth["obs"]})
    model.block()
    x = {k: v for k, v in truth.items() if k.endswith("_")}
    val, g = jax.value_and_grad(model.logpdf)(x)
    assert np.isfinite(float(val))
    assert all(np.all(np.isfinite(np.asarray(v))) for v in jax.tree.leaves(g))
