"""Requested PCA configuration survives fitting and cloning."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone
from traitlets.config import Config

import spectrochempy as scp
from spectrochempy.utils._estimator import clone_unfitted


@pytest.fixture
def matrices():
    rng = np.random.default_rng(42)
    first = rng.random((20, 2)) @ rng.random((2, 12))
    second = rng.random((20, 12))
    return first, second


@pytest.mark.parametrize("requested", [0.999, 2, None, "mle"])
def test_successive_fits_keep_requested_configuration(matrices, requested):
    first, second = matrices
    if requested is None:
        second = second[:, :8]
    pca = scp.PCA(n_components=requested, svd_solver="full")
    configuration_changes = []
    pca.observe(configuration_changes.append, names="n_components")
    pca.fit(first)
    assert configuration_changes == []
    assert pca.get_params()["n_components"] == requested
    assert pca.params()["n_components"] == requested
    assert pca.result.parameters["n_components"] == requested
    assert pca.result.diagnostics["n_components"] == pca.n_components
    assert pca.n_components == pca.scores.shape[1]

    pca.fit(second)
    fresh = scp.PCA(n_components=requested, svd_solver="full").fit(second)
    assert pca.n_components == fresh.n_components
    assert_allclose(pca.scores.data, fresh.scores.data)
    assert_allclose(pca.loadings.data, fresh.loadings.data)
    assert pca.get_params()["n_components"] == requested
    assert pca.result.parameters["n_components"] == requested


@pytest.mark.parametrize("requested", [0.999, 2, None, "mle"])
@pytest.mark.parametrize("setter", ["attribute", "set_params"])
def test_explicit_reconfiguration_between_fits(matrices, requested, setter):
    first, second = matrices
    pca = scp.PCA(n_components=0.999, svd_solver="full").fit(first)
    assert pca.n_components == 2
    if setter == "attribute":
        pca.n_components = requested
    else:
        assert pca.set_params(n_components=requested) is pca
    assert pca.get_params()["n_components"] == requested
    pca.fit(second)
    fresh = scp.PCA(n_components=requested, svd_solver="full").fit(second)
    assert pca.n_components == fresh.n_components
    assert_allclose(pca.scores.data, fresh.scores.data)


@pytest.mark.parametrize("requested", [0.999, 2, None, "mle"])
@pytest.mark.parametrize("cloner", [clone, clone_unfitted])
def test_clone_of_fitted_pca_uses_request(matrices, requested, cloner):
    first, second = matrices
    pca = scp.PCA(n_components=requested, svd_solver="full").fit(first)
    copied = cloner(pca)
    assert copied.get_params()["n_components"] == requested
    assert not copied._fitted
    copied.fit(second)
    fresh = scp.PCA(n_components=requested, svd_solver="full").fit(second)
    assert copied.n_components == fresh.n_components
    assert_allclose(copied.scores.data, fresh.scores.data)


def test_other_parameter_update_and_failed_fit_keep_request(matrices):
    first, second = matrices
    pca = scp.PCA(n_components=0.999, svd_solver="full").fit(first)
    pca.set_params(whiten=True)
    assert pca.n_components == 0.999
    assert pca.get_params()["n_components"] == 0.999
    with pytest.raises(ValueError):
        pca.fit(np.full((20, 12), np.nan))
    assert pca.n_components == 0.999
    assert pca.get_params()["n_components"] == 0.999
    pca.fit(second)
    fresh = scp.PCA(n_components=0.999, svd_solver="full", whiten=True).fit(second)
    assert pca.n_components == fresh.n_components
    assert_allclose(pca.scores.data, fresh.scores.data)


@pytest.mark.parametrize("requested", [0.9, 4, None, "mle"])
@pytest.mark.parametrize("setter", ["held_attribute", "update_config"])
def test_traitlets_reconfiguration_preserves_request(matrices, requested, setter):
    first, second = matrices
    pca = scp.PCA(n_components=0.999, svd_solver="full").fit(first)
    assert pca.n_components == 2
    if setter == "held_attribute":
        with pca.hold_trait_notifications():
            pca.n_components = requested
    else:
        pca.update_config(Config({"PCA": {"n_components": requested}}))
    assert pca.get_params()["n_components"] == requested
    pca.fit(second)
    fresh = scp.PCA(n_components=requested, svd_solver="full").fit(second)
    assert pca.n_components == fresh.n_components
    assert_allclose(pca.scores.data, fresh.scores.data)


@pytest.mark.parametrize("requested", [0.999, 2, None, "mle"])
def test_held_notifications_preserve_fitted_reporting(matrices, requested):
    first, _ = matrices
    pca = scp.PCA(n_components=requested, svd_solver="full").fit(first)
    retained = pca.n_components
    report = str(pca)
    with pca.hold_trait_notifications():
        assert pca.n_components == retained
        assert pca.get_params()["n_components"] == requested
        assert str(pca) == report
        pca.printev()
        pca.n_components = 0.9
        assert pca.n_components == retained
        assert pca.get_params()["n_components"] == 0.9
        assert str(pca) == report
    assert pca.get_params()["n_components"] == 0.9
    assert pca.n_components == retained


def test_generated_pca_documentation_describes_public_selection_types():
    declaration = next(
        line
        for line in scp.PCA.__doc__.splitlines()
        if line.startswith("n_components :")
    )
    assert "int" in declaration
    assert "float" in declaration
    assert "mle" in declaration
    assert "None" in declaration
    assert "_pcacomponentcount" not in scp.PCA.__doc__.lower()
