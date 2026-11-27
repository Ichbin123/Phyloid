import numpy as np
from phyloid.evolution import EvolutionConfig, simulate_environment
from phyloid.likelihood import LikelihoodConfig, observation_loglik_matrix, tree_model_profile


def test_missing_is_ignored():
    G = np.array([[1, -1], [0, 1]], dtype=np.int8)
    clones = np.array([[1, 0], [0, 1]], dtype=np.int8)
    ll = observation_loglik_matrix(G, clones, 0.01, 0.1)
    assert ll.shape == (2, 2)
    G2 = G.copy(); G2[0, 1] = 0
    ll2 = observation_loglik_matrix(G2, clones, 0.01, 0.1)
    assert not np.allclose(ll, ll2)


def test_profile_finite():
    item = simulate_environment(EvolutionConfig(model="dollo1", n=3, m=40), rng=np.random.default_rng(4))
    cfg = LikelihoodConfig(alpha_grid=(0.01,), beta_grid=(0.1,), max_event_configs=32)
    out = tree_model_profile(item["G"], item["parent"], "dollo1", cfg)
    assert np.isfinite(out["score"])
