import numpy as np
from phyloid.evolution import EvolutionConfig, model_configurations, simulate_environment
from amortclone.arborescence import is_valid_parent


def test_models_generate_valid_data():
    rng = np.random.default_rng(2)
    for model in ("isa", "dollo1", "parallel1", "finite1"):
        item = simulate_environment(EvolutionConfig(model=model, n=4, m=30), rng=rng)
        assert item["G"].shape == (30, 4)
        assert is_valid_parent(item["parent"])
        assert item["clones"].shape == (5, 4)


def test_relaxed_configurations_include_null():
    parent = np.array([4, 0, 1, 0])
    for model in ("dollo1", "parallel1", "finite1"):
        configs = model_configurations(parent, model)
        assert any(c["event"]["type"] == "none" for c in configs)
