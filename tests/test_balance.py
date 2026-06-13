import jax.numpy as jnp

from adakan.losses.balance import grad_norm_weights


def test_grad_norm_weights_balance_two_terms():
    params = {"w": jnp.array([1.0, 2.0, 3.0])}

    # term A has a much larger gradient than term B
    def term_a(p):
        return 100.0 * jnp.sum(p["w"] ** 2)

    def term_b(p):
        return 0.01 * jnp.sum(p["w"])

    weights = grad_norm_weights({"a": term_a, "b": term_b}, params)
    # the term with the smaller gradient gets the larger weight
    assert weights["b"] > weights["a"]
    assert weights["a"] > 0 and weights["b"] > 0


def test_grad_norm_weights_ema_smoothing():
    params = {"w": jnp.array([1.0, 2.0])}

    def term_a(p):
        return jnp.sum(p["w"] ** 2)

    def term_b(p):
        return jnp.sum(p["w"])

    prev = {"a": 1.0, "b": 1.0}
    w = grad_norm_weights({"a": term_a, "b": term_b}, params, prev_weights=prev, alpha=0.9)
    # EMA keeps weights close to the previous value for one step
    assert all(0.0 < v for v in w.values())
