"""Shared pytest configuration.

The spline losslessness assertions require double precision, which JAX does not
enable by default; we turn it on here before any JAX array is created.
"""

import jax

jax.config.update("jax_enable_x64", True)
