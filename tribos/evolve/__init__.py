"""
Offline self-improving outer loop (docs/agentic/self-improving-outer-loop.md).

The loop never runs in a user's chat. The product imports exactly one module from this package, `config`, which reads
the versioned `harness_config.yaml`; everything else is a developer tool started with `python -m tribos.evolve.cli`.
Keep this file free of imports so that reading the configuration stays cheap.
"""
