"""Tantular agent-defense D0: offline policy evaluator and replay suite (simulation only).

No executor, network client, model client or environment/secret access belongs here.
Decisions are policy evaluations over synthetic records; they are not runtime enforcement.
"""

MODE = "simulated_d0"
