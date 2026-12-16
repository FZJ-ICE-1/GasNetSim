"""Test-wide settings.

No test draws a figure, but GasNetSim imports matplotlib with the package.
The non-interactive backend keeps the tests from starting a GUI event loop
(on macOS, the default backend can block a test run in AppKit).
"""
import matplotlib

matplotlib.use("Agg")
