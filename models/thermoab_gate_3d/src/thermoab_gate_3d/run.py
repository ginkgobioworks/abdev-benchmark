"""CLI entry point for ThermoAb-Gate-3D."""

from abdev_core import create_cli_app

from .model import ThermoAbGate3DModel

app = create_cli_app(ThermoAbGate3DModel, "ThermoAb-Gate-3D")

if __name__ == "__main__":
    app()
