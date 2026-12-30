"""CranioCalib: Local CV craniofacial anthropometry and monotonic 96-metric calibration."""

from __future__ import annotations

from cranio_calib.cli import app


def main() -> None:
    app()


__all__ = ["app", "main"]
