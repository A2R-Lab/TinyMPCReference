import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))

import argparse
import numpy as np

from src.quadrotor import QuadrotorDynamics


def hover_linearization(quad):
    xg = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return quad.get_linearized_dynamics(xg, quad.hover_thrust)


def classify_eigs(eigvals, tol=1e-6):
    radii = np.abs(eigvals)
    stable = int(np.sum(radii < 1.0 - tol))
    unstable = int(np.sum(radii > 1.0 + tol))
    marginal = eigvals.size - stable - unstable
    return stable, marginal, unstable


def print_spectrum(label, quad, show_eigs=False):
    A, _ = hover_linearization(quad)
    eigvals = np.linalg.eigvals(A)
    stable, marginal, unstable = classify_eigs(eigvals)

    print(label)
    print(f"  stable={stable} marginal={marginal} unstable={unstable}")
    print(f"  |lambda| min={np.min(np.abs(eigvals)):.6f} max={np.max(np.abs(eigvals)):.6f}")
    print(f"  sorted |lambda|={np.array2string(np.sort(np.abs(eigvals)), precision=6)}")
    if show_eigs:
        print(f"  eigvals={np.array2string(eigvals, precision=6)}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Inspect the hover linearization spectrum.")
    parser.add_argument(
        "--shaped-only",
        action="store_true",
        help="Only print the spectrum for the shaped model preset.",
    )
    parser.add_argument(
        "--show-eigs",
        action="store_true",
        help="Print the full eigenvalue list in addition to magnitudes.",
    )
    args = parser.parse_args()

    if not args.shaped_only:
        print_spectrum("Baseline model", QuadrotorDynamics(), show_eigs=args.show_eigs)

    shaped_kwargs = QuadrotorDynamics.spectral_shaping_defaults()
    print("Spectral shaping preset")
    for key, value in shaped_kwargs.items():
        print(f"  {key}={value}")
    print()
    print_spectrum(
        "Shaped model",
        QuadrotorDynamics(**shaped_kwargs),
        show_eigs=args.show_eigs,
    )


if __name__ == "__main__":
    main()
