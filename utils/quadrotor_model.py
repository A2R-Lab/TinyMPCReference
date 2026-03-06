import numpy as np

from src.quadrotor import QuadrotorDynamics


def add_spectral_shaping_args(parser):
    parser.add_argument(
        "--spectral-shaping",
        action="store_true",
        help="Enable the default drag/spring/torque preset that separates the hover spectrum.",
    )
    parser.add_argument(
        "--k-drag",
        nargs="+",
        type=float,
        metavar="C",
        help="Aerodynamic drag coefficient(s). Pass 1 value for isotropic drag or 3 values for xyz.",
    )
    parser.add_argument(
        "--k-pos",
        nargs="+",
        type=float,
        metavar="C",
        help="Position spring coefficient(s). Pass 1 value for isotropic stiffness or 3 values for xyz.",
    )
    parser.add_argument(
        "--k-ang-drag",
        nargs="+",
        type=float,
        metavar="C",
        help="Angular drag coefficient(s). Pass 1 value or 3 values for roll/pitch/yaw.",
    )
    parser.add_argument(
        "--k-yaw-spring",
        type=float,
        help="Yaw restoring coefficient.",
    )
    parser.add_argument(
        "--payload-gravity-coeff",
        nargs="+",
        type=float,
        metavar="C",
        help="Payload gravity torque surrogate coefficient(s). Pass 1 value or 3 values for roll/pitch/yaw.",
    )


def _coerce_vec3(values, name):
    if values is None:
        return None

    arr = np.asarray(values, dtype=float)
    if arr.size == 1:
        return np.full(3, arr.item())
    if arr.size == 3:
        return arr

    raise ValueError(f"{name} expects either 1 value or 3 values")


def resolve_quadrotor_kwargs(args):
    quad_kwargs = {}

    if getattr(args, "spectral_shaping", False):
        quad_kwargs.update(QuadrotorDynamics.spectral_shaping_defaults())

    overrides = {
        "k_drag": _coerce_vec3(getattr(args, "k_drag", None), "k_drag"),
        "k_pos": _coerce_vec3(getattr(args, "k_pos", None), "k_pos"),
        "k_ang_drag": _coerce_vec3(getattr(args, "k_ang_drag", None), "k_ang_drag"),
        "k_yaw_spring": getattr(args, "k_yaw_spring", None),
        "payload_gravity_coeff": _coerce_vec3(
            getattr(args, "payload_gravity_coeff", None),
            "payload_gravity_coeff",
        ),
    }

    for key, value in overrides.items():
        if value is not None:
            quad_kwargs[key] = value

    return quad_kwargs


def format_quadrotor_kwargs(quad_kwargs):
    if not quad_kwargs:
        return "disabled"

    parts = []
    for key in [
        "k_drag",
        "k_pos",
        "k_ang_drag",
        "k_yaw_spring",
        "payload_gravity_coeff",
    ]:
        if key in quad_kwargs:
            parts.append(f"{key}={quad_kwargs[key]}")

    return ", ".join(parts)
