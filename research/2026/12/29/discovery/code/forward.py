"""Deterministic vehicle-subsystem response surfaces from time integration."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=4)
def _pulse(hz, duration, width):
    # sin² gives both zero height and zero slope at the ends of the input pulse.
    elapsed = np.arange(round(hz * duration)) / hz
    pulse = np.zeros_like(elapsed)
    active = elapsed < width
    pulse[active] = np.sin(np.pi * elapsed[active] / width) ** 2
    pulse.setflags(write=False)
    return pulse


def _suspension(stiffness_scale, damping_scale, excitation, hz):
    """Quarter car with sprung/unsprung masses, bump stop and road contact."""
    body_mass, wheel_mass = 325.0, 43.0
    preload = (body_mass + wheel_mass) * 9.81
    spring = 26_000.0 * stiffness_scale
    damper = 1_900.0 * damping_scale
    road_height = 0.10 * excitation
    dt = 1.0 / hz
    body, wheel, body_v, wheel_v, peak = np.zeros((5, excitation.size))

    for pulse in _pulse(hz, 0.36, 0.080):
        travel = wheel - body
        bump_stop = np.maximum(travel - 0.035, 0.0)
        link = spring * travel + damper * (wheel_v - body_v) + 8e6 * bump_stop**2
        normal = np.maximum(preload + 210_000.0 * (road_height * pulse - wheel), 0.0)
        body_v += (dt / body_mass) * link
        wheel_v += (dt / wheel_mass) * (normal - preload - link)
        body += dt * body_v
        wheel += dt * wheel_v
        np.maximum(peak, wheel - body, out=peak)

    return peak


def _tire(stiffness_scale, damping_scale, excitation, hz):
    """Radial tire compression under a smooth load pulse above static preload."""
    preload, effective_mass = 3_200.0, 36.0
    spring = 185_000.0 * stiffness_scale
    damper = 900.0 * damping_scale
    static_compression = preload / spring
    load_amplitude = 10_000.0 * excitation
    dt = 1.0 / hz
    travel, velocity, peak = np.zeros((3, excitation.size))

    for pulse in _pulse(hz, 0.18, 0.040):
        compression = static_compression + travel
        bottoming = np.maximum(compression - 0.034, 0.0)
        contact = preload + spring * travel + 14e6 * bottoming**2 + damper * velocity
        normal = np.where(compression > 0.0, np.maximum(contact, 0.0), 0.0)
        velocity += (dt / effective_mass) * (preload + load_amplitude * pulse - normal)
        travel += dt * velocity
        np.maximum(peak, travel, out=peak)

    return peak


def _impact(stiffness_scale, damping_scale, excitation, hz):
    """Two-body normal collision in the relative coordinate at first contact."""
    reduced_mass = 1.0 / (1.0 / 1_200.0 + 1.0 / 1_500.0)
    spring = 1.0e6 * stiffness_scale
    loss = 0.10 * damping_scale
    dt = 1.0 / hz
    overlap, peak = np.zeros((2, excitation.size))
    closing_speed = 12.0 * excitation

    for _ in range(round(0.24 * hz)):
        crush = np.maximum(overlap, 0.0)
        # A progressive elastic force with Hunt–Crossley-type compression loss.
        contact = (spring + 4e7 * crush**2) * crush * np.maximum(1.0 + loss * closing_speed, 0.0)
        closing_speed -= (dt / reduced_mass) * contact
        overlap += dt * closing_speed
        np.maximum(peak, overlap, out=peak)

    return peak


_TASKS = {"suspension": _suspension, "tire": _tire, "impact": _impact}


def response(task, x, hz):
    """Integrate an (N, 3) batch and return N peak compressions in mm.

    The columns scale stiffness, damping and excitation, respectively. Both
    material scales may range from 0.68 to 1.32, and excitation from 0 to 1.
    """
    if task not in _TASKS:
        raise ValueError("Expected task 'suspension', 'tire' or 'impact'.")
    if hz not in (4800, 9600):
        raise ValueError("Expected 4800 or 9600 Hz.")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("Expected an (N, 3) input array.")
    if not np.isfinite(x).all() or not ((0.68 <= x[:, :2]) & (x[:, :2] <= 1.32)).all():
        raise ValueError("Expected finite inputs and material scales in [0.68, 1.32].")
    if not ((0.0 <= x[:, 2]) & (x[:, 2] <= 1.0)).all():
        raise ValueError("Expected excitation in [0, 1].")
    if not len(x):
        return np.empty(0, dtype=np.float64)
    return 1_000.0 * _TASKS[task](*x.T, int(hz))
