"""Held-out belt and pillar dynamics for the second discovery experiment."""

import numpy as np


def _belt(stiffness_scale, damping_scale, excitation, hz):
    """Torso excursion with slack, webbing compliance and irreversible payout."""
    dt = 1.0 / hz
    mass, slack, force_limit = 36.0, 0.035, 3_100.0
    stiffness = 52_000.0 * stiffness_scale
    damping_per_step = 300.0 * damping_scale / dt
    payout_stiffness = stiffness + damping_per_step
    deceleration_amplitude = 180.0 * excitation
    pulse_duration = 0.090
    midpoint = (np.arange(round(0.30 * hz)) + 0.5) * dt
    pulse = np.sin(np.pi * np.minimum(midpoint / pulse_duration, 1.0)) ** 2
    pulse[midpoint >= pulse_duration] = 0.0
    excursion, velocity, payout, stretch, peak = np.zeros((5, excitation.size))

    for weight in pulse:
        excursion += dt * velocity
        trial_stretch = np.maximum(excursion - slack - payout, 0.0)
        trial_force = stiffness * trial_stretch + damping_per_step * (trial_stretch - stretch)
        released = np.maximum(trial_force - force_limit, 0.0) / payout_stiffness
        payout += released
        stretch = trial_stretch - released
        tension = np.clip(trial_force, 0.0, force_limit)
        velocity += dt * (deceleration_amplitude * weight - tension / mass)
        np.maximum(peak, excursion, out=peak)

    return peak


def _pillar(stiffness_scale, damping_scale, excitation, hz):
    """Normal crush of a hardening elastoplastic member against a moving mass."""
    dt = 1.0 / hz
    mass, yield_force, hardening = 440.0, 30_000.0, 220_000.0
    stiffness = 1_500_000.0 * stiffness_scale
    damping = 2_100.0 * damping_scale
    return_stiffness = stiffness + hardening
    approach_speed = 8.0 * excitation
    displacement, permanent, peak = np.zeros((3, excitation.size))

    for _ in range(round(0.28 * hz)):
        displacement += dt * approach_speed
        trial_force = stiffness * np.maximum(displacement - permanent, 0.0)
        threshold = yield_force + hardening * permanent
        plastic_step = np.maximum(trial_force - threshold, 0.0) / return_stiffness
        permanent += plastic_step
        elastic_force = trial_force - stiffness * plastic_step
        force = np.where(elastic_force > 0.0, np.maximum(elastic_force + damping * approach_speed, 0.0), 0.0)
        approach_speed -= (dt / mass) * force
        np.maximum(peak, displacement, out=peak)

    return peak


_TASKS = {"belt": _belt, "pillar": _pillar}


def response(task, x, hz):
    """Return peak forward excursion or crush in mm for an (N, 3) batch."""
    if task not in _TASKS:
        raise ValueError("Expected task 'belt' or 'pillar'.")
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
