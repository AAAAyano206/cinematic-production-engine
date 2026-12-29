"""Bake the P3 camera plates for the P4 copper-orange car."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np


FRAME = (1024, 1536)
SIDE = (slice(440, 865), slice(150, 1390))


def read_plate(directory, name, view, flags):
    """Read the P3 source on the renderer's full-size pixel grid."""
    side = view == "03"
    path = directory / f"{name}{'' if side else view}.png"
    plate = cv.imread(str(path), flags)
    expected = (425, 1240) if side else FRAME
    if plate is None:
        raise ValueError(f"could not read {path.name}")
    if plate.shape[:2] != expected:
        raise ValueError(f"{path.name} has shape {plate.shape[:2]}, expected {expected}")
    if not side:
        return plate
    full = np.zeros(FRAME + plate.shape[2:], dtype=plate.dtype)
    full[SIDE] = plate
    return full


def side_protection():
    """P3 supplies the side lamp and wheel shapes directly in render.py."""
    protect = np.zeros(FRAME, dtype=np.uint8)
    tail_lamp = np.array([[1307, 605], [1341, 600], [1346, 621], [1322, 623]])
    cv.fillPoly(protect, [tail_lamp.astype(np.int32)], 255)
    for hub in ((399, 750), (1139, 749)):
        cv.circle(protect, hub, 89, 255, thickness=cv.FILLED)
    return protect


def load_view(directory, view):
    car = read_plate(directory, "car", view, cv.IMREAD_COLOR)
    paint = read_plate(directory, "paint", view, cv.IMREAD_GRAYSCALE)
    body = read_plate(directory, "body", view, cv.IMREAD_GRAYSCALE)
    protected = read_plate(directory, "glass", view, cv.IMREAD_GRAYSCALE).copy()
    if view == "03":
        np.maximum(protected, side_protection(), out=protected)
    else:
        for name in ("lamp", "tire"):
            layer = read_plate(directory, name, view, cv.IMREAD_GRAYSCALE)
            np.maximum(protected, layer, out=protected)
    # Preserve every pixel touched by the exclusion layers, including their antialiasing.
    coverage = np.minimum(paint, body)
    coverage[protected != 0] = 0
    return car, coverage


def smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def to_linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_srgb(linear):
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def copper_material(car, coverage):
    """Tint the base and metallic response under a source-color clear coat."""
    result = car.copy()
    valid = coverage != 0
    if not valid.any():
        return result

    source_srgb = car[valid].astype(np.float32) / 255.0
    source = to_linear(source_srgb)
    luma = source @ np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)
    weights = coverage.astype(np.float32) / 255.0
    weighted_luma = np.zeros_like(weights)
    weighted_luma[valid] = luma * weights[valid]
    # Blur within paint only. Keep small highlights and rain texture in the source
    # layer so isolated bright droplets do not acquire a second pigment edge.
    lit_panel = cv.GaussianBlur(weighted_luma, (0, 0), 1.8)[valid]
    lit_panel /= cv.GaussianBlur(weights, (0, 0), 1.8)[valid]
    value = to_srgb(lit_panel)
    shade = smoothstep(0.025, 0.11, to_srgb(luma))
    metallic = smoothstep(0.15, 0.51, value)[:, None]
    clear_coat = smoothstep(0.38, 0.73, value)[:, None]

    # Thin, darker copper base in the troughs. Its flakes add a warmer response
    # where the existing light grazes curved panels and body creases.
    base_bgr = np.array([0.25, 0.59, 2.24], dtype=np.float32)
    flake_bgr = np.array([0.31, 0.82, 2.18], dtype=np.float32)
    pigment = base_bgr + metallic * (flake_bgr - base_bgr)
    panel_light = 1.60 * lit_panel[:, None] + 0.005 * (1.0 - metallic)
    tinted = panel_light * pigment

    # Blend back the original reflected color as a separate clear-coat response.
    # The per-pixel signal retains the shape and texture of the plate's reflections.
    pigment_weight = 0.90 * (1.0 - clear_coat)
    color_shift = pigment_weight * (tinted - lit_panel[:, None])
    alpha = (weights[valid] * shade)[:, None]
    result[valid] = np.rint(255.0 * to_srgb(source + alpha * color_shift)).astype(np.uint8)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing the P3 camera plates and masks")
    directory = parser.parse_args().directory
    try:
        views = {view: load_view(directory, view) for view in ("02", "03", "04")}
        for view, (car, coverage) in views.items():
            output = directory / f"copper{view}.png"
            if not cv.imwrite(str(output), copper_material(car, coverage)):
                raise ValueError(f"could not write {output.name}")
            print(output.name)
    except (ValueError, cv.error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
