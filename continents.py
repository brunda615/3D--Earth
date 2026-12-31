"""Approximate continent outlines and geographic hit-testing.

Coordinates use (longitude, latitude) in degrees. The polygons are intentionally
kept separate from rendering so country polygons can replace them later.
"""
import cv2
import numpy as np

CONTINENTS = {
    "North America": [
        (-168, 65), (-150, 70), (-130, 72), (-112, 70), (-96, 74),
        (-82, 72), (-62, 58), (-52, 48), (-60, 42), (-66, 45),
        (-78, 25), (-82, 9), (-96, 15), (-105, 22), (-115, 28),
        (-123, 38), (-130, 48), (-150, 58), (-168, 65),
    ],
    "South America": [
        (-81, 12), (-70, 10), (-60, 8), (-50, 2), (-48, -8),
        (-52, -18), (-58, -28), (-65, -40), (-70, -55),
        (-76, -50), (-74, -35), (-78, -20), (-81, -5), (-81, 12),
    ],
    "Europe": [
        (-10, 36), (0, 43), (10, 44), (18, 40), (28, 42),
        (38, 48), (32, 56), (24, 60), (18, 70), (5, 71), (-5, 62),
        (-10, 52), (-10, 36),
    ],
    "Africa": [
        (-17, 37), (5, 37), (32, 31), (43, 12), (50, 10), (42, -12),
        (34, -25), (25, -35), (17, -34), (10, -18), (0, -5),
        (-10, 5), (-17, 20), (-17, 37),
    ],
    "Asia": [
        (28, 42), (40, 55), (60, 65), (85, 72), (110, 75),
        (140, 62), (160, 58), (178, 52), (160, 42), (145, 38),
        (135, 30), (120, 22), (110, 8), (98, 5), (90, 20),
        (78, 8), (68, 24), (55, 25), (45, 35), (28, 42),
    ],
    "Oceania": [
        (112, -11), (130, -10), (145, -15), (154, -27), (150, -39),
        (137, -44), (122, -36), (114, -25), (112, -11),
    ],
    # The first sequence is the Antarctic coastline, running west-to-east.
    # The lower edge of the polygon closes the filled area at the South Pole.
    "Antarctica": [
        (-180, -68), (-140, -72), (-100, -70), (-60, -74), (-20, -69),
        (20, -72), (60, -68), (100, -72), (140, -68), (180, -72),
        (180, -90), (-180, -90), (-180, -68),
    ],
}


def point_in_polygon(lon, lat, polygon):
    """Return whether a geographic point is inside a polygon."""
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if (yi > lat) != (yj > lat):
            crossing = (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi
            if lon < crossing:
                inside = not inside
        j = i
    return inside


def _normalise_longitude(lon):
    """Map longitude to [-180, 180], using one canonical value at the seam."""
    return ((float(lon) + 180.0) % 360.0) - 180.0


def continent_at(lon, lat):
    """Return the continent under a geographic coordinate, if any."""
    if lon is None or lat is None:
        return None
    lon = _normalise_longitude(lon)
    lat = float(lat)
    if not -90.0 <= lat <= 90.0:
        return None

    # Antarctica surrounds the South Pole; normalising longitude makes
    # +180 and -180 resolve to the same point at the map seam.
    if lat <= -68.0 and point_in_polygon(lon, lat, CONTINENTS["Antarctica"]):
        return "Antarctica"

    for name, polygon in CONTINENTS.items():
        if name == "Antarctica":
            continue
        if point_in_polygon(lon, lat, polygon):
            return name
    return None


def _geo_to_pixel(lon, lat, width, height):
    x = int(round((lon / 360.0 + 0.5) * (width - 1)))
    y = int(round((0.5 - lat / 180.0) * (height - 1)))
    return [x, y]


def draw_borders(texture):
    """Draw continent borders without Antarctica's artificial pole closure."""
    height, width = texture.shape[:2]
    for name, polygon in CONTINENTS.items():
        if name == "Antarctica":
            coast = np.asarray(
                [_geo_to_pixel(lon, lat, width, height) for lon, lat in polygon[:10]],
                dtype=np.int32,
            )
            cv2.polylines(texture, [coast], False, (238, 242, 246), 1, cv2.LINE_AA)
            continue

        points = np.asarray(
            [_geo_to_pixel(lon, lat, width, height) for lon, lat in polygon],
            dtype=np.int32,
        )
        cv2.polylines(texture, [points], True, (238, 242, 246), 1, cv2.LINE_AA)
    return texture


def screen_to_geo(x, y, control, frame_width, frame_height):
    """Convert a webcam pixel to the visible globe's geographic coordinates."""
    size = max(2.0, frame_height * control.diameter)
    cx, cy = control.center[0] * frame_width, control.center[1] * frame_height
    sx = (x - cx) / (size / 2)
    sy = (cy - y) / (size / 2)
    radius2 = sx * sx + sy * sy
    if radius2 > 1:
        return None
    sz = np.sqrt(max(0.0, 1.0 - radius2))
    screen_normal = np.array([sx, sy, sz], dtype=np.float64)
    cyaw, syaw = np.cos(control.yaw), np.sin(control.yaw)
    cp, sp = np.cos(control.pitch), np.sin(control.pitch)
    rotation = np.array([
        [cyaw, syaw * sp, syaw * cp],
        [0.0, cp, -sp],
        [-syaw, cyaw * sp, cyaw * cp],
    ])
    normal = screen_normal @ rotation
    lon = np.degrees(np.arctan2(normal[0], normal[2]))
    lat = np.degrees(np.arcsin(np.clip(normal[1], -1.0, 1.0)))
    return lon, lat


def highlight_continent(texture, name):
    """Return a subtly tinted texture for the selected continent."""
    result = texture.copy()
    polygon = CONTINENTS.get(name)
    if polygon is None:
        return result

    height, width = result.shape[:2]
    points = np.asarray(
        [_geo_to_pixel(lon, lat, width, height) for lon, lat in polygon],
        dtype=np.int32,
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 255)

    tint = np.zeros_like(result)
    tint[:] = (48, 94, 112)
    alpha = (mask.astype(np.float32) / 255.0 * 0.20)[..., None]
    result = (result.astype(np.float32) * (1 - alpha)
              + tint.astype(np.float32) * alpha).astype(np.uint8)
    draw_borders(result)
    return result
