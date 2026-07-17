"""Shared schema constants."""

CLASS_NAMES = ("compliant", "spill", "surface_residue", "obstruction")
SENSOR_FIELDS = ("temperature_c", "humidity_pct", "door_open_seconds")
SPLITS = ("train", "validation", "test")

# These values only normalize the synthetic sensor ranges. They are not food-safety limits.
SENSOR_CENTERS = (5.5, 58.0, 22.0)
SENSOR_SCALES = (5.0, 25.0, 30.0)

