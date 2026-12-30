"""Class vocabularies for the three heads, in the order used everywhere (logits, tables, plots)."""

HEADS = ("weather", "scene", "timeofday")

CLASSES = {
    "weather": ["clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy"],
    "scene": ["city street", "highway", "residential", "parking lot", "tunnel", "gas stations"],
    "timeofday": ["daytime", "night", "dawn/dusk"],
}

# BDD100K marks frames whose tag could not be determined as "undefined"; such a frame is
# masked out of that head's loss and metrics (but still used by the other heads).
UNDEFINED = "undefined"
IGNORE = -1

HEAD_TITLES = {"weather": "Weather", "scene": "Scene", "timeofday": "Time of day"}


def encode(head: str, name: str) -> int:
    if name == UNDEFINED:
        return IGNORE
    return CLASSES[head].index(name)


def num_classes(head: str) -> int:
    return len(CLASSES[head])
