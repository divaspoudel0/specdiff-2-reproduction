import json
from pathlib import Path


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def section(config, name):
    return config.get(name, {})


def write_json(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
