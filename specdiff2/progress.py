import json
import time


def plan(phases):
    print("::orx:: " + json.dumps({"plan": phases}), flush=True)


def step(phase, step_index, total, metrics=None):
    payload = {"phase": phase, "step": step_index, "of": total, "t": round(time.time(), 1)}
    if metrics:
        payload["m"] = metrics
    print("::orx:: " + json.dumps(payload), flush=True)


def row(name, metrics):
    payload = {"row": name, "m": metrics}
    print("::orx:: " + json.dumps(payload), flush=True)
