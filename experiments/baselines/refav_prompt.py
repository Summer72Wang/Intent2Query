"""Prompting, code extraction and repair of the RefAV-style baseline.

Follows RefAV's released code (refAV/code_generation.py and refAV/eval.py):
- Prompt: build_context()'s template, verbatim, with RefAV's API listing, categories and examples replaced by ours.
  RefAV's sentence "Assume the log_dir, description, and output_dir variables are given. Use the given description
  variable in output_scenario." is dropped because our API takes no log_dir/output_dir (the harness still defines
  these variables and output_scenario accepts RefAV's extra arguments).
- Generation: up to 2048 new tokens, RefAV's Qwen setting (predict_scenario_qwen); temperature 0 here, as for
  Intent2Query's LLM front end (RefAV samples with Qwen's default sampling settings).
- Extraction: extract_and_save_code_blocks() logic: only closed ``` blocks count; every block is written to the same
  file, so the last one is kept; lines containing "description =" and bare "python" lines are dropped. RefAV's
  output_scenario rewriting (normalize_output_scenario_calls) is not applied: its regex stops at the first ")" and
  breaks nested calls such as output_scenario(scenario_and([a, b])), which would only add failures.
- Repair: one retry after an exception (including a response with no code block, which in RefAV raises when the
  missing file is opened), with RefAV's fix prompt appended to the context.
"""
from __future__ import annotations

import inspect

import refav_api as RS

TEMPLATE = (
    "Please use the following functions to find instances of a referred object in an autonomous driving dataset. "
    "Be precise to the description, try to avoid returning false positives. {listing} \n {categories}\n "
    "Define a single scenario for the description:{description}\n Here is a list of examples: {examples}. "
    "Only output code and comments as part of a Python block. Feel free to use a liberal amount of comments. "
    "Do not define any additional functions, or filepaths. Do not include imports. "
    "Wrap all code in one python block and do not provide alternatives. "
    "Output code even if the given functions are not expressive enough to find the scenario.")

CATEGORIES = ('Object categories (argument of get_objects_of_category): "VEHICLE", "PEDESTRIAN", "CYCLIST", and '
              '"ANY" (every object).')

# Eight examples in RefAV's format (examples.txt), written for our API. None is a benchmark intent; RefAV's own
# examples use functions our data cannot support (lanes, ego vehicle, camera view), and its "turning left" example
# is a benchmark intent (Q03).
EXAMPLES = '''```python
description = 'jaywalking pedestrian'
peds = get_objects_of_category("PEDESTRIAN")
walking_peds = has_velocity(peds, min_velocity=0.5)
# jaywalking: walking outside both the crosswalk and the sidewalk
outside_crosswalk = scenario_not(at_pedestrian_crossing(walking_peds), walking_peds)
jaywalking_peds = scenario_not(on_sidewalk(outside_crosswalk), outside_crosswalk)
output_scenario(jaywalking_peds)
```
```python
description = 'pedestrian standing in a waiting area while a vehicle turns right nearby'
peds = get_objects_of_category("PEDESTRIAN")
vehicles = get_objects_of_category("VEHICLE")
standing_peds = scenario_and([in_pedestrian_waiting_area(peds), stationary(peds)])
right_turning_vehicles = turning(vehicles, "right")
peds_near_turning_vehicles = near_objects(standing_peds, right_turning_vehicles, distance_thresh=30)
output_scenario(peds_near_turning_vehicles)
```
```python
description = 'moving vehicle with a stopped vehicle close on its left side'
vehicles = get_objects_of_category("VEHICLE")
moving_vehicles = has_velocity(vehicles, min_velocity=2)
stopped_vehicles = stationary(vehicles)
output_scenario(has_objects_in_relative_direction(moving_vehicles, stopped_vehicles, "left", within_distance=4))
```
```python
description = 'stopped cyclist that a vehicle is closing in on quickly'
cyclists = get_objects_of_category("CYCLIST")
vehicles = get_objects_of_category("VEHICLE")
stopped_cyclists = stationary(cyclists)
# the referred object is the cyclist, so the relationship is reversed
approached_cyclists = reverse_relationship(heading_toward)(vehicles, stopped_cyclists, min_closing_speed=4)
output_scenario(approached_cyclists)
```
```python
description = 'object that is braking or turning'
objects = get_objects_of_category("ANY")
braking = accelerating(objects, min_accel=-math.inf, max_accel=-1.0)
turns = turning(objects)
output_scenario(scenario_or([braking, turns]))
```
```python
description = 'vehicle inside a crosswalk with a pedestrian ahead of it'
vehicles = get_objects_of_category("VEHICLE")
peds = get_objects_of_category("PEDESTRIAN")
vehicles_in_crosswalk = at_pedestrian_crossing(vehicles)
blocked_vehicles = has_objects_in_relative_direction(vehicles_in_crosswalk, peds, "forward", within_distance=10)
output_scenario(blocked_vehicles)
```
```python
description = 'slow vehicle that is not turning, near a stopped cyclist'
vehicles = get_objects_of_category("VEHICLE")
cyclists = get_objects_of_category("CYCLIST")
slow_vehicles = has_velocity(vehicles, min_velocity=0.5, max_velocity=3)
slow_straight_vehicles = scenario_not(turning(slow_vehicles), slow_vehicles)
stopped_cyclists = stationary(cyclists)
output_scenario(near_objects(slow_straight_vehicles, stopped_cyclists, distance_thresh=8))
```
```python
description = 'cyclist at a stop bar with a conflict with any other object'
cyclists = get_objects_of_category("CYCLIST")
others = get_objects_of_category("ANY")
cyclists_at_bar = at_stop_bar(cyclists)
conflicts = has_low_time_to_collision(cyclists_at_bar, others, max_ttc=2.0, max_distance=5.0)
output_scenario(conflicts)
```'''


def listing() -> str:
    return "\n\n".join(f"def {f.__name__}{inspect.signature(f)}:\n    \"\"\"{inspect.getdoc(f)}\"\"\"" for f in RS.API)


def prompt(description: str) -> str:
    return TEMPLATE.format(listing=listing(), categories=CATEGORIES, description=description, examples=EXAMPLES)


def repair_prompt(description: str, code: str, tb: str) -> str:
    """RefAV eval.py: custom_context + "Fix the following code for '{d}' given the bug:\\n" + code + "\\n\\n" + tb."""
    return prompt(description) + f"Fix the following code for '{description}' given the bug:\n" + code + "\n\n" + tb


def extract_code(message: str):
    """Port of RefAV's extract_and_save_code_blocks(): returns the last closed code block, or None."""
    lines = message.replace("\\n", "\n").replace("\\'", "'").split("\n")
    in_block, cur, blocks = False, [], []
    for line in lines:
        if line.strip().startswith("```"):
            if not in_block:
                in_block, cur = True, []
            else:
                in_block = False
                if cur:
                    blocks.append("\n".join(cur))
                cur = []
            continue
        if in_block:
            if line.strip().lower() == "python":
                continue
            if "description =" in line:
                continue
            cur.append(line)
    return blocks[-1] if blocks else None


# RefAV: a response with no code block makes predict_scenario_from_description return None, and open(None) raises.
NO_CODE_TRACEBACK = ("Traceback (most recent call last):\n  File \"eval.py\", line 64, in create_refprog_prediction\n"
                     "    with open(scenario_filename, \"r\") as f:\n"
                     "TypeError: expected str, bytes or os.PathLike object, not NoneType\n")
