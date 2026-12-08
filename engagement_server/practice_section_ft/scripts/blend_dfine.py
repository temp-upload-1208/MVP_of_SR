"""A model part of the way from the first version to the newly taught one: every weight = (1 - a) * first + a * taught
(the taught one started from the first, so the weights lie close; the known way to keep what a model could do before
it was taught further on a narrower kind of picture). Writes the same three files.

    python -B blend.py <first folder> <taught folder> <a: 0..1> <out folder>"""
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

first, taught, a, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
one, two = load_file(f"{first}/model.safetensors"), load_file(f"{taught}/model.safetensors")
assert one.keys() == two.keys(), "not the same model"
made, moved = {}, 0.0
for key in one:
    if torch.is_floating_point(one[key]):
        made[key] = ((1 - a) * one[key].double() + a * two[key].double()).to(one[key].dtype)
        moved = max(moved, float((two[key].double() - one[key].double()).abs().max()))
    else:
        made[key] = two[key]
os.makedirs(out, exist_ok=True)
save_file(made, f"{out}/model.safetensors", metadata={"format": "pt"})
shutil.copy(f"{taught}/config.json", f"{out}/config.json")
shutil.copy(f"{first}/preprocessor_config.json", f"{out}/preprocessor_config.json")
print(out, "a", a, "tensors", len(made), "largest change of a weight between the two", round(moved, 4))
