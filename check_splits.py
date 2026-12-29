"""Run from the repository root with python check_splits.py. No GPU required."""
import ast
import random
from pathlib import Path
from dataset.splits import (PARTS, site_files, partition, split_plan, metadata,
                            training_ids, check_checkpoint)


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("An invalid input was accepted")


def main():
    state = random.getstate()
    reject(partition, ["x", "x", "y", "z"])
    reject(partition, ["x", "y"])
    for year, setting in (("BRATS2018", "c8"), ("BRATS2020", "c8"),
                          ("BRATS2018", "m1"), ("BRATS2018", "m2"), ("BRATS2018", "m3")):
        files = site_files(year, setting)
        plan = split_plan(files)
        reject(split_plan, {0: files[0], 1: files[0]})
        print(year, setting, "site / train / val / test")
        for site, path in files.items():
            parts = plan[site]
            raw = Path(path).read_text(encoding="utf-8-sig").splitlines()
            ids = sorted(x.strip() for x in raw if x.strip())
            random.Random(3).shuffle(ids)
            a, b = int(.6 * len(ids)), int(.8 * len(ids))
            if not (training_ids(path) == parts["train"] == ids[:a] and
                    parts["val"] == ids[a:b] and parts["test"] == ids[b:] and
                    parts == partition(reversed(raw))):
                raise AssertionError("Unexpected partition")
            tag = metadata(year, setting, site, parts)
            check_checkpoint({"split_meta": tag}, tag)
            reject(check_checkpoint, {}, tag)
            reject(check_checkpoint, {"split_meta": dict(tag, site=-1)}, tag)
            print(site, *(len(parts[key]) for key in PARTS))
        totals = tuple(sum(len(p[key]) for p in plan.values()) for key in PARTS)
        print("total", *totals)
        if setting == "c8" and totals != {"BRATS2018": (168, 56, 61),
                                          "BRATS2020": (218, 74, 77)}[year]:
            raise AssertionError("Unexpected counts for the public rosters")
    if random.getstate() != state:
        raise AssertionError("Global RNG was changed")
    for script, expected in (("fl_train_clsPasData_async.py", ["val", "val"]),
                             ("LC_RF_inference.py", ["test"])):
        source = Path(__file__).with_name(script).read_text(encoding="utf8")
        calls = [c for c in ast.walk(ast.parse(source)) if isinstance(c, ast.Call)
                 and getattr(c.func, "id", None) == "Brats_test"]
        if len(calls) != len(expected) or [ast.literal_eval(k.value) for c in calls
                for k in c.keywords if k.arg == "split"] != expected:
            raise AssertionError("Unexpected evaluation split in " + script)
    print("PASS: explicit val/test routing, unique IDs, coverage, reproducibility and metadata")


if __name__ == "__main__":
    main()
