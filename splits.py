"""Deterministic site-local BraTS partitions for new FedMEPD experiments."""
import hashlib
import json
import random
from pathlib import Path

SEED = 3
PARTS = ("train", "val", "test")


def partition(names):
    """Keep the original training prefix. Round both cumulative cutoffs down."""
    ids = sorted(x.strip() for x in names if x.strip())
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case ID in site roster")
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    a, b = 3 * n // 5, 4 * n // 5
    if not 0 < a < b < n:
        raise ValueError("Too few cases for three non-empty partitions")
    return {"train": ids[:a], "val": ids[a:b], "test": ids[b:]}


def read_site(path):
    with open(path, encoding="utf-8-sig") as stream:
        return partition(stream)


def training_ids(path, partial=1):
    if not 0 < partial <= 1:
        raise ValueError("partial must be in (0, 1]")
    train = read_site(path)["train"]
    count = int(len(train) * partial)
    if not count:
        raise ValueError("Empty partial training set")
    return train[:count]


def volume_paths(root, names):
    """Match a case ID only at filename boundaries, never inside another ID."""
    volumes = list((Path(root) / "vol").glob("*.npy"))
    paths = []
    for case in names:
        matches = [p for p in volumes if p.stem in
                   (case, case + "_vol", "HGG_" + case + "_vol", "LGG_" + case + "_vol")]
        if len(matches) != 1:
            raise ValueError("Expected one volume for %s, found %d" % (case, len(matches)))
        paths.append(str(matches[0]))
    return paths


def site_files(dataname, setting, count=None, root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[1] / "split"
    if dataname not in ("BRATS2018", "BRATS2020"):
        raise ValueError("Expected BRATS2018 or BRATS2020")
    if "c8" in setting:
        folder = root / (dataname[-2:] + "_c8_heter_modalnum")
        server, cap = "server.csv", 8
    elif dataname == "BRATS2018" and ("m1" in setting or "m3" in setting or setting == "m2"):
        folder = root / "18_c4_c6"
        server, cap = "glb.csv", 6 if setting == "m2" else 4
    else:
        raise ValueError("No site rosters for this dataset and setting")
    if count is None:
        count = cap
    if not 1 <= count <= cap:
        raise ValueError("Invalid client count for this setting")
    rosters = {0: str((folder / server).resolve())}
    rosters.update({i: str((folder / ("c%d.csv" % i)).resolve()) for i in range(1, count + 1)})
    return rosters


def split_plan(files):
    plan, seen = {}, set()
    for site, path in files.items():
        parts = read_site(path)
        for ids in parts.values():
            if seen.intersection(ids):
                raise ValueError("Repeated case ID across sites or partitions at site %s" % site)
            seen.update(ids)
        plan[site] = parts
    return plan


def fingerprint(parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def metadata(dataname, setting, site, parts):
    return dict(protocol="site-622-v1", dataset=dataname, setting=setting,
                site=site, seed=SEED, roster=fingerprint(parts))


def check_checkpoint(checkpoint, expected):
    if checkpoint.get("split_meta") != expected:
        raise ValueError("Checkpoint has no matching 6/2/2 site metadata. "
                         "Use a newly trained matching checkpoint for this evaluation.")
