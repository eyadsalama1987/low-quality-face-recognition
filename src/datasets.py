"""Dataset readers -> lists of sample dicts.

Each sample: {"path", "subject", "domain" ("H" clear / "L" low quality),
              "cam", "dist", "lmk"}
cam/dist are None where not applicable; lmk is a (4, 2) array of
[left eye, right eye, nose tip, mouth centre] in image pixels, or None.

Local layout (verified 2026-11-11, see datasets/README in the work notes):
  datasets/SCface/
    mugshot_frontal_cropped_all/001_frontal.JPG        H: gallery (130)
    surveillance_cameras_all/001_cam{1..7}_{1..3}.jpg  L: probes  (130 x 21)
                             001_cam8.jpg              IR mugshot (unused)
    mugshot_frontal_original_all/, mugshot_rotation_all/  (unused)
    metadata/*.txt   per-image landmarks + features.txt (gender, beard, glasses)
  The zip's surveillance_cameras_distance_*/ folders are byte-identical copies
  of surveillance_cameras_all/ and were not extracted.
"""
import os
import re
import glob

import numpy as np

# cam1..cam5 = visible light, cam6..cam7 = infrared; distance 1/2/3 = 4.20/2.60/1.00 m
SCFACE_DIST_M = {1: 4.20, 2: 2.60, 3: 1.00}
_MUG = re.compile(r"^(\d{3})_frontal\.(jpe?g|png|bmp)$", re.I)
_CAM = re.compile(r"^(\d{3})_cam(\d)_(\d)\.(jpe?g|png|bmp)$", re.I)


def scface_landmarks(root):
    """metadata/*.txt rows: <image stem> lx ly rx ry nx ny mx my -> {stem: (4,2)}."""
    out = {}
    for txt in glob.glob(os.path.join(root, "metadata", "*.txt")):
        with open(txt) as f:
            for line in f:
                t = line.split()
                if len(t) == 9 and t[1].isdigit():
                    out[t[0]] = np.array(t[1:], dtype=np.float32).reshape(4, 2)
    return out


def scface(root, infrared=False):
    lmk = scface_landmarks(root)
    out = []
    for p in glob.glob(os.path.join(root, "mugshot_frontal_cropped_all", "*")):
        m = _MUG.match(os.path.basename(p))
        if m:
            out.append({"path": p, "subject": int(m.group(1)), "domain": "H",
                        "cam": None, "dist": None,
                        "lmk": lmk.get(os.path.splitext(os.path.basename(p))[0])})
    for p in glob.glob(os.path.join(root, "surveillance_cameras_all", "*")):
        m = _CAM.match(os.path.basename(p))
        if not m:
            continue  # e.g. 001_cam8.jpg (IR mugshot)
        cam, dist = int(m.group(2)), int(m.group(3))
        if cam > 5 and not infrared:
            continue
        out.append({"path": p, "subject": int(m.group(1)), "domain": "L",
                    "cam": cam, "dist": dist,
                    "lmk": lmk.get(os.path.splitext(os.path.basename(p))[0])})
    return sorted(out, key=lambda s: (s["subject"], s["domain"], s["cam"] or 0, s["dist"] or 0))


def xqlfw_pairs(root, pairs_file=None, image_dir=None):
    """XQLFW uses the LFW pairs format:
         name idx1 idx2            -> same person
         name1 idx1 name2 idx2     -> different people
    Returns list of (path_a, path_b, is_same)."""
    pairs_file = pairs_file or _first(root, ["xqlfw_pairs.txt", "pairs.txt"])
    image_dir = image_dir or _first_dir(root, ["xqlfw_aligned_112", "xqlfw_aligned", "images"])
    img = lambda n, i: os.path.join(image_dir, n, f"{n}_{int(i):04d}.jpg")
    out = []
    with open(pairs_file) as f:
        for line in f:
            t = line.split()
            if len(t) == 3:
                out.append((img(t[0], t[1]), img(t[0], t[2]), True))
            elif len(t) == 4:
                out.append((img(t[0], t[1]), img(t[2], t[3]), False))
    return out


def _first(root, names):
    for n in names:
        hits = glob.glob(os.path.join(root, "**", n), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"none of {names} under {root}")


def _first_dir(root, names):
    for n in names:
        hits = [h for h in glob.glob(os.path.join(root, "**", n), recursive=True) if os.path.isdir(h)]
        if hits:
            # zips often nest the folder in itself (xqlfw_aligned_112/xqlfw_aligned_112/<person>/):
            # take the deepest match, which is the one holding the person folders
            return max(hits, key=lambda h: os.path.normpath(h).count(os.sep))
    raise FileNotFoundError(f"none of {names} under {root}")
