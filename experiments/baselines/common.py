"""Shared code of the baselines.

Data loading, time-aligned scene representations (26 scene features, STL signals, captions),
intent folds, cutoff selection and metrics. Scenes are loaded with intent2query.data.corpus (one
heading convention, co-located duplicate tracks removed); intents and labels come from the
package's benchmark/ directory.
"""
from __future__ import annotations

import json
import math
import pickle
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DT = 0.1  # common 10 Hz grid, as in the reference labeler
ZONE_WORDS = {"xwalk": "crosswalk", "sidewalk": "sidewalk",
              "pedwait": "pedestrian waiting area", "stopbar": "stop bar"}
ZONE_ORDER = ["crosswalk", "sidewalk", "pedestrian waiting area", "stop bar"]

CORPORA = ("laddms", "ngsim", "interaction")


def add_paths(_data_dir: str = "") -> None:
    """Kept for the scripts' call sites; the package source is added to sys.path on import."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_zones(path: Path) -> dict:
    """LADDMS zone polygons per intersection: {install_id: [(zone word, polygon), ...]}."""
    from shapely.geometry import Polygon
    with open(path, "rb") as f:
        raw = pickle.load(f)
    zones: dict = {}
    for v in raw.values():
        zones.setdefault(v["install_id"], []).append(
            (ZONE_WORDS.get(v["zone_type"], v["zone_type"]), Polygon(v["geom"].exterior.coords)))
    return zones


def load_bench(name: str, _data_dir: str = "") -> list:
    """Benchmark entries (intents, gold programs, labels) of one corpus."""
    return json.load(open(PKG / "benchmark" / f"{name}.json"))


def load_corpus(name: str, data_dir: str):
    """Return (scenes, benchmark, zones) for one corpus, scenes with the conventions of
    intent2query.data.corpus applied."""
    from intent2query.data.corpus import load_corpus as _load
    scenes, _ = _load(data_dir, name)
    zones = load_zones(Path(data_dir) / "location_zones.pkl") if name == "laddms" else {}
    return scenes, load_bench(name), zones


def agent_class(t) -> str:
    if t.sub_class == "pedestrian":
        return "Pedestrian"
    if t.agent_class == "cyclist" or t.sub_class == "bicycle":
        return "Cyclist"
    return "Vehicle"


# ---------------------------------------------------------------------------
# Per-scene precomputation (time-aligned)
# ---------------------------------------------------------------------------

@dataclass
class TrackInfo:
    aid: str
    cls: str
    t: np.ndarray            # seconds from scene start, native samples
    speed: Optional[np.ndarray]
    accel: Optional[np.ndarray]
    dhead: float             # net heading change, degrees (compass: + = clockwise = right)
    has_heading: bool
    zone_intervals: list     # [(zone word, t_in, t_out), ...] scene-relative


@dataclass
class PairInfo:
    i: int
    j: int
    dmin: float
    dmax: float
    dmean: float
    t_closest: float
    frac_closing: float
    max_closing: float
    min_ttc: float           # min over steps of dist/closing (closing > 0.1 m/s), inf if none


@dataclass
class SceneInfo:
    sid: str
    duration: float
    tracks: list
    pairs: list              # all pairs with >= 2 overlapping grid samples


def _secs(ts, t0) -> np.ndarray:
    return np.array([(x - t0).total_seconds() for x in ts], dtype=float)


def _zone_intervals(track, t_rel, zone_list) -> list:
    if not zone_list or track.utm_x is None or track.utm_y is None:
        return []
    import shapely
    ux = np.asarray(track.utm_x, float)
    uy = np.asarray(track.utm_y, float)
    out = []
    for word in ZONE_ORDER:
        polys = [p for w, p in zone_list if w == word]
        if not polys:
            continue
        inside = np.zeros(len(ux), bool)
        for p in polys:
            inside |= shapely.contains_xy(p, ux, uy)
        if not inside.any():
            continue
        # maximal runs of True
        d = np.diff(np.concatenate([[0], inside.astype(int), [0]]))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0] - 1
        for s, e in zip(starts, ends):
            out.append((word, float(t_rel[s]), float(t_rel[e])))
    out.sort(key=lambda z: z[1])
    return out


def precompute_scene(scene, zones: dict) -> SceneInfo:
    tracks = scene.tracks
    t0 = min(t.timestamps[0] for t in tracks)
    zone_list = zones.get(scene.intersection_id, []) if zones else []
    infos = []
    t_end = 0.0
    for tr in tracks:
        t_rel = _secs(tr.timestamps, t0)
        t_end = max(t_end, float(t_rel[-1]))
        has_h = tr.heading_deg is not None and len(tr.heading_deg) >= 2
        dh = 0.0
        if has_h:
            un = np.degrees(np.unwrap(np.radians(np.asarray(tr.heading_deg, float))))
            dh = float(un[-1] - un[0])
        infos.append(TrackInfo(
            aid=str(tr.agent_id), cls=agent_class(tr), t=t_rel,
            speed=None if tr.speed is None else np.asarray(tr.speed, float),
            accel=None if tr.accel is None else np.asarray(tr.accel, float),
            dhead=dh, has_heading=has_h,
            zone_intervals=_zone_intervals(tr, t_rel, zone_list)))
    # positions on a common 10 Hz grid, NaN outside each track's span
    G = int(math.floor(t_end / DT + 1e-9)) + 1
    grid = np.arange(G) * DT
    P = np.full((len(tracks), G, 2), np.nan)
    for k, (tr, ti) in enumerate(zip(tracks, infos)):
        tt = ti.t
        if len(tt) < 2:
            continue
        order = np.argsort(tt, kind="stable")
        tt = tt[order]
        keep = np.concatenate([[True], np.diff(tt) > 0])
        tt = tt[keep]
        x = np.asarray(tr.x, float)[order][keep]
        y = np.asarray(tr.y, float)[order][keep]
        m = (grid >= tt[0] - 1e-9) & (grid <= tt[-1] + 1e-9)
        P[k, m, 0] = np.interp(grid[m], tt, x)
        P[k, m, 1] = np.interp(grid[m], tt, y)
    pairs = []
    n = len(tracks)
    for i in range(n - 1):
        D = np.sqrt(((P[i + 1:] - P[i][None]) ** 2).sum(-1))  # (n-i-1, G)
        for jj in range(D.shape[0]):
            d = D[jj]
            ok = ~np.isnan(d)
            if ok.sum() < 2:
                continue
            idx = np.where(ok)[0]
            dv = d[idx]
            k_min = int(np.argmin(dv))
            # consecutive valid steps only
            cons = np.diff(idx) == 1
            closing = (-(np.diff(dv)) / DT)[cons]
            frac = float((closing > 0).mean()) if closing.size else 0.0
            maxc = float(closing.max()) if closing.size else 0.0
            ttc = np.inf
            if closing.size:
                dprev = dv[:-1][cons]
                pos = closing > 0.1
                if pos.any():
                    ttc = float((dprev[pos] / closing[pos]).min())
            pairs.append(PairInfo(i=i, j=i + 1 + jj, dmin=float(dv[k_min]), dmax=float(dv.max()),
                                  dmean=float(dv.mean()), t_closest=float(grid[idx[k_min]]),
                                  frac_closing=frac, max_closing=max(0.0, maxc), min_ttc=ttc))
    return SceneInfo(sid=scene.scene_id, duration=float(scene.duration_s), tracks=infos, pairs=pairs)


def precompute_corpus(scenes, zones) -> list:
    return [precompute_scene(s, zones) for s in scenes]


# ---------------------------------------------------------------------------
# Feature vector (26-d) and STL signals, time-aligned
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "num_agents", "duration_s", "num_vehicles", "num_pedestrians", "num_cyclists",
    "max_speed", "mean_speed", "min_accel", "max_accel", "accel_range",
    "max_heading_change", "min_pairwise_dist", "mean_pairwise_dist", "ttc_proxy",
    "any_stop", "any_hard_brake", "any_turn", "frac_stopped", "frac_moving",
    "speed_var", "max_closing_speed", "ped_near_vehicle", "num_pairs", "density",
    "max_speed_change", "heading_change_var"]


def scene_features(si: SceneInfo) -> np.ndarray:
    f = np.zeros(26)
    tr = si.tracks
    f[0] = len(tr)
    f[1] = si.duration
    f[2] = sum(t.cls == "Vehicle" for t in tr)
    f[3] = sum(t.cls == "Pedestrian" for t in tr)
    f[4] = sum(t.cls == "Cyclist" for t in tr)
    sp = np.concatenate([t.speed for t in tr if t.speed is not None and len(t.speed)]) if any(
        t.speed is not None and len(t.speed) for t in tr) else np.zeros(1)
    ac = np.concatenate([t.accel for t in tr if t.accel is not None and len(t.accel)]) if any(
        t.accel is not None and len(t.accel) for t in tr) else np.zeros(1)
    hc = [abs(t.dhead) for t in tr if t.has_heading]
    f[5], f[6] = sp.max(), sp.mean()
    f[7], f[8] = ac.min(), ac.max()
    f[9] = f[8] - f[7]
    f[10] = max(hc) if hc else 0.0
    stopped = sum(1 for t in tr if t.speed is not None and len(t.speed) and t.speed.min() <= 0.5)
    moving = sum(1 for t in tr if t.speed is not None and len(t.speed) and t.speed.max() >= 1.0)
    f[14] = float(stopped > 0)
    f[15] = float(f[7] <= -2.5)
    f[16] = float(f[10] > 25)
    f[17] = stopped / max(len(tr), 1)
    f[18] = moving / max(len(tr), 1)
    f[19] = sp.var() if sp.size > 1 else 0.0
    f[23] = len(tr) / max(si.duration, 0.1)
    f[24] = max((abs(t.speed[-1] - t.speed[0]) for t in tr if t.speed is not None and len(t.speed) >= 2),
                default=0.0)
    f[25] = float(np.var(hc)) if len(hc) > 1 else 0.0
    if si.pairs:
        dmin = min(p.dmin for p in si.pairs)
        f[11] = dmin
        f[12] = float(np.mean([p.dmean for p in si.pairs]))
        f[20] = max(p.max_closing for p in si.pairs)
        f[13] = dmin / max(f[20], 0.01)
        f[21] = float(any(p.dmin < 5.0 and {tr[p.i].cls, tr[p.j].cls} == {"Vehicle", "Pedestrian"}
                          for p in si.pairs))
    else:
        f[11] = f[12] = 100.0
        f[13] = 100.0 / 0.01
    f[22] = len(tr) * (len(tr) - 1) / 2
    return f


def stl_signals(si: SceneInfo) -> dict:
    tr = si.tracks
    mins = [t.speed.min() for t in tr if t.speed is not None and len(t.speed)]
    maxs = [t.speed.max() for t in tr if t.speed is not None and len(t.speed)]
    vmins = [t.speed.min() for t in tr if t.cls == "Vehicle" and t.speed is not None and len(t.speed)]
    amin = [t.accel.min() for t in tr if t.accel is not None and len(t.accel)]
    amax = [t.accel.max() for t in tr if t.accel is not None and len(t.accel)]
    hc = [abs(t.dhead) for t in tr if t.has_heading]
    pv = [p.dmin for p in si.pairs if {tr[p.i].cls, tr[p.j].cls} == {"Vehicle", "Pedestrian"}]
    return {
        "min_speed_any": float(min(mins)) if mins else 0.0,
        "max_speed_any": float(max(maxs)) if maxs else 0.0,
        "min_speed_vehicle": float(min(vmins)) if vmins else 0.0,
        "min_accel_any": float(min(amin)) if amin else 0.0,
        "max_accel_any": float(max(amax)) if amax else 0.0,
        "max_heading_change": float(max(hc)) if hc else 0.0,
        "min_pairwise_dist": min((p.dmin for p in si.pairs), default=100.0),
        "min_ped_veh_dist": float(min(pv)) if pv else 100.0,
        "max_closing_speed": max((p.max_closing for p in si.pairs), default=0.0),
        "max_speed_change": max((abs(t.speed[-1] - t.speed[0]) for t in tr
                                 if t.speed is not None and len(t.speed) >= 2), default=0.0),
        "num_agents": float(len(tr)),
        "num_pedestrians": float(sum(t.cls == "Pedestrian" for t in tr)),
    }


# ---------------------------------------------------------------------------
# Full caption: pairs first, all agents, turns, zone intervals
# ---------------------------------------------------------------------------

def _f(x: float) -> str:
    return f"{x:.1f}"


def _plural(n: int, w: str) -> str:
    return f"{n} {w}" + ("" if n == 1 else "s")


def caption_v2(si: SceneInfo, n_pairs: int = 10) -> str:
    tr = si.tracks
    cnt = {c: sum(t.cls == c for t in tr) for c in ("Vehicle", "Pedestrian", "Cyclist")}
    parts = [_plural(cnt["Vehicle"], "vehicle"), _plural(cnt["Pedestrian"], "pedestrian"),
             _plural(cnt["Cyclist"], "cyclist")]
    lines = [f"Scene with {', '.join(parts)}; duration {_f(si.duration)} s."]
    if si.pairs:
        lines.append("Closest pairs:")
        for p in sorted(si.pairs, key=lambda q: (q.dmin, q.i, q.j))[:n_pairs]:
            a, b = tr[p.i], tr[p.j]
            s = [f"{a.cls} {a.aid} and {b.cls} {b.aid}: distance {_f(p.dmin)}-{_f(p.dmax)} m"]
            if p.frac_closing > 0.7:
                s.append("approaching throughout")
            elif p.frac_closing < 0.3:
                s.append("diverging throughout")
            s.append(f"closest at t={_f(p.t_closest)} s")
            if p.dmin < 3.0:
                s.append("very close encounter (under 3 m)")
            elif p.dmin < 5.0:
                s.append("close encounter (under 5 m)")
            if p.max_closing > 1.0:
                s.append(f"max closing speed {_f(p.max_closing)} m/s")
            if p.min_ttc < 5.0:
                s.append(f"min time-to-collision {_f(p.min_ttc)} s")
            lines.append("- " + "; ".join(s) + ".")
    lines.append("Agents:")
    for t in tr:
        s = [f"{t.cls} {t.aid}"]
        if t.speed is not None and len(t.speed):
            s.append(f"speed {_f(t.speed.min())}-{_f(t.speed.max())} m/s")
            if t.speed.min() < 0.5:
                s.append("stops")
            if len(t.speed) >= 2 and abs(t.speed[-1] - t.speed[0]) > 2.0:
                verb = "accelerates" if t.speed[-1] > t.speed[0] else "decelerates"
                s.append(f"{verb} from {_f(t.speed[0])} to {_f(t.speed[-1])} m/s")
        if t.accel is not None and len(t.accel):
            s.append(f"acceleration {_f(t.accel.min())} to {_f(t.accel.max())} m/s^2")
            if t.accel.min() < -2.5:
                s.append("hard braking")
            if t.accel.max() > 2.5:
                s.append("strong acceleration")
        if t.has_heading:
            if t.dhead <= -15:
                s.append(f"turns left about {abs(t.dhead):.0f} degrees")
            elif t.dhead >= 15:
                s.append(f"turns right about {abs(t.dhead):.0f} degrees")
            elif abs(t.dhead) < 5:
                s.append("travels straight")
        if t.speed is not None and len(t.speed) >= 10:
            n = len(t.speed)
            w = max(n // 5, 5)
            for st in range(0, n - w, w):
                en = min(st + w, n - 1)
                dv = t.speed[en] - t.speed[st]
                if abs(dv) > 3.0:
                    verb = "accelerates" if dv > 0 else "decelerates"
                    s.append(f"{verb} from {_f(t.speed[st])} to {_f(t.speed[en])} m/s "
                             f"between t={_f(t.t[st])} s and t={_f(t.t[en])} s")
        for word, a, b in t.zone_intervals[:6]:
            s.append(f"in {word} from t={_f(a)} s to t={_f(b)} s")
        lines.append("- " + "; ".join(s) + ".")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------

def dsl_signature(gold: dict) -> str:
    atoms = set()

    def walk(n):
        if isinstance(n, dict):
            k = n.get("kind", "")
            if k == "EventAtom":
                atoms.add("E:" + n["name"])
            elif k in ("MapAtom", "RelationalAtom"):
                atoms.add(k[0] + ":" + n["predicate"])
            elif k == "NumericAtom":
                atoms.add("N:" + n["signal"] + n.get("op", ""))
            elif k in ("Until", "Always", "Not"):
                atoms.add("T:" + k)
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)

    walk(gold.get("body", {}))
    types = sorted(b.get("type", "") for b in gold.get("bindings", []))
    return json.dumps([sorted(atoms), types])


def make_folds(bench_laddms: list, seed: int = 42) -> dict:
    """2 folds over the LADDMS intents, stratified by difficulty, grouped by DSL signature."""
    from sklearn.model_selection import StratifiedGroupKFold
    ids = [b["query_id"] for b in bench_laddms]
    y = [b["difficulty"] for b in bench_laddms]
    g = [dsl_signature(b["gold_dsl"]) for b in bench_laddms]
    skf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    fold = {}
    for k, (_, test_idx) in enumerate(skf.split(np.zeros(len(ids)), y, g)):
        for i in test_idx:
            fold[ids[i]] = k
    return fold


# ---------------------------------------------------------------------------
# Metrics and cutoffs
# ---------------------------------------------------------------------------

def prf(ret: set, pos: set):
    tp = len(ret & pos)
    p = tp / len(ret) if ret else 0.0
    r = tp / len(pos) if pos else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def ranking_metrics(scores: np.ndarray, posmask: np.ndarray, k: int = 10):
    """nDCG@k and P@5 from scores (NaN = excluded scene)."""
    ok = ~np.isnan(scores)
    s = scores[ok]
    y = posmask[ok]
    if s.size == 0 or y.sum() == 0:
        return 0.0, 0.0
    order = np.argsort(-s, kind="stable")
    yk = y[order][:k]
    dcg = float((yk / np.log2(np.arange(2, len(yk) + 2))).sum())
    ideal = min(k, int(y.sum()))
    idcg = float((1.0 / np.log2(np.arange(2, ideal + 2))).sum())
    p5 = float(y[order][:5].mean()) if s.size >= 5 else float(y[order].mean())
    return (dcg / idcg if idcg > 0 else 0.0), p5


def f1_at(scores: np.ndarray, posmask: np.ndarray, thr: float):
    ok = ~np.isnan(scores)
    ret = ok & (scores >= thr)
    tp = int((ret & posmask).sum())
    nret = int(ret.sum())
    npos = int((posmask & ok).sum())
    p = tp / nret if nret else 0.0
    r = tp / npos if npos else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f, nret


def choose_threshold(items: list) -> float:
    """items: list of (scores, posmask). Global threshold maximizing macro-F1 over items,
    swept over 50 percentiles (1st-99th) of the pooled finite scores."""
    allv = np.concatenate([s[~np.isnan(s)] for s, _ in items])
    cands = np.unique(np.percentile(allv, np.linspace(1, 99, 50)))
    best_t, best_f = float(cands[0]), -1.0
    for t in cands:
        f = np.mean([f1_at(s, m, t)[2] for s, m in items])
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t


def paired_bootstrap(a, b, B: int = 10000, seed: int = 42):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def subset_ids(_data_dir: str = "") -> list:
    """The 100 LADDMS intents (seeded, stratified by difficulty) on which the costly LADDMS runs
    (LLM judges, bge-reranker-v2-m3) are evaluated."""
    return json.load(open(PKG / "benchmark" / "subset_100.json"))["query_ids"]


EXPERT30 = [f"Q{i:02d}" for i in range(1, 31)]  # the 30 hand-written intents, written before Q031-Q300


def parse_qids(spec: str) -> list:
    """'expert30', a comma-separated list ('Q01,Q07'), or two-digit ranges ('Q01-Q30') -> query ids.
    LADDMS ids are Q01-Q30 (two digits, hand-written) and Q031-Q300 (three digits)."""
    out = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        if part == "expert30":
            out += EXPERT30
        elif "-" in part:
            lo, hi = part.split("-")
            w = len(lo) - 1
            out += [f"Q{i:0{w}d}" for i in range(int(lo[1:]), int(hi[1:]) + 1)]
        else:
            out.append(part)
    return list(dict.fromkeys(out))


def folds() -> dict:
    """The two intent folds used for cutoffs and fine-tuning (see make_folds)."""
    return json.load(open(PKG / "benchmark" / "folds.json"))


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
