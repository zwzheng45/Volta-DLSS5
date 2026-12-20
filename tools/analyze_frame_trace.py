"""Compare the Present and End probes of a Volta frame trace, without reading game images.

    python tools/analyze_frame_trace.py path/to/dump
    python tools/analyze_frame_trace.py path/to/dump --start 2800 --end 4900 --position 2 --csv

Present supplies this frame's settings. The overlay can change them before End, which
supplies the processing status. Probe readback is asynchronous, so join by ID only.
The two scene tiles and UI strip report differences in 0..255 luma codes, not nits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import median
import sys


POSITIONS = ("before-fx", "after-fx", "marker", "pre-upscale", "post-upscale", "auto")
SETTINGS = "chain position route enabled view width height format space temporal fixed show_stats".split()
PROBES = ("ui_change", "ui_lag2", "scene_change", "scene_lag2")
Row = dict[str, str]


def read_pairs(path: Path, key: str, tags: tuple[str, str], required: str,
               first: int, last: int) -> dict[int, tuple[Row, Row]]:
    """Accept each phase exactly once. Do not pair a truncated or duplicate sample."""
    pairs: dict[int, dict[str, Row]] = defaultdict(dict)
    bad = set()
    panels = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = {"id", key, *required.split()} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing fields {sorted(missing)}")
        for row in reader:
            if not (row["id"] or "").isdigit():
                continue
            i = int(row["id"])
            if not first <= i <= last:
                continue
            phase = row[key]
            if phase == "panel" and key == "event" and row.get("flags"):
                panels[i] = row["flags"]
            if phase not in tags:
                continue
            if phase in pairs[i] or None in row or None in row.values():
                bad.add(i)
                continue
            try:
                if key == "phase":
                    if not all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in PROBES):
                        bad.add(i)
                else:
                    for k in ("ticks", "position", "processed", "input", "backend", "stage", "paused", "reset"):
                        int(row[k])
            except ValueError:
                bad.add(i)
                continue
            pairs[i][phase] = row
    result = {i: (p[tags[0]], p[tags[1]]) for i, p in pairs.items() if i not in bad and len(p) == 2}
    for i in panels.keys() & result.keys():
        result[i][0]["panel_flags"] = panels[i]
    return result


@dataclass
class Frame:
    id: int
    start: Row
    end: Row
    pixels: tuple[Row, Row]

    @property
    def processed(self) -> bool:
        # A paused frame retains the previous bridge's reset flag and counter.
        return self.end["paused"] == "0" and self.end["processed"] != self.start["processed"]

    @property
    def active(self) -> str:
        if "active_route" in self.end:
            return self.end["active_route"]
        # Older builds logged the incoming dispatch even if it was invalid. In
        # those builds only stages 3/4 ran on a scene, all other work used Present.
        if not self.processed:
            return "0"
        return self.end["input"] if self.end["stage"] in ("3", "4") else "4"


def split(frames: list[Frame], max_ticks: float) -> list[list[Frame]]:
    groups: list[list[Frame]] = []
    for f in frames:
        prev = groups[-1][-1] if groups else None
        if (not prev or f.id != prev.id + 1
                or not 0 < int(f.start["ticks"]) - int(prev.start["ticks"]) <= max_ticks
                or ("panel_flags" in f.start) != ("panel_flags" in prev.start)
                or any(f.start.get(k) != prev.start.get(k) for k in SETTINGS)):
            groups.append([])
        groups[-1].append(f)
    return groups


def counts(values) -> str:
    return " ".join(f"{v}={n}" for v, n in sorted(Counter(values).items()))


def summarize(kind: str, groups: list[list[Frame]]) -> dict:
    frames = [f for g in groups for f in g]
    # Each difference comes from the probe's previous one or two reads. Keep
    # the same complete triples for both medians, including in position totals.
    triples = [f for g in groups for f in g[2:]]
    edges = [(a, b) for g in groups for a, b in zip(g, g[1:])]
    first = frames[0]
    result = dict(group=kind, position=first.start["position"], first=first.id, last=frames[-1].id,
                  segments=len(groups), frames=len(frames), processed=sum(f.processed for f in frames),
                  resets=sum(f.processed and f.end["reset"] == "1" for f in frames),
                  paused=sum(f.end["paused"] == "1" for f in frames),
                  raw=counts(f'{f.end["input"]}/{f.end["backend"]}/{f.end["reason"] or "-"}' for f in frames),
                  active=counts(f.active for f in frames), edges=len(edges),
                  raw_switches=sum(a.end["input"] != b.end["input"] for a, b in edges),
                  active_switches=sum(a.active != b.active for a, b in edges),
                  motion=sum(f.processed and f.end.get("motion") == "1" for f in frames),
                  applied=sum(f.end.get("applied") == "1" for f in frames),
                  panel_flags=counts(f.start["panel_flags"] for f in frames if "panel_flags" in f.start))
    if "reported_input" in first.end:
        result["reported"] = counts("/".join(f.end.get("reported_" + k) or "-" for k in ("input", "backend", "reason"))
                                    for f in frames)
        result["reported_switches"] = sum(a.end["reported_input"] != b.end["reported_input"] for a, b in edges)
    for field in ("history_input", "history_backend", "dispatch_flags"):
        if field in first.end:
            result[field] = counts(f.end[field] for f in frames)
    if "dispatch_flags" in first.end:
        # nr_scheduler.cpp snapshots the list at take(). Some recordings are
        # submitted later, so missing confirmation does not mean a failed FFX call.
        flags = [int(f.end["dispatch_flags"]) for f in frames if int(f.end["token"])]
        result["recordings"] = len(flags)
        result["not_submitted_at_present"] = sum(not (v & 1) for v in flags)
        result["other_queue"] = sum(bool(v & 2) for v in flags)
        result["snapshot_slots"] = sum(bool(v & 128) for v in flags)
        result["motion_copies"] = sum(bool(v & 256) for v in flags)
    result["triples"] = len(triples)
    for region in ("scene", "ui"):
        for phase, name in enumerate(("in", "out")):
            for field, lag in (("change", 1), ("lag2", 2)):
                key = f"{region}_{field}"
                value = median(float(f.pixels[phase][key]) for f in triples) if triples else None
                result[f"{region}_{name}_d{lag}"] = f"{value:.4f}" if value is not None else ""
    return result


def display(row: dict) -> None:
    pos = int(row["position"])
    label = POSITIONS[pos] if 0 <= pos < len(POSITIONS) else "unknown"
    print(f'{row["group"]} {row["first"]}-{row["last"]} pos={pos}/{label} n={row["frames"]} '
          f'processed={row["processed"]} resets={row["resets"]} paused={row["paused"]} '
          f'motion={row["motion"]} applied={row["applied"]}')
    print(f'  raw[{row["raw"]}] active[{row["active"]}] '
          f'switches(raw,active)={row["raw_switches"]},{row["active_switches"]} edges={row["edges"]}')
    fields = ("reported", "reported_switches", "history_input", "history_backend", "dispatch_flags", "panel_flags")
    extra = " ".join(f"{k}[{row[k]}]" for k in fields if k in row and row[k] != "")
    if extra:
        print("  " + extra)
    if "recordings" in row:
        print(f'  recordings={row["recordings"]} not_submitted_at_present={row["not_submitted_at_present"]} '
              f'other_queue={row["other_queue"]} snapshot_slots={row["snapshot_slots"]} '
              f'motion_copies={row["motion_copies"]}')
    probes = [f'{region} {phase}=' + "/".join(row[f"{region}_{phase}_d{lag}"] or "-" for lag in (1, 2))
              for region in ("scene", "ui") for phase in ("in", "out")]
    print(f'  n3={row["triples"]} ' + "  ".join(probes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump", type=Path, help="directory containing present.csv and pixels.csv")
    parser.add_argument("--start", type=int, default=1, help="first frame ID, inclusive")
    parser.add_argument("--end", type=int, default=sys.maxsize, help="last frame ID, inclusive")
    parser.add_argument("--position", type=int, choices=range(len(POSITIONS)))
    parser.add_argument("--panel", choices=("open", "closed"), help="select frames with or without a panel event")
    parser.add_argument("--group", choices=("segment", "position", "both"), default="both")
    parser.add_argument("--gap-ms", type=float, default=250, help="start a new segment after this Present gap (default 250)")
    parser.add_argument("--qpc-hz", type=float, default=10_000_000, help="capture PC's QPC frequency (default 10000000)")
    parser.add_argument("--csv", action="store_true", help="write machine-readable summaries to stdout")
    args = parser.parse_args()
    if not 1 <= args.start <= args.end or not args.qpc_hz > 0 or not args.gap_ms > 0:
        parser.error("expected positive frame IDs in increasing order, QPC frequency and gap")
    try:
        events = read_pairs(args.dump / "present.csv", "event", ("Present", "End"),
                            "ticks chain position input backend reason stage reset paused processed", args.start, args.end)
        pixels = read_pairs(args.dump / "pixels.csv", "phase", ("0", "1"), " ".join(PROBES), args.start, args.end)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    frames = [Frame(i, start, end, pixels[i]) for i, (start, end) in sorted(events.items())
              if i in pixels and start["chain"] == end["chain"] and int(start["ticks"]) <= int(end["ticks"])
              and (args.panel is None or ("panel_flags" in start) == (args.panel == "open"))
              and (args.position is None or int(start["position"]) == args.position)]
    if not frames:
        parser.error("no complete Present/End events with both pixel probes in this selection")
    segments = split(frames, args.qpc_hz * args.gap_ms / 1000)
    rows = []
    if args.group != "position":
        rows.extend(summarize("segment", [s]) for s in segments)
    if args.group != "segment":
        positions = defaultdict(list)
        for segment in segments:
            positions[segment[0].start["position"]].append(segment)
        rows.extend(summarize("position", positions[p]) for p in sorted(positions))
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        source = "logged" if "active_route" in frames[0].end else "inferred from stage and processing"
        print(f"{len(frames)} complete selected frames, {len(segments)} segments. Active route {source}.")
        print("raw/reported=input/backend/reason. Routes 0=none/paused 1=DLSS 2=FSR 3=XeSS 4=Present.")
        print("Medians d1/d2 vs one/two frames earlier. n3=complete triples. in=Present, out=End (includes UI).")
        for row in rows:
            display(row)


if __name__ == "__main__":
    main()
