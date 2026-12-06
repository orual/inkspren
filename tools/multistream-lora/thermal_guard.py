"""Automatic thermal babysitter for the RX 6900 XT (`card1` / `cuda:0`).

Reads Linux `hwmon` edge, junction (hotspot), and memory temperature sensors
directly from `/sys/class/drm/card1/device/hwmon/hwmon*/temp*_{label,input}`.

Behavior:
  - Soft cooldown: when junction >= `pause_junction` (default 92°C) or
    edge >= `pause_edge` (default 82°C), synchronizes the GPU and pauses in
    2-second intervals until junction <= `resume_junction` (default 82°C).
  - Hard abort: if junction >= `abort_junction` (default 100°C) or
    edge >= `abort_edge` (default 90°C), raises `ThermalAbortError` so the
    caller can checkpoint and exit cleanly.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable


class ThermalAbortError(RuntimeError):
    """Raised when GPU temperature crosses the hard safety ceiling."""


def find_hwmon_dir(card: str = "card1") -> Path | None:
    base = Path(f"/sys/class/drm/{card}/device/hwmon")
    if not base.exists():
        return None
    dirs = sorted(base.glob("hwmon*"))
    return dirs[0] if dirs else None


def read_gpu_temps(hwmon_dir: Path | None) -> dict[str, float]:
    if hwmon_dir is None:
        return {}
    temps: dict[str, float] = {}
    for lbl_path in sorted(hwmon_dir.glob("temp*_label")):
        stem = lbl_path.name.replace("_label", "")
        inp_path = hwmon_dir / f"{stem}_input"
        if not inp_path.exists():
            continue
        try:
            label = lbl_path.read_text().strip().lower()
            millic = int(inp_path.read_text().strip())
            temps[label] = millic / 1000.0
        except OSError:
            continue
    return temps


def format_temps(temps: dict[str, float]) -> str:
    if not temps:
        return "temp=n/a"
    parts = []
    for k in ("edge", "junction", "mem"):
        if k in temps:
            parts.append(f"{k}={temps[k]:.0f}C")
    return " ".join(parts)


class ThermalGuard:
    def __init__(
        self,
        card: str = "card1",
        *,
        pause_junction: float = 92.0,
        resume_junction: float = 82.0,
        abort_junction: float = 100.0,
        pause_edge: float = 82.0,
        resume_edge: float = 74.0,
        abort_edge: float = 90.0,
        check_interval_steps: int = 8,
        min_cooldown_s: float = 0.0,
        log_every: int = 1,
    ) -> None:
        self.hwmon = find_hwmon_dir(card)
        self.pause_junction = pause_junction
        self.resume_junction = resume_junction
        self.abort_junction = abort_junction
        self.pause_edge = pause_edge
        self.resume_edge = resume_edge
        self.abort_edge = abort_edge
        self.check_interval_steps = max(1, check_interval_steps)
        self.min_cooldown_s = max(0.0, min_cooldown_s)
        self.log_every = max(1, log_every)
        self._step = 0
        self.cooldown_events = 0
        self.max_junction_seen = 0.0
        self.max_edge_seen = 0.0

    def temps(self) -> dict[str, float]:
        t = read_gpu_temps(self.hwmon)
        if "junction" in t:
            self.max_junction_seen = max(self.max_junction_seen, t["junction"])
        if "edge" in t:
            self.max_edge_seen = max(self.max_edge_seen, t["edge"])
        return t

    def status_str(self) -> str:
        return format_temps(self.temps())

    def check(self, sync_fn: Callable[[], None] | None = None, *, force: bool = False) -> dict[str, float]:
        self._step += 1
        if not force and (self._step % self.check_interval_steps != 0):
            return {}
        t = self.temps()
        if not t:
            return t
        junc = t.get("junction", 0.0)
        edge = t.get("edge", 0.0)
        if junc >= self.abort_junction or edge >= self.abort_edge:
            if sync_fn is not None:
                sync_fn()
            raise ThermalAbortError(
                f"GPU thermal abort triggered ({format_temps(t)}); limits: "
                f"junction<{self.abort_junction}C, edge<{self.abort_edge}C"
            )
        if junc >= self.pause_junction or edge >= self.pause_edge:
            self.cooldown_events += 1
            if sync_fn is not None:
                sync_fn()
            should_log = (self.cooldown_events == 1) or (self.cooldown_events % self.log_every == 0)
            if should_log:
                print(
                    f"[thermal] PAUSING #{self.cooldown_events} for cooldown ({format_temps(t)}) -> waiting for "
                    f"junction<={self.resume_junction:.0f}C & edge<={self.resume_edge:.0f}C",
                    flush=True,
                )
            t_pause = time.monotonic()
            while True:
                time.sleep(2.0)
                t = self.temps()
                junc = t.get("junction", 0.0)
                edge = t.get("edge", 0.0)
                if junc >= self.abort_junction or edge >= self.abort_edge:
                    raise ThermalAbortError(f"GPU thermal abort during cooldown ({format_temps(t)})")
                if (
                    junc <= self.resume_junction
                    and edge <= self.resume_edge
                    and (time.monotonic() - t_pause) >= self.min_cooldown_s
                ):
                    if should_log:
                        print(f"[thermal] RESUMING #{self.cooldown_events} ({format_temps(t)})", flush=True)
                    break
        return t
