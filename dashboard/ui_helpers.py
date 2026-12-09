"""UI-only formatting and synthetic dashboard simulation helpers.

The real telemetry provider should not own demo state.  This module keeps the
optional simulator state in one place and exposes small, side-effect-free-ish
operations that the data-provider facade can call when a simulation is active.
"""

from __future__ import annotations

import html
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SimulationFeed:
    """Stateful synthetic telemetry feed used only by the dashboard demo mode."""

    state_path: str
    state_hash: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    last_live_cpu: float = 20.0

    def get_active(self) -> dict[str, Any] | None:
        if not os.path.exists(self.state_path):
            return None
        try:
            with open(self.state_path, encoding="utf-8") as state_file:
                data = json.load(state_file)
            return data if data.get("active", False) else None
        except (OSError, TypeError, ValueError):
            return None

    @staticmethod
    def cache_key(simulation: dict[str, Any] | None) -> str:
        if not simulation:
            return ""
        try:
            return json.dumps(simulation, sort_keys=True)
        except (TypeError, ValueError):
            return str(simulation)

    @staticmethod
    def _tick(workload, base_cpu, base_ram, base_read, base_write, timestamp):
        workload = str(workload).lower()
        if "browse" in workload:
            cpu = base_cpu + math.sin(timestamp * 0.9) * 2.0 + random.gauss(0, 0.7)
            cpu += random.choices([0.0, random.uniform(3.0, 5.5)], weights=[0.82, 0.18])[0]
            ram = base_ram + math.sin(timestamp * 0.05) * 0.8 + random.gauss(0, 0.2)
            disk_read = base_read + random.choices([0.0, random.uniform(0.5, 2.5)], weights=[0.85, 0.15])[0]
            disk_write = base_write + random.choices([0.0, random.uniform(0.2, 1.2)], weights=[0.9, 0.1])[0]
            cpu, ram = max(2.0, min(20.0, cpu)), max(15.0, min(36.0, ram))
        elif "video" in workload:
            cpu = base_cpu + math.sin(timestamp * 1.5) * 1.1 + random.gauss(0, 0.35)
            ram = base_ram + math.sin(timestamp * 0.02) * 0.4 + random.gauss(0, 0.1)
            disk_read = base_read + random.gauss(0, 0.04)
            disk_write = base_write + random.gauss(0, 0.08)
            cpu, ram = max(6.0, min(25.0, cpu)), max(15.0, min(32.0, ram))
        elif "idle" in workload:
            cpu = max(0.2, min(5.0, base_cpu + random.gauss(0, 0.2)))
            ram = max(10.5, min(17.0, base_ram + random.gauss(0, 0.08)))
            disk_read = 0.0
            disk_write = random.choices([0.0, 0.1], weights=[0.95, 0.05])[0]
        else:
            cpu = base_cpu + math.sin(timestamp * 0.4) * 2.5 + random.gauss(0, 0.8)
            cpu += random.choices([0.0, random.uniform(4.0, 8.5)], weights=[0.86, 0.14])[0]
            ram = base_ram + math.sin(timestamp * 0.08) * 1.2 + random.gauss(0, 0.3)
            disk_read = base_read + random.choices([0.0, random.uniform(1.0, 3.5)], weights=[0.85, 0.15])[0]
            disk_write = base_write + random.choices([0.0, random.uniform(2.0, 5.5)], weights=[0.85, 0.15])[0]
            cpu, ram = max(7.0, min(65.0, cpu)), max(15.0, min(48.0, ram))
        return tuple(round(max(0.0, value), 1) for value in (cpu, ram, disk_read, disk_write))

    def live_metrics(self, simulation: dict[str, Any], total_memory_bytes: int, now: float) -> dict[str, Any]:
        workload = simulation.get("workload", "CODING")
        base_cpu = float(simulation.get("cpu_pct", 20.0))
        base_ram = float(simulation.get("memory_pct", 30.0))
        base_net_in = float(simulation.get("net_in_mb", 0.05))
        base_net_out = float(simulation.get("net_out_mb", 0.05))
        base_read = float(simulation.get("disk_read_mb", 0.2))
        base_write = float(simulation.get("disk_write_mb", 0.5))
        current_hash = f"{workload}_{base_cpu}_{base_ram}_{base_net_in}"

        if self.state_hash != current_hash:
            self.state_hash = current_hash
            self.history = []
            for offset in range(60, 0, -1):
                past = now - offset
                cpu, ram, read, write = self._tick(workload, base_cpu, base_ram, base_read, base_write, past)
                self.history.append(self._history_row(past, cpu, ram, read, write))

        cpu, ram, read, write = self._tick(workload, base_cpu, base_ram, base_read, base_write, now)
        self.last_live_cpu = cpu
        workload_lower = str(workload).lower()
        if "browse" in workload_lower:
            burst = random.choices([1.0, random.uniform(2.5, 6.0)], weights=[0.75, 0.25])[0]
            net_in = max(0.01, round(base_net_in * burst + random.gauss(0, 0.005), 3))
            net_out = max(0.002, round(base_net_out * burst * 0.3 + random.gauss(0, 0.002), 3))
        elif "video" in workload_lower:
            flutter = 1.0 + math.sin(now * 2.0) * 0.08 + random.gauss(0, 0.03)
            net_in, net_out = max(0.02, round(base_net_in * flutter, 3)), max(0.02, round(base_net_out * flutter, 3))
        elif "idle" in workload_lower:
            net_in = max(0.0001, round(base_net_in + random.gauss(0, 0.0002), 4))
            net_out = max(0.0001, round(base_net_out + random.gauss(0, 0.0002), 4))
        else:
            burst = random.choices([1.0, random.uniform(1.8, 3.5)], weights=[0.88, 0.12])[0]
            net_in, net_out = max(0.001, round(base_net_in * burst, 3)), max(0.001, round(base_net_out * burst, 3))

        self.history.append(self._history_row(now, cpu, ram, read, write))
        self.history = self.history[-120:]
        total_gb = round(total_memory_bytes / (1024**3), 1)
        load1 = round(cpu / 10.0, 2)
        return {
            "timestamp": time.strftime("%H:%M:%S", time.localtime(now)),
            "cpu_pct": cpu,
            "memory_pct": ram,
            "memory_used_gb": round(total_gb * ram / 100.0, 2),
            "memory_total_gb": total_gb,
            "load_avg1": load1,
            "load_avg5": round(load1 * 0.95, 2),
            "load_avg15": round(load1 * 0.90, 2),
            "disk_read_mb": read,
            "disk_write_mb": write,
            "net_in_mb": net_in,
            "net_out_mb": net_out,
            "total_procs": 420 + random.randint(-3, 3),
            "running_procs": len(simulation.get("processes", [])) or 4,
            "net_interface": "eth0 (simulated stream)",
        }

    @staticmethod
    def _history_row(timestamp, cpu, ram, disk_read, disk_write):
        return {
            "timestamp": time.strftime("%H:%M:%S", time.localtime(timestamp)),
            "cpu": cpu,
            "ram": ram,
            "disk_read": disk_read,
            "disk_write": disk_write,
        }

    def process_rows(self, simulation: dict[str, Any], limit: int) -> list[dict[str, Any]]:
        base_cpu = float(simulation.get("cpu_pct", 25.0))
        ratio = self.last_live_cpu / base_cpu if base_cpu > 0 else 1.0
        rows = []
        for process in simulation.get("processes", []):
            row = dict(process)
            row["cpu"] = round(max(0.1, float(process["cpu"]) * ratio + random.gauss(0, 0.2)), 1)
            rows.append(row)
        return sorted(rows, key=lambda row: row["cpu"], reverse=True)[:limit]

    def focusos_state(self, simulation: dict[str, Any]) -> dict[str, Any]:
        cpu = float(self.last_live_cpu or simulation.get("cpu_pct") or simulation.get("cpu") or 25.0)
        ram = float(simulation.get("memory_pct") or simulation.get("ram") or 30.0)
        workload = str(simulation.get("workload", "CODING")).upper()
        top_process = simulation.get("top_process")
        if not top_process or top_process == "system":
            top_process = next(((key, value) for key, value in {
                "COD": "code", "BROW": "chrome", "VIDEO": "zoom", "COMPIL": "gcc"
            }.items() if key in workload), (None, "systemd"))[1]
        intensity = str(simulation.get("intensity", "Medium")).lower()
        cpu_attr, ram_attr = (0.88, 0.82) if "heavy" in intensity else ((0.62, 0.58) if "light" in intensity else (0.78, 0.72))
        evidence = simulation.get("evidence") or [
            {"process": top_process, "signal": f"{top_process} active workload threads ({cpu:.1f}% CPU)"},
            {"signal": f"Calibrated synthetic simulation ({simulation.get('intensity', 'Medium')} {workload})"},
        ]
        confidence = float(simulation.get("confidence", 95.0))
        return {
            "workload": workload,
            "state": simulation.get("state", "CONFIRMED"),
            "cpu_attribution": float(simulation.get("cpu_attribution") or cpu_attr),
            "ram_attribution": float(simulation.get("ram_attribution") or ram_attr),
            "score": confidence / 100.0 if confidence > 1.0 else confidence,
            "system_cpu": cpu,
            "system_memory": ram * 240.0,
            "top_process": top_process,
            "evidence": evidence,
            "consecutive_cycles": int(simulation.get("consecutive_cycles", 10)),
        }

    def per_core_loads(self, simulation: dict[str, Any], total_cpus: int, p_cores: list[int]) -> list[float]:
        workload = str(simulation.get("workload", "CODING")).lower()
        cpu = self.last_live_cpu or float(simulation.get("cpu_pct", 20.0))
        loads = []
        for index in range(total_cpus):
            if "coding" in workload:
                load = cpu * random.uniform(1.1, 1.5) if index in p_cores else cpu * random.uniform(0.2, 0.5)
            elif "video" in workload:
                load = cpu * 2.0 if index in p_cores[:3] else cpu * 0.3
            elif "browse" in workload:
                load = cpu * 1.8 if index in p_cores[:2] else cpu * 0.4
            else:
                load = random.uniform(0.2, 2.0)
            loads.append(round(max(0.2, min(100.0, load + random.gauss(0, 0.4))), 1))
        return loads


def format_ai_response_to_html(markdown_text: str) -> str:
    """Render the small markdown subset used by the BlackBox terminal safely."""
    if not markdown_text:
        return "<p style='color:#64748b;'>No AI analysis available.</p>"
    text = re.sub(r"\*\*(.*?)\*\*", lambda match: f"<strong>{html.escape(match.group(1))}</strong>", markdown_text.strip())
    chunks, in_list, list_type = [], False, "ul"
    headings = (
        "Executive Summary", "Key Observations", "Root Cause & Mitigation", "Recommendations",
        "Issue Overview", "Key Findings", "System Analysis", "Event Chain Reconstructed",
        "Diagnostic Recommendation",
    )
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if in_list:
                chunks.append(f"</{list_type}>")
                in_list = False
            continue
        title = line.lstrip("#").strip() if line.startswith("###") else next(
            (heading for heading in headings if heading in line and (line.startswith(heading) or ":" in line or len(line) < 45)), ""
        )
        if title:
            if in_list:
                chunks.append(f"</{list_type}>")
                in_list = False
            title = re.sub(r"^(⚡|🔍|🎯|💡|⚠️|📌|\*|:)*\s*", "", title).strip()
            chunks.append("<h4 style='color:#00f5c4; font-size:13px; font-weight:800; font-family:&quot;JetBrains Mono&quot;, monospace; text-transform:uppercase; letter-spacing:1px; margin-top:14px; margin-bottom:6px; border-bottom:1px solid rgba(0, 245, 196, 0.15); padding-bottom:4px;'>" + html.escape(title) + "</h4>")
            continue
        ordered = re.match(r"^\d+\.\s", line)
        if line.startswith(("- ", "* ")) or ordered:
            desired_type = "ol" if ordered else "ul"
            if in_list and list_type != desired_type:
                chunks.append(f"</{list_type}>")
                in_list = False
            if not in_list:
                list_type = desired_type
                chunks.append(f"<{list_type} style='margin:4px 0 10px 0; padding-left:18px;'>")
                in_list = True
            content = re.sub(r"^(?:[-*]|\d+\.)\s*", "", line)
            chunks.append(f"<li style='margin-bottom:4px; color:#e2e8f0;'>{content}</li>")
        else:
            if in_list:
                chunks.append(f"</{list_type}>")
                in_list = False
            line = re.sub(r"^(⚡|🔍|🎯|💡|⚠️|📌)\s*", "", line)
            if line:
                chunks.append(f"<p style='margin-bottom:8px; line-height:1.6;'>{line}</p>")
    if in_list:
        chunks.append(f"</{list_type}>")
    return "".join(chunks)
