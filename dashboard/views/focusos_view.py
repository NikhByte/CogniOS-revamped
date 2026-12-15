"""FocusOS dashboard view: CPU pressure state, stress episodes and throttle actions."""

import html
import time

import streamlit as st

import config
import dashboard.data_provider as dp

_STATE_COLORS = {"CALM": "#00f5c4", "STRESSED": "#f59e0b"}


def _current_cpu_psi() -> float | None:
    """Live ``some avg10`` of /proc/pressure/cpu, or None where PSI is unavailable."""
    try:
        with open("/proc/pressure/cpu", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("some"):
                    for part in line.split():
                        if part.startswith("avg10="):
                            return float(part.split("=", 1)[1])
    except (OSError, ValueError):
        pass
    return None


def _clock(ts) -> str:
    try:
        return time.strftime("%H:%M:%S", time.localtime(float(ts)))
    except (TypeError, ValueError, OverflowError):
        return "-"


def _rows(items: list[str]) -> str:
    return "".join(
        f'<div style="padding:8px 12px; border:1px solid #162030; border-radius:6px; margin-bottom:6px; '
        f'font-family:\'JetBrains Mono\'; font-size:12px; color:#cbd5e1;">{item}</div>'
        for item in items
    )


def _episode_line(ep: dict) -> str:
    def _usage(c: dict) -> str:
        parts = []
        if c.get("cpu_pct"):
            parts.append(f"{c.get('cpu_pct', 0):.0f}% CPU")
        if c.get("io_mb_s"):
            parts.append(f"{c.get('io_mb_s', 0):.0f} MB/s disk")
        if c.get("mem_mb"):
            parts.append(f"{c.get('mem_mb', 0):.0f} MB memory")
        return ", ".join(parts) or "-"

    culprits = ", ".join(
        f"{html.escape(str(c.get('cgroup', '?')).rsplit('/', 1)[-1])} ({_usage(c)})"
        for c in ep.get("culprits", [])
    ) or "no single culprit"
    end = _clock(ep["end_ts"]) if ep.get("end_ts") else "ongoing"
    return (
        f"{_clock(ep.get('start_ts'))} to {end} &middot; peak PSI {float(ep.get('peak_psi') or 0):.0f}% "
        f"&middot; {culprits}"
    )


def _action_line(act: dict) -> str:
    after = act.get("psi_after_30s")
    after_txt = f"{float(after):.0f}%" if after is not None else "pending"
    return (
        f"{_clock(act.get('timestamp'))} &middot; <b>{html.escape(str(act.get('action')))}</b> "
        f"{html.escape(str(act.get('unit')))} &middot; weight {act.get('weight_before')} to {act.get('weight_after')} "
        f"&middot; PSI {float(act.get('psi_at_action') or 0):.0f}% then {after_txt}"
    )


def _render_fragment():
    overview = dp.get_focus_overview()
    state = "STRESSED" if overview["stressed"] else "CALM"
    color = _STATE_COLORS[state]
    psi = _current_cpu_psi()
    psi_txt = f"{psi:.1f}%" if psi is not None else "unavailable"
    psi_on = float(getattr(config, "FOCUS_PSI_ON", 25.0))
    psi_off = float(getattr(config, "FOCUS_PSI_OFF", 10.0))
    watch = str(getattr(config, "FOCUS_MODE", "act")).strip().lower() == "watch"
    mode_badge = (
        '<div style="background:rgba(0,0,0,0.3); color:#38bdf8; border:1px solid #38bdf8; border-radius:6px; '
        'padding:6px 14px; font-size:12px; font-weight:700; font-family:\'JetBrains Mono\';">WATCH ONLY</div>'
        if watch else ""
    )

    st.html(f"""
    <div class="cognios-header-banner">
        <div>
            <h1 class="cognios-header-title">
                <span style="color:#00f5c4;"><i class="fa-solid fa-scale-balanced"></i></span>
                FocusOS Pressure Relief
            </h1>
            <p class="cognios-header-sub">Acts only when the CPU, disk or memory is measurably struggling: it lowers the CPU and
            disk weight of background hogs, stops memory hogs from growing (never your protected apps) and puts it
            all back as soon as the pressure ends.</p>
        </div>
        <div class="cognios-header-badges">
            <div style="background:rgba(0,0,0,0.3); color:{color}; border:1px solid {color}; border-radius:6px;
                        padding:6px 14px; font-size:12px; font-weight:700; font-family:'JetBrains Mono';">
                ● {state} &middot; CPU PSI {psi_txt}
            </div>
            {mode_badge}
        </div>
    </div>
    """)
    io_on = float(getattr(config, "FOCUS_IO_PSI_ON", 30.0))
    mem_on = float(getattr(config, "FOCUS_MEM_PSI_ON", 20.0))
    st.caption(
        f"Stressed when CPU pressure stays at or above {psi_on:.0f}% (or disk pressure at or above {io_on:.0f}%, "
        f"or memory pressure at or above {mem_on:.0f}%), "
        f"calm again below {psi_off:.0f}%. "
        "Hogs started from the same terminal as your foreground work share one scope and cannot be separated."
        + (" Watch only mode: actions below are what FocusOS would do; nothing is changed." if watch else "")
        + (" The focused window's app is never throttled (GNOME extension; install with ./install.sh --gnome-extension)."
           if getattr(config, "FOCUS_PROTECT_FOCUSED", True) else "")
    )

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("##### Recent stress episodes")
        episodes = overview["episodes"]
        st.html(_rows([_episode_line(e) for e in episodes]) if episodes else _rows(["No stress episodes recorded."]))
    with right:
        st.markdown("##### Throttle and restore actions")
        actions = overview["actions"]
        st.html(_rows([_action_line(a) for a in actions]) if actions else _rows(["No actions taken."]))


def render():
    """Render the FocusOS panel using the dynamic AUTO_REFRESH cadence."""
    dp.render_live_fragment(_render_fragment)
