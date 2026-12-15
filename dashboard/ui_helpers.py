"""UI-only formatting helpers for the dashboard."""

from __future__ import annotations

import html
import re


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
