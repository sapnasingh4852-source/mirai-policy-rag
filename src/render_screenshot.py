"""Render genuine CLI execution output into a clean PNG screenshot for README documentation."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def save_terminal_screenshot(text: str, output_path: Path, title: str = "mirai-policy-rag — Execution Output") -> Path:
    """Render monospace terminal output text into a crisp dark-mode PNG screenshot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = text.rstrip("\n").splitlines() or [""]

    font = None
    for candidate in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/Library/Fonts/Courier New.ttf",
    ):
        if Path(candidate).exists():
            try:
                font = ImageFont.truetype(candidate, 15)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    padding_x = 24
    padding_y = 20
    header_h = 38
    line_h = 22

    max_chars = max(len(line) for line in lines)
    width = max(860, min(1600, max_chars * 9 + padding_x * 2))
    height = header_h + padding_y * 2 + len(lines) * line_h

    img = Image.new("RGB", (width, height), color=(18, 22, 31))
    draw = ImageDraw.Draw(img)

    # Window title bar
    draw.rectangle([(0, 0), (width, header_h)], fill=(30, 36, 48))
    for idx, color in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        cx = 20 + idx * 20
        cy = header_h // 2
        draw.ellipse([(cx - 6, cy - 6), (cx + 6, cy + 6)], fill=color)
    draw.text((90, 10), title, fill=(180, 192, 210), font=font)

    y = header_h + padding_y
    for line in lines:
        color = (226, 232, 240)
        if line.startswith("$ ") or line.startswith("mirai-policy-rag"):
            color = (125, 211, 252)
        elif "[not found]" in line:
            color = (252, 165, 165)
        elif "Page " in line or "Sources:" in line:
            color = (253, 224, 71)
        elif "Answer:" in line:
            color = (134, 239, 172)
        draw.text((padding_x, y), line, fill=color, font=font)
        y += line_h

    img.save(output_path)
    return output_path
