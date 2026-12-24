"""Draws weather.light.svg and weather.dark.svg from the output of `worldgauge tally`: python docs/weather.py"""

import json
from pathlib import Path

HERE = Path(__file__).parent
NAMES = {"Foggy": "Fog", "Golden_hour": "Golden hour", "Night": "Night", "Rainy": "Rain", "Snowy": "Snow"}
PARTS = {"missing": "missing", "at times": "there at times", "unclear": "cannot be told", "drawn": "found"}
LIGHT = {"ink": "#1f2328", "soft": "#59636e", "missing": "#e0352b", "at times": "#e89a08", "unclear": "#d5dade"}
DARK = {"ink": "#f0f6fc", "soft": "#9198a1", "missing": "#e5453b", "at times": "#d28e05", "unclear": "#3b434b"}
COLOURS = {"light": LIGHT | {"drawn": "#17a457"}, "dark": DARK | {"drawn": "#22a35a"}}
LEFT, WIDE, ROW, BAR, TOP = 128, 700, 34, 20, 62


def drawn(tally: dict, colour: dict) -> str:
    """One bar for every weather, the worst on top, cut into what became of the people."""
    weathers = sorted(tally["weathers"].items(), key=lambda item: -item[1]["share"][0])
    out, x = [], LEFT
    for part, name in PARTS.items():
        out.append(f'<rect x="{x}" y="22" width="13" height="13" rx="3" fill="{colour[part]}"/>')
        out.append(f'<text x="{x + 20}" y="33" fill="{colour["soft"]}">{name}</text>')
        x += 46 + 7.4 * len(name)
    for i, (weather, said) in enumerate(weathers):
        y, x, every = TOP + i * ROW, LEFT, sum(said[part] for part in PARTS)
        name = NAMES.get(weather, weather.removesuffix("ny") if weather == "Sunny" else weather)
        out.append(f'<text x="{LEFT - 14}" y="{y + 15}" text-anchor="end" fill="{colour["ink"]}">{name}</text>')
        for part in PARTS:
            wide = WIDE * said[part] / every
            if wide > 3:
                out.append(
                    f'<rect x="{x:.1f}" y="{y}" width="{wide - 2:.1f}" height="{BAR}" rx="3" fill="{colour[part]}"/>'
                )
            if part in ("missing", "drawn") and wide > 60:
                share = f"{100 * said[part] / every:.0f} %"
                out.append(f'<text x="{x + 9:.1f}" y="{y + 15}" fill="#fff" font-weight="600">{share}</text>')
            x += wide
    high = TOP + len(weathers) * ROW
    font = "-apple-system, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
    head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {LEFT + WIDE + 12} {high}" font-size="15"'
    return f'{head} font-family="{font}">\n' + "\n".join(out) + "\n</svg>\n"


if __name__ == "__main__":
    tally = json.loads((HERE.parent / "measurements/people/weather.json").read_text())
    for theme, colour in COLOURS.items():
        (HERE / f"weather.{theme}.svg").write_text(drawn(tally, colour))
