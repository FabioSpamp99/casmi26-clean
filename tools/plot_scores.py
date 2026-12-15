"""Rebuild the GitHub score chart from the aggregate results table."""
import csv
from html import escape
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


def chart():
    with (DOCS / "results.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def x(v):
        return 226 + (v - 0.35) * 2950

    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 656" role="img" aria-labelledby="title desc">',
        '<title id="title">Public and private MRR at 25 for sixteen submissions</title>',
        '<desc id="desc">Clean-v2 scored 0.423 public and 0.416 private. Both selected OZ entries scored 0.540 public and 0.375 private.</desc>',
        '<rect width="980" height="656" rx="14" fill="#101d2d"/>',
        '<g font-family="system-ui, sans-serif" fill="#e2edf7" font-size="15">',
        '<text x="24" y="36" font-size="21" font-weight="700">Public and private scores</text>',
        '<text x="24" y="61" fill="#a2b9cd">MRR@25  /  higher is better</text>',
        '<circle cx="640" cy="33" r="6" fill="#ffb687"/><text x="654" y="38">Public</text>',
        '<circle cx="737" cy="33" r="6" fill="#53e3c2"/><text x="751" y="38">Private</text>',
        '<text x="935" y="91" text-anchor="end" fill="#a2b9cd">Private</text>',
    ]
    for n in range(35, 56, 5):
        xx = x(n / 100)
        out.append(f'<path d="M{xx} 101V635" stroke="#30455b"/>')
        out.append(f'<text x="{xx}" y="91" text-anchor="middle" fill="#a2b9cd">{n / 100:.2f}</text>')
    for i, row in enumerate(rows):
        selected = row["selected"] == "true"
        y = 122 + 30 * i + (54 if selected else 0)
        if i == 14:
            out.append('<path d="M24 537H953" stroke="#41556b"/>')
            out.append('<text x="24" y="563" fill="#a2b9cd" font-size="13" letter-spacing="2">SELECTED FOR JUDGING</text>')
        if not i:
            out.append('<rect x="14" y="108" width="948" height="28" fill="#1e3a47" rx="6"/>')
        a, b = x(float(row["public"])), x(float(row["private"]))
        label = escape(row["variant"].removeprefix("OZ540 "))
        out.append(f'<text x="24" y="{y+5}">{label}</text>')
        out.append(f'<path d="M{b} {y}H{a}" stroke="#728aa1" stroke-width="2.5"/>')
        for xx, color, k in [(a, "#ffb687", "public"), (b, "#53e3c2", "private")]:
            out.append(f'<circle cx="{xx:.1f}" cy="{y}" r="5.6" fill="{color}"><title>{label} {k} {float(row[k]):.3f}</title></circle>')
        out.append(f'<text x="935" y="{y+5}" font-family="monospace" text-anchor="end" fill="#53e3c2">{float(row["private"]):.3f}</text>')
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    (DOCS / "scores.svg").write_bytes(chart().encode("utf-8"))
