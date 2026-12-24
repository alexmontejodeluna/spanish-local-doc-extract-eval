"""Build the portable, redacted dashboard from the two fixed source files."""
import json
from .review import ROOT, report


def render():
    folder = ROOT / "review_lab"
    data = report()
    template = (folder / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    page = template.replace("/*REPORT*/", payload.replace("<", r"\u003c"))
    summary = {k: v["summary"] for k, v in data["runs"].items()}
    public = dict(summary=summary, stress=data["stress"], intervals=data["seconds_saved_per_doc"])
    return {"index.html": page, "measurements.json": json.dumps(public, indent=2) + "\n"}


if __name__ == "__main__":
    for name, value in render().items():
        (ROOT / "review_lab" / name).write_text(value, encoding="utf-8", newline="\n")
