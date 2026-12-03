"""Lab 4 Task 6: read a scanned requisition (OCR with Gemini), then check every field in code before use.

The forms are synthetic, drawn here with Pillow: fictional patients, fictional MRNs. Never use a real form.
Three forms: A is clean; B has an MRN with the letter O in place of a zero; C has a date of birth that reads
differently in US (month/day) and European (day/month) order.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
from pathlib import Path

FIELDS = ("patient_name", "date_of_birth", "mrn", "test_ordered", "collection_datetime", "ordering_physician")
MRN_RE = re.compile(r"NB-\d{6}")
CONFIDENCE_MIN = 0.90

FORMS = {
    "A": {"patient_name": "Maria Lindqvist", "date_of_birth": "1958-11-23", "mrn": "NB-401209",
          "test_ordered": "25-OH vitamin D", "collection_datetime": "2026-12-01 08:40",
          "ordering_physician": "Dr. A. Okafor"},
    "B": {"patient_name": "Tomas Brennan", "date_of_birth": "1972-06-30", "mrn": "NB-4O2517",
          "test_ordered": "Potassium", "collection_datetime": "2026-12-01 09:15",
          "ordering_physician": "Dr. L. Moreau"},
    "C": {"patient_name": "Helen Achterberg", "date_of_birth": "03/04/1961", "mrn": "NB-403388",
          "test_ordered": "25-OH vitamin D", "collection_datetime": "2026-12-01 10:05",
          "ordering_physician": "Dr. A. Okafor"},
}
ANSWER_KEY = {"A": [], "B": ["mrn"], "C": ["date_of_birth"]}


def _font(size: int, italic: bool = False):
    from PIL import ImageFont
    import matplotlib

    name = "DejaVuSans-Oblique.ttf" if italic else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def make_requisition(form: str = "A", seed: int = 0):
    """A white synthetic requisition form (about 1200 × 850 px): printed labels, handwriting-style values,
    a slight rotation and a little noise."""
    import numpy as np
    from PIL import Image, ImageDraw

    values = FORMS[form]
    img = Image.new("L", (1200, 850), 255)
    d = ImageDraw.Draw(img)
    d.text((60, 40), "LABORATORY REQUISITION (training form, fictional data)", font=_font(34), fill=0)
    d.line((60, 95, 1140, 95), fill=0, width=3)
    labels = {"patient_name": "Patient name", "date_of_birth": "Date of birth", "mrn": "MRN",
              "test_ordered": "Test ordered", "collection_datetime": "Collected (date, time)",
              "ordering_physician": "Ordering physician"}
    for i, f in enumerate(FIELDS):
        y = 140 + i * 105
        d.text((60, y), labels[f] + ":", font=_font(26), fill=60)
        d.line((420, y + 48, 1140, y + 48), fill=150, width=2)
        d.text((430, y - 4), values[f], font=_font(38, italic=True), fill=20)
    rng = np.random.default_rng(seed)
    img = img.rotate(rng.uniform(-1.5, 1.5), expand=False, fillcolor=255)
    arr = np.asarray(img, dtype=float) + rng.normal(0, 10, (850, 1200))
    return Image.fromarray(arr.clip(0, 255).astype("uint8"))


def png_bytes(image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def load_patients(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


SCHEMA = {"type": "object", "properties": {
    f: {"type": "object", "properties": {"value": {"type": "string"}, "confidence": {"type": "number"}},
        "required": ["value", "confidence"]} for f in FIELDS}, "required": list(FIELDS)}

PROMPT = ("Read this laboratory requisition form. For each field, copy the value exactly as written on the form, "
          "character by character: do not correct, complete or reformat anything. Give a confidence from 0 to 1 "
          "for each field: lower it when a character could be read two ways or a value could mean two things.")


def read_requisition(image, model: str, client=None) -> dict:
    """One Gemini call: the image in, JSON out ({field: {value, confidence}})."""
    import json

    from google import genai
    from google.genai import types

    client = client or genai.Client()
    r = client.models.generate_content(
        model=model, contents=[types.Part.from_bytes(data=png_bytes(image), mime_type="image/png"), PROMPT],
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=SCHEMA,
                                           temperature=0))
    return json.loads(r.text)


def _parse_date(text: str) -> tuple[dt.date | None, str]:
    """(date, problem). ISO dates are accepted; a dd/mm vs mm/dd date that could be read both ways is refused."""
    text = text.strip()
    try:
        return dt.date.fromisoformat(text), ""
    except ValueError:
        pass
    m = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", text)
    if not m:
        return None, "not a valid date"
    a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if a <= 12 and b <= 12 and a != b:
        return None, f"ambiguous: {dt.date(y, a, b):%d %B %Y} (US) or {dt.date(y, b, a):%d %B %Y} (European)"
    try:
        return (dt.date(y, a, b) if b > 12 else dt.date(y, b, a)), ""
    except ValueError:
        return None, "not a valid date"


def check_fields(fields: dict, patients: list[dict]) -> list[dict]:
    """One row per field: value read, confidence, the check done in code, and the route (automatic or person)."""
    rows = []
    mrn = str(fields.get("mrn", {}).get("value", "")).strip()
    dob, dob_problem = _parse_date(str(fields.get("date_of_birth", {}).get("value", "")))
    match = next((p for p in patients if p["mrn"] == mrn), None)
    for f in FIELDS:
        v = fields.get(f, {})
        value, conf = str(v.get("value", "")).strip(), float(v.get("confidence", 0) or 0)
        problem = "" if value else "empty"
        if f == "mrn" and not problem:
            problem = ("" if MRN_RE.fullmatch(value) else "format is not NB- and 6 digits") or \
                      ("" if match else "MRN not in the patient list")
        elif f == "date_of_birth" and not problem:
            problem = dob_problem or ("" if match is None or match["dob"] == dob.isoformat()
                                      else "does not match the patient list")
        elif f == "patient_name" and match and not problem:
            problem = "" if value.lower() == match["name"].lower() else "does not match the patient list"
        if not problem and conf < CONFIDENCE_MIN:
            problem = f"confidence {conf:.2f} below {CONFIDENCE_MIN}"
        rows.append({"field": f, "value": value, "confidence": round(conf, 2), "check": problem or "ok",
                     "route": "person" if problem else "automatic"})
    return rows


def to_person(rows: list[dict]) -> list[str]:
    return [r["field"] for r in rows if r["route"] == "person"]


def rows_html(rows: list[dict]) -> str:
    import html

    td = "padding:3px 8px;border-top:1px solid #C9D2DC;text-align:left"
    body = "".join(f"<tr><td style='{td}'>{r['field']}</td><td style='{td}'>{html.escape(r['value'])}</td>"
                   f"<td style='{td}'>{r['confidence']}</td><td style='{td}'>{html.escape(r['check'])}</td>"
                   f"<td style='{td}'><b>{r['route']}</b></td></tr>" for r in rows)
    return ("<table style='border-collapse:collapse;font-family:sans-serif;font-size:13px'><tr>"
            + "".join(f"<th style='{td}'>{h}</th>" for h in ("Field", "Value read", "Confidence", "Check", "Route"))
            + f"</tr>{body}</table>")
