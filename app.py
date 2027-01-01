"""Home loan eligibility predictor: single-file Flask app."""
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

MODEL_PATH = Path(__file__).resolve().parent / "svc.pkl"

# Label shown to the user -> number used in training (alphabetical label encoding)
CHOICES = {
    "Gender": {"Female": 0, "Male": 1},
    "Married": {"No": 0, "Yes": 1},
    "Dependents": {"0": 0, "1": 1, "2": 2, "3+": 3},
    "Education": {"Graduate": 0, "Not graduate": 1},
    "Self_Employed": {"No": 0, "Yes": 1},
    "Credit_History": {"Good": 1, "Poor / none": 0},
    "Property_Area": {"Rural": 0, "Semiurban": 1, "Urban": 2},
}

# name: (label, minimum, maximum, step, default)
NUMBERS = {
    "ApplicantIncome": ("Applicant income (monthly)", 0, 100000, 1, 5000),
    "CoapplicantIncome": ("Co-applicant income (monthly)", 0, 50000, 1, 1500),
    "LoanAmount": ("Loan amount (in thousands)", 1, 100000, 1, 130),
    "Loan_Amount_Term": ("Loan term (months)", 12, 480, 12, 360),
}

LABELS = {
    "Gender": "Gender",
    "Married": "Married",
    "Dependents": "Dependents",
    "Education": "Education",
    "Self_Employed": "Self-employed",
    "Credit_History": "Credit history",
    "Property_Area": "Property area",
    **{name: spec[0] for name, spec in NUMBERS.items()},
}

SECTIONS = [
    ("Applicant", ["Gender", "Married", "Dependents", "Education"]),
    ("Income", ["Self_Employed", "ApplicantIncome", "CoapplicantIncome"]),
    ("Loan", ["LoanAmount", "Loan_Amount_Term", "Credit_History", "Property_Area"]),
]

# Only load pickle files you trust: loading one can run code.
with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Home Loan Eligibility</title>
<style>
* { box-sizing:border-box; margin:0; padding:0; }
:root { color-scheme:dark; --bg:#09090b; --card:#141418; --line:#2a2a32; --text:#f4f4f5; --muted:#a1a1aa; --gold:#fbbf24; }
body { font-family:Inter,"Segoe UI",system-ui,sans-serif; background:var(--bg); color:var(--text); min-height:100vh; display:flex; flex-direction:column; }
nav { display:flex; justify-content:space-between; align-items:center; padding:16px clamp(16px,3vw,44px); border-bottom:1px solid var(--line); }
.brand { font-weight:800; font-size:1.2rem; } .brand b { color:var(--gold); }
nav p { color:var(--muted); font-size:.85rem; }
.layout { flex:1; display:grid; grid-template-columns:minmax(0,1fr) 360px; gap:24px; padding:clamp(14px,2.6vh,32px) clamp(16px,3vw,44px); }
form { display:flex; flex-direction:column; gap:14px; }
section { flex:1; background:var(--card); border:1px solid var(--line); border-radius:16px; padding:16px 22px; display:flex; flex-direction:column; justify-content:center; }
h2 { font-size:.75rem; letter-spacing:.18em; text-transform:uppercase; color:var(--gold); margin-bottom:12px; }
.grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px 20px; }
.label { display:block; font-size:.8rem; color:var(--muted); margin-bottom:6px; }
input[type=number] { width:100%; height:42px; background:transparent; border:0; border-bottom:2px solid var(--line); color:var(--text); font:inherit; font-size:1.25rem; font-weight:600; }
input[type=number]:focus { outline:none; border-color:var(--gold); }
.options { display:flex; background:var(--bg); border:1px solid var(--line); border-radius:10px; padding:3px; min-height:42px; }
.options label { flex:auto; position:relative; cursor:pointer; display:flex; }
.options input { position:absolute; opacity:0; }
.options span { flex:1; display:grid; place-items:center; border-radius:7px; padding:4px 5px; font-size:.82rem; text-align:center; color:var(--muted); }
.options input:checked + span { background:var(--gold); color:#1c1300; font-weight:700; }
.options input:focus-visible + span { outline:2px solid #fff; }
button { font:inherit; font-weight:800; background:var(--gold); color:#1c1300; border:0; border-radius:12px; padding:15px; cursor:pointer; }
button:hover { filter:brightness(1.1); }
aside { --tone:#71717a; background:var(--card); border:1px solid var(--line); border-radius:16px; display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center; gap:16px; padding:28px; }
aside.yes { --tone:#38bdf8; } aside.no { --tone:#fb7185; }
.ring { width:170px; height:170px; border-radius:50%; border:10px solid var(--tone); display:grid; place-items:center; font-size:4rem; color:var(--tone); box-shadow:0 0 50px -8px var(--tone); }
.verdict { font-size:1.6rem; font-weight:800; color:var(--tone); }
.note { color:var(--muted); font-size:.85rem; }
.error { background:#422006; color:#fde68a; border-radius:10px; padding:12px; }
@media (max-width:1000px) { .layout { grid-template-columns:1fr; } .grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
@media (max-width:480px) { .grid { grid-template-columns:1fr; } nav p { display:none; } }
</style>
</head>
<body>
<nav>
  <div class="brand">Home<b>Loan</b></div>
  <p>Eligibility check</p>
</nav>
<div class="layout">
  <form method="post" action="/#result">
    {% for title, names in sections %}
    <section>
      <h2>{{ title }}</h2>
      <div class="grid">
        {% for name in names %}
        <div>
          {% if name in choices %}
          <span class="label">{{ labels[name] }}</span>
          <div class="options" role="radiogroup" aria-label="{{ labels[name] }}">
            {% for text in choices[name] %}
            <label>
              <input type="radio" name="{{ name }}" value="{{ text }}" required
                     {% if form.get(name) == text or (not form.get(name) and loop.first) %}checked{% endif %}>
              <span>{{ text }}</span>
            </label>
            {% endfor %}
          </div>
          {% else %}
          {% set label, low, high, step, default = numbers[name] %}
          <label class="label" for="{{ name }}">{{ label }}</label>
          <input type="number" id="{{ name }}" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}"
                 value="{{ form.get(name, default) }}" required>
          {% endif %}
        </div>
        {% endfor %}
      </div>
    </section>
    {% endfor %}
    <button type="submit">Check eligibility</button>
  </form>
  <aside id="result" aria-live="polite" class="{{ ('yes' if result.approved else 'no') if result else '' }}">
    <div class="ring" aria-hidden="true">{% if result %}{{ "&#10003;"|safe if result.approved else "&#10005;"|safe }}{% else %}?{% endif %}</div>
    <p class="verdict">{% if result %}{{ "Likely approved" if result.approved else "Likely rejected" }}{% else %}Awaiting details{% endif %}</p>
    {% if error %}<p class="error">{{ error }}</p>{% endif %}
    <p class="note">Educational demo. Not a real lending decision.</p>
  </aside>
</div>
</body>
</html>
"""

app = Flask(__name__)


def read_form(form):
    """Validate the form and return a one-row table in the model's column order."""
    row = {}
    for name in model.feature_names_in_:
        if name in CHOICES:
            row[name] = CHOICES[name][form[name]]
        else:
            _, low, high, _, _ = NUMBERS[name]
            value = float(form[name])
            if not low <= value <= high:
                raise ValueError(name)
            row[name] = value
    return pd.DataFrame([row])


def predict(data):
    # This SVC was trained without probabilities, so there is only a yes or no.
    return {"approved": bool(model.predict(data)[0] == 1)}


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            result = predict(read_form(request.form))
        except (KeyError, ValueError):
            error = "Please fill in every field with a value in the allowed range."
    return render_template_string(
        PAGE, result=result, error=error, form=request.form, sections=SECTIONS,
        labels=LABELS, choices=CHOICES, numbers=NUMBERS,
    )


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5001)))
