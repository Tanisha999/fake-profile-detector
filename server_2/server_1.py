"""Web page and API for the fake profile detector.

Run from any folder:  python server_2/server_1.py
"""
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model_2.features import profile_to_features  # noqa: E402

MODEL_PATH = ROOT / "model_2" / "model.joblib"
MAX_COUNT = 2_000_000_000

app = Flask(__name__, static_folder=str(ROOT / "client_2"), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024


def load_model():
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run: python model_2/train.py")
    bundle = joblib.load(MODEL_PATH)
    if bundle["sklearn_version"] != sklearn.__version__:
        raise SystemExit(
            f"The model was trained with scikit-learn {bundle['sklearn_version']}, but "
            f"{sklearn.__version__} is installed. Run: python model_2/train.py"
        )
    return bundle


BUNDLE = load_model()


def validate(data):
    """Return (clean profile, {field: error message})."""
    if not isinstance(data, dict):
        return None, {"body": "Send a JSON object."}
    clean, errors = {}, {}

    username = data.get("username")
    username = username.strip().lstrip("@").lower() if isinstance(username, str) else ""
    if re.fullmatch(r"[a-z0-9._]{1,30}", username):
        clean["username"] = username
    else:
        errors["username"] = "Use 1-30 letters, digits, dots or underscores."

    for field, limit in (("full_name", 100), ("bio", 150)):
        value = data.get(field, "")
        if isinstance(value, str) and len(value.strip()) <= limit:
            clean[field] = value.strip()
        else:
            errors[field] = f"Must be text of at most {limit} characters."

    for field in ("has_profile_pic", "has_external_url", "is_private"):
        if isinstance(data.get(field), bool):
            clean[field] = data[field]
        else:
            errors[field] = "Must be true or false."

    for field in ("posts", "followers", "follows"):
        value = data.get(field)
        # bool is a subclass of int in Python, so rule it out by exact type.
        if type(value) is int and 0 <= value <= MAX_COUNT:
            clean[field] = value
        else:
            errors[field] = "Must be a whole number, 0 or more."

    return clean, errors


def describe(feature, value):
    yes = bool(value)
    return {
        "profile pic": "Has a profile picture" if yes else "No profile picture",
        "nums/length username": f"{value:.0%} of the username is digits",
        "fullname words": f"Words in full name: {value}",
        "nums/length fullname": f"{value:.0%} of the full name is digits",
        "name==username": (
            "Full name is the same as the username" if yes
            else "Full name differs from the username"
        ),
        "description length": f"Bio length: {value} characters",
        "external URL": "Has a link in the profile" if yes else "No link in the profile",
        "private": "Account is private" if yes else "Account is public",
        "#posts": f"Posts: {value:,}",
        "#followers": f"Followers: {value:,}",
        "#follows": f"Following: {value:,}",
    }[feature]


def log_odds(score):
    score = np.clip(score, 1e-6, 1 - 1e-6)
    return np.log(score / (1 - score))


def explain(row, score, top=4):
    """Rank features by how much each one moves the score.

    For each feature, swap in values from 100 training profiles and see how far
    the prediction moves. Effects are in log-odds, because a score already close
    to 0 or 1 barely changes when a single feature does.
    """
    background = BUNDLE["background"]
    size = len(background)
    variants = []
    for feature in BUNDLE["features"]:
        variant = pd.DataFrame([row] * size, columns=BUNDLE["features"])
        variant[feature] = background[feature]
        variants.append(variant)
    scores = BUNDLE["model"].predict_proba(pd.concat(variants, ignore_index=True))[:, 1]

    reasons = []
    for i, feature in enumerate(BUNDLE["features"]):
        effect = float(log_odds(score) - log_odds(scores[i * size:(i + 1) * size]).mean())
        if abs(effect) >= 0.1:
            reasons.append({
                "text": describe(feature, row[feature]),
                "points_to": "fake" if effect > 0 else "genuine",
                "effect": round(effect, 3),
            })
    return sorted(reasons, key=lambda r: abs(r["effect"]), reverse=True)[:top]


@app.get("/")
def index():
    return app.send_static_file("app.html")


@app.post("/predict")
def predict():
    profile, errors = validate(request.get_json())
    if errors:
        return jsonify(error="Some fields need fixing.", fields=errors), 400

    row = profile_to_features(profile)
    frame = pd.DataFrame([row], columns=BUNDLE["features"])
    score = float(BUNDLE["model"].predict_proba(frame)[0, 1])
    return jsonify(
        prediction="fake" if score >= BUNDLE["threshold"] else "genuine",
        fake_score=round(score, 3),
        reasons=explain(row, score),
    )


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000")
    app.run(debug=False)
