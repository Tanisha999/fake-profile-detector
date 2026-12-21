import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model_2.features import FEATURES, digit_ratio, profile_to_features  # noqa: E402
from server_2.server_1 import BUNDLE, app  # noqa: E402

GENUINE = {
    "username": "maria.lopez",
    "full_name": "Maria Lopez",
    "bio": "Photographer in Madrid. Coffee, trains and long walks.",
    "has_profile_pic": True,
    "has_external_url": True,
    "is_private": False,
    "posts": 210,
    "followers": 840,
    "follows": 510,
}
FAKE = {
    "username": "user83920174",
    "full_name": "",
    "bio": "",
    "has_profile_pic": False,
    "has_external_url": False,
    "is_private": False,
    "posts": 0,
    "followers": 12,
    "follows": 900,
}


@pytest.fixture
def client():
    return app.test_client()


def test_digit_ratio():
    assert digit_ratio("") == 0
    assert digit_ratio("abc") == 0
    assert digit_ratio("ab12") == 0.5


def test_features_match_dataset_columns():
    row = profile_to_features(FAKE)
    assert list(row) == FEATURES
    assert row["nums/length username"] == 0.67
    assert row["fullname words"] == 0


def test_train_and_test_data_do_not_overlap():
    data = ROOT / "model_2" / "data"
    train = pd.read_csv(data / "train.csv").drop_duplicates()
    test = pd.read_csv(data / "test.csv").drop_duplicates()
    assert train.merge(test).empty


def test_page_and_assets_are_served(client):
    for path in ("/", "/app.js", "/app.css"):
        assert client.get(path).status_code == 200


@pytest.mark.parametrize("profile, expected", [(GENUINE, "genuine"), (FAKE, "fake")])
def test_predicts_clear_cases(client, profile, expected):
    response = client.post("/predict", json=profile)
    assert response.status_code == 200
    body = response.get_json()
    assert body["prediction"] == expected
    assert 0 <= body["fake_score"] <= 1
    assert (body["fake_score"] >= BUNDLE["threshold"]) == (expected == "fake")
    assert len(body["reasons"]) > 1
    assert body["reasons"][0]["points_to"] == expected


@pytest.mark.parametrize("field, value", [
    ("username", ""),
    ("username", "not valid!"),
    ("posts", None),
    ("posts", -1),
    ("followers", 1.5),
    ("follows", True),
    ("is_private", 1),
    ("bio", "x" * 151),
])
def test_rejects_bad_fields(client, field, value):
    response = client.post("/predict", json={**GENUINE, field: value})
    assert response.status_code == 400
    assert list(response.get_json()["fields"]) == [field]


def test_rejects_bad_bodies(client):
    assert client.post("/predict", json=[1, 2]).status_code == 400
    assert client.post("/predict", data="{", content_type="application/json").status_code == 400
    assert client.post("/predict", data="hello").status_code == 415


def test_errors_are_json(client):
    response = client.get("/missing")
    assert response.status_code == 404
    assert "error" in response.get_json()
