"""End-to-end tests: upload a CSV to the API and check what comes back."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import agent.llm_agent as llm_agent
import api.routes as routes
from app import app

SAMPLES = Path(__file__).parent.parent / "sample_data"
MODELS = {"Logistic Regression", "KNN", "Naive Bayes", "Decision Tree", "Random Forest"}
client = TestClient(app)


@pytest.fixture(autouse=True)
def no_groq(monkeypatch):
    """Never call Groq from tests, even if a developer has a key in .env."""
    monkeypatch.setattr(llm_agent, "GROQ_API_KEY", "")


def upload(data, target=None, filename="data.csv"):
    if isinstance(data, pd.DataFrame):
        data = data.to_csv(index=False)
    form = {"target_col": target} if target else {}
    return client.post("/analyze", files={"file": (filename, data, "text/csv")}, data=form)


def table(n=200, **columns):
    """Two unrelated noise features, plus the given columns."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), **columns})


def labels(n=200, classes=("no", "yes"), seed=1):
    return np.random.default_rng(seed).choice(classes, n)


# ── Bundled samples ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,classes,minimum_f1", [("iris", 3, 0.9), ("wine", 3, 0.95), ("diabetes", 3, 0.5)])
def test_real_samples_beat_the_baseline(name, classes, minimum_f1):
    response = upload((SAMPLES / f"{name}.csv").read_bytes())
    assert response.status_code == 200
    result = response.json()
    assert result["analysis"]["num_classes"] == classes
    assert set(result["supervised_results"]) == MODELS
    assert result["supervised_results"][result["best_model"]]["mean"] > minimum_f1
    assert result["baseline"]["beaten"] is True


def test_random_sample_is_reported_as_no_better_than_guessing():
    result = upload((SAMPLES / "random_baseball.csv").read_bytes()).json()
    assert result["baseline"]["mean"] == pytest.approx(0.5, abs=0.03)
    assert result["baseline"]["beaten"] is False
    assert "No model clearly beats guessing" in result["agent_report"]


def test_best_model_is_first_and_has_the_highest_adjusted_score():
    result = upload((SAMPLES / "iris.csv").read_bytes()).json()
    adjusted = [m["mean"] - 0.5 * m["std"] for m in result["supervised_results"].values()]
    assert next(iter(result["supervised_results"])) == result["best_model"]
    assert adjusted == sorted(adjusted, reverse=True)


# ── Targets ───────────────────────────────────────────────────────────────────

def test_decimal_class_labels():
    response = upload(table(y=labels(classes=(1.0, 1.5, 2.5))))
    assert response.status_code == 200
    assert response.json()["analysis"]["num_classes"] == 3


def test_large_numeric_target_is_grouped_not_treated_as_many_classes():
    rng = np.random.default_rng(0)
    result = upload(table(n=3000, y=rng.integers(0, 120, 3000))).json()
    assert result["analysis"]["num_classes"] == 3
    assert "grouped into Low" in result["analysis"]["notes"][0]


def test_target_that_is_mostly_zero():
    rng = np.random.default_rng(0)
    y = np.where(rng.random(200) < 0.8, 0, rng.random(200))
    assert upload(table(y=y)).json()["analysis"]["num_classes"] == 2


def test_target_can_be_any_column():
    assert upload(table(y=labels()).loc[:, ["y", "a", "b"]], target="y").json()["analysis"]["target_column"] == "y"


# ── Features ──────────────────────────────────────────────────────────────────

def test_categories_are_not_given_a_fake_order():
    """The label depends on an arbitrary half of 12 cities. Number codes hid this from linear models."""
    city = np.random.default_rng(0).integers(0, 12, 600)
    frame = table(n=600, city=[f"city{c:02d}" for c in city],
                  y=np.where(np.isin(city, [0, 3, 4, 7, 9, 10]), "yes", "no"))
    scores = upload(frame).json()["supervised_results"]
    assert scores["Logistic Regression"]["mean"] > 0.95


def test_row_ids_and_constants_are_left_out():
    """In a file sorted by class, a row number gives the answer away."""
    frame = table(row=range(1, 201), code=[f"u{i}" for i in range(200)], same=1, y=["no"] * 100 + ["yes"] * 100)
    result = upload(frame).json()
    assert result["analysis"]["num_features_used"] == 2
    assert "same" in result["analysis"]["notes"][0]
    assert "row, code" in result["analysis"]["notes"][1]
    assert result["baseline"]["beaten"] is False


def test_missing_values_booleans_and_empty_columns():
    frame = table(kind=labels(classes=("x", "z"), seed=2), flag=labels(classes=(True, False), seed=3), empty=np.nan, y=labels())
    frame.loc[::5, ["a", "kind"]] = np.nan
    assert upload(frame).status_code == 200


# ── File formats ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("delimiter", [";", "\t"])
def test_other_delimiters(delimiter):
    assert upload(table(y=labels()).to_csv(index=False, sep=delimiter)).status_code == 200


def test_non_utf8_file():
    frame = table(drink=labels(classes=("café", "thé")), y=labels())
    assert upload(frame.to_csv(index=False).encode("latin-1")).status_code == 200


# ── Errors the user can act on ────────────────────────────────────────────────

@pytest.mark.parametrize("data,target,expected", [
    (b"", None, "empty"),
    (b"a,b,c\n1,2\n1,2,3,4,5\n", None, "not a valid CSV"),
    (table(y=labels()), "missing", "Target column not found"),
    (table(y=["a"] * 197 + ["b"] * 3), None, "at least two target classes"),
    (table(y=[None] + ["a", "b"] * 99 + ["a"]), None, "missing target values"),
    (pd.DataFrame({"a": 1, "y": ["a", "b"] * 50}), None, "at least one feature"),
])
def test_bad_datasets_get_a_clear_message(data, target, expected):
    response = upload(data, target)
    assert response.status_code == 422
    assert expected in response.json()["detail"]


def test_wrong_extension_and_oversized_files(monkeypatch):
    assert upload(b"a", filename="data.txt").status_code == 400
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 10)
    assert upload(table(y=labels())).status_code == 413


def test_unexpected_errors_do_not_leak_details(monkeypatch):
    def fail(**_):
        raise ValueError("secret path /Users/someone")
    monkeypatch.setattr(routes, "run_pipeline", fail)
    response = upload(table(y=labels()))
    assert response.status_code == 500
    assert "secret" not in response.text


# ── Groq ──────────────────────────────────────────────────────────────────────

def test_groq_prompt_has_no_column_names(monkeypatch):
    prompts = []
    monkeypatch.setattr(llm_agent, "GROQ_API_KEY", "test")
    monkeypatch.setattr(llm_agent, "_groq_report", lambda prompt: prompts.append(prompt) or "# Report")
    frame = table(private_id=[f"u{i}" for i in range(200)], private_target=labels()).rename(columns={"a": "private_feature"})
    result = upload(frame).json()
    assert (result["agent_report"], result["report_source"]) == ("# Report", "groq")
    assert "private" in " ".join(result["analysis"]["notes"])
    assert "private" not in prompts[0]


def test_local_report_is_used_when_groq_fails(monkeypatch):
    def fail(_):
        raise OSError("offline")
    monkeypatch.setattr(llm_agent, "GROQ_API_KEY", "test")
    monkeypatch.setattr(llm_agent, "_groq_report", fail)
    result = upload(table(y=labels())).json()
    assert result["report_source"] == "local"
    assert result["agent_report"].startswith("# ScoreSheet ML")
