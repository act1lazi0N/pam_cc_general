"""Kiểm thử tầng core: cấu hình mặc định phải tái lập đúng dữ liệu và nhãn ở assets.

Chạy từ thư mục `final exam/app`:
    python -m pytest tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import analytics, clustering, data, evaluation, prep  # noqa: E402
from core.paths import ASSETS_DATA_DIR  # noqa: E402

PROCESSED = ASSETS_DATA_DIR / "processed"


@pytest.fixture(scope="module")
def default_prep() -> prep.PrepResult:
    df = data.load_default()
    return prep.preprocess(df, data.guess_id_col(df), prep.default_config(df))


def test_default_matches_processed(default_prep: prep.PrepResult) -> None:
    ref = pd.read_csv(PROCESSED / "X_log_zscore.csv", index_col="row")
    assert list(default_prep.X.columns) == list(ref.columns)
    assert np.allclose(default_prep.X.to_numpy(), ref.to_numpy(), atol=1e-9)
    ids = pd.read_csv(PROCESSED / "cust_id_lookup.csv")["CUST_ID"]
    assert (default_prep.ids.to_numpy() == ids.to_numpy()).all()


def test_default_k2_matches_labels_main(default_prep: prep.PrepResult) -> None:
    D = prep.distance_matrix(default_prep.X, "manhattan")
    r = clustering.run_pam(D, 2, "kmedoids.pam")
    ref = pd.read_csv(ASSETS_DATA_DIR / "labels_main.csv")
    assert (r.labels == ref["cluster"].to_numpy()).all()
    med = pd.read_csv(ASSETS_DATA_DIR / "medoids_k.csv").query("k == 2")
    assert sorted(default_prep.ids.iloc[r.medoids]) == sorted(med["CUST_ID"])


def test_scratch_equals_library_on_sample() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 4))
    D = prep.distance_matrix(X, "manhattan")
    a = clustering.run_pam(D, 3, "scratch")
    b = clustering.run_pam(D, 3, "kmedoids.pam")
    assert set(a.medoids) == set(b.medoids)
    assert abs(a.loss - b.loss) < 1e-6
    assert a.history[-1] == pytest.approx(a.loss)
    assert evaluation.objective(D, a.labels, a.medoids) == pytest.approx(a.loss)


def test_id_never_feature() -> None:
    df = pd.DataFrame({"ID": ["a", "b", "c"], "x": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        prep.preprocess(df, "ID", prep.PrepConfig(features=["ID", "x"], missing="median"))


def test_profile_has_total_row() -> None:
    raw = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    p = analytics.profile(raw, np.array([0, 0, 1, 1]))
    assert list(p.index) == ["Cụm 1", "Cụm 2", "Toàn bộ"]
    assert p.loc["Toàn bộ", "n"] == 4
