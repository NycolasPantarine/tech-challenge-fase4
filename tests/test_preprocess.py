from __future__ import annotations

from credito import config
from credito.preprocess import clean_categories, model_matrix


def test_clean_categories_groups_undocumented_values(clean_frame):
    cleaned = clean_categories(clean_frame)
    assert set(cleaned["EDUCATION"].unique()) <= {1, 2, 3, 4}
    assert set(cleaned["MARRIAGE"].unique()) <= {1, 2, 3}


def test_clean_categories_does_not_mutate_input(clean_frame):
    before = clean_frame.copy()
    clean_categories(clean_frame)
    assert clean_frame.equals(before)


def test_model_matrix_excludes_id_target_and_protected(clean_frame):
    x = model_matrix(clean_frame)
    assert list(x.columns) == config.MODEL_FEATURES
    for col in (config.ID_COL, config.TARGET_COL, "SEX"):
        assert col not in x.columns
