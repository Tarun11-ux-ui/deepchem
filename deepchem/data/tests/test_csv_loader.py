import os
import tempfile
import numpy as np
import pandas as pd
import pytest
import deepchem as dc


def test_load_singleton_csv():
    fin = tempfile.NamedTemporaryFile(mode='w', delete=False)
    fin.write("smiles,endpoint\nc1ccccc1,1")
    fin.close()
    featurizer = dc.feat.CircularFingerprint(size=1024)
    tasks = ["endpoint"]
    loader = dc.data.CSVLoader(tasks=tasks,
                               feature_field="smiles",
                               featurizer=featurizer)

    X = loader.create_dataset(fin.name)
    assert len(X) == 1
    os.remove(fin.name)


@pytest.mark.parametrize(
    "featurizer_factory",
    [
        lambda: dc.feat.CircularFingerprint(size=128),
        lambda: dc.feat.GroverFeaturizer(features_generator=dc.feat.
                                         CircularFingerprint(size=128)),
        lambda: dc.feat.DummyFeaturizer(),
    ],
)
def test_csv_loader_single_element_feature_field_list(tmpdir,
                                                      featurizer_factory):
    """Test feature_field=['smiles'] matches feature_field='smiles'."""
    filepath = os.path.join(tmpdir, "molecules.csv")
    pd.DataFrame({
        "smiles": ["CCO", "c1ccccc1", "CC(=O)O"],
        "endpoint": [0.0, 1.0, 0.5]
    }).to_csv(filepath, index=False)

    for tasks in ([], ["endpoint"]):
        loader_str = dc.data.CSVLoader(tasks=tasks,
                                       feature_field="smiles",
                                       featurizer=featurizer_factory())
        loader_list = dc.data.CSVLoader(tasks=tasks,
                                        feature_field=["smiles"],
                                        featurizer=featurizer_factory())
        ds_str = loader_str.create_dataset(filepath)
        ds_list = loader_list.create_dataset(filepath)

        assert len(ds_list) == len(ds_str) == 3
        assert ds_list.ids.shape == ds_str.ids.shape == (3,)
        np.testing.assert_array_equal(ds_list.ids, ds_str.ids)
        if isinstance(featurizer_factory(), dc.feat.CircularFingerprint):
            np.testing.assert_allclose(ds_list.X, ds_str.X)
        elif isinstance(featurizer_factory(), dc.feat.DummyFeaturizer):
            assert ds_list.X.shape == (3,)
            np.testing.assert_array_equal(ds_list.X, ds_str.X)
        if tasks:
            np.testing.assert_allclose(ds_list.y, ds_str.y)
            np.testing.assert_allclose(ds_list.w, ds_str.w)


def test_csv_loader_multi_column_feature_field(tmpdir):
    """Test multi-column feature_field works with DummyFeaturizer and custom Featurizer."""

    class SumFeaturizer(dc.feat.Featurizer):

        def _featurize(self, datapoint, **kwargs):
            return np.array([np.sum(datapoint)], dtype=np.float32)

    filepath = os.path.join(tmpdir, "features.csv")
    pd.DataFrame({
        "id": ["a", "b", "c"],
        "x1": [1.0, 2.0, 3.0],
        "x2": [4.0, 5.0, 6.0],
        "y": [0.0, 1.0, 0.0]
    }).to_csv(filepath, index=False)

    dummy_loader = dc.data.CSVLoader(tasks=["y"],
                                     id_field="id",
                                     feature_field=["x1", "x2"],
                                     featurizer=dc.feat.DummyFeaturizer())
    dummy_ds = dummy_loader.create_dataset(filepath)
    assert dummy_ds.X.shape == (3, 2)
    np.testing.assert_allclose(dummy_ds.X, [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])

    sum_loader = dc.data.CSVLoader(tasks=["y"],
                                   id_field="id",
                                   feature_field=["x1", "x2"],
                                   featurizer=SumFeaturizer())
    sum_ds = sum_loader.create_dataset(filepath)
    assert sum_ds.X.shape == (3, 1)
    np.testing.assert_allclose(sum_ds.X, [[5.0], [7.0], [9.0]])


def test_csv_loader_feature_field_tuple_and_smiles_field(tmpdir):
    """Test tuple feature_field and matching smiles_field compatibility."""
    filepath = os.path.join(tmpdir, "smiles.csv")
    pd.DataFrame({"smiles": ["CCO", "CCC"]}).to_csv(filepath, index=False)

    loader = dc.data.CSVLoader(tasks=[],
                               feature_field=("smiles",),
                               smiles_field="smiles",
                               featurizer=dc.feat.CircularFingerprint(size=64))
    ds = loader.create_dataset(filepath)
    assert len(ds) == 2
    assert ds.X.shape == (2, 64)


def test_csv_loader_empty_feature_field_raises():
    """Test empty feature_field sequence raises ValueError."""
    with pytest.raises(ValueError, match="feature_field must not be empty"):
        dc.data.CSVLoader(tasks=[],
                          feature_field=[],
                          featurizer=dc.feat.CircularFingerprint())
