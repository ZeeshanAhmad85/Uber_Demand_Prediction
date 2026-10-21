import os
import yaml
from pathlib import Path


def test_params_config():
    """Verify params.yaml exists and has the expected hyperparameter schema."""
    params_path = Path(__file__).parent.parent / "params.yaml"
    assert params_path.exists(), "params.yaml must exist at repository root"
    
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)
        
    assert "extract_features" in params, "extract_features section must be in params.yaml"
    assert "mini_batch_kmeans" in params["extract_features"]
    assert params["extract_features"]["mini_batch_kmeans"]["n_clusters"] == 30
    assert params["extract_features"]["mini_batch_kmeans"]["random_state"] == 42
    assert "ewma" in params["extract_features"]
    assert params["extract_features"]["ewma"]["alpha"] == 0.4


def test_project_structure():
    """Verify all core source code, configuration, and app files exist."""
    root = Path(__file__).parent.parent
    
    expected_files = [
        root / "app.py",
        root / "Dockerfile",
        root / "params.yaml",
        root / "dvc.yaml",
        root / "requirements.txt",
        root / "requirements-dev.txt",
        root / "src" / "data" / "data_ingestion.py",
        root / "src" / "features" / "extract_features.py",
        root / "src" / "features" / "feature_processing.py",
        root / "src" / "models" / "train.py",
        root / "src" / "models" / "evaluate.py",
        root / "src" / "models" / "register_model.py",
    ]
    for file_path in expected_files:
        assert file_path.exists(), f"Expected file {file_path} was not found"


def test_python_environment():
    """Ensure runtime environment meets Python 3.x requirements."""
    import sys
    assert sys.version_info.major == 3, "Python 3 is required"
