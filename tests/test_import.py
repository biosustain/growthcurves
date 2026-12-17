def test_import():
    import growthcurves

    assert growthcurves.__version__ is not None


def test_import_does_not_load_pyod():
    """pyod and scikit-learn are imported only when ECOD is used (import time)."""
    import subprocess
    import sys

    code = "import sys, growthcurves; print('pyod' in sys.modules, 'sklearn' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["False", "False"]
