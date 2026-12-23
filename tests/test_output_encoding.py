import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("encoding, equation, r_squared", [
    ("gbk", "0.4965x^2", "R^2："),
    ("utf-8", "0.4965x²", "R²："),
])
def test_redirected_output(tmp_path, encoding, equation, r_squared):
    result = subprocess.run(
        [sys.executable, str(ROOT / "fit_curve.py"), str(ROOT / "examples/curve_poly.xlsx"),
         "--output", str(tmp_path / "fit.png")],
        capture_output=True, env={**os.environ, "PYTHONIOENCODING": encoding, "PYTHONUTF8": "0"},
    )
    assert result.returncode == 0
    text = result.stdout.decode(encoding)
    assert equation in text and r_squared in text and "± " in text
