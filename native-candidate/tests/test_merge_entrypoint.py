"""The original fast contract command must stay dependency-free after adding merges."""
import subprocess
import sys


def test_merge_cli_preserves_allocation_free_check():
    result = subprocess.run([sys.executable, "-I", "-c",
        "import sys; from arete_native_merge.cli import main; main(['check']);"
        "assert 'torch' not in sys.modules and 'transformers' not in sys.modules"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '"native_width": 5120' in result.stdout
