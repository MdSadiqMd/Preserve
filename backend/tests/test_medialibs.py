"""Tests for the FFmpeg duplicate-class warning filter."""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preserve.medialibs import _is_benign

SRC = str(Path(__file__).parent.parent / "src")


def test_recognises_duplicate_class_warning():
    line = (
        "objc[17008]: Class AVFFrameReceiver is implemented in both "
        "/x/cv2/.dylibs/libavdevice.61.3.100.dylib (0x1052843a8) and "
        "/x/av/.dylibs/libavdevice.62.3.102.dylib (0x11196c3a8)."
    )
    assert _is_benign(line)


def test_recognises_continuation_lines():
    assert _is_benign(
        "This may cause spurious casting failures and mysterious crashes. "
        "One of the duplicates must be removed or renamed."
    )
    assert _is_benign("objc[123]: One of the duplicates must be removed or renamed.")


def test_does_not_swallow_real_errors():
    assert not _is_benign("ImportError: dlopen failed, symbol not found")
    assert not _is_benign("objc[123]: cannot allocate memory")
    assert not _is_benign("Segmentation fault")
    assert not _is_benign("")


def test_importing_preserve_emits_no_objc_warning():
    result = subprocess.run(
        [sys.executable, "-c", "import preserve; import cv2, av"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"},
        check=True,
    )
    assert "objc[" not in result.stderr, result.stderr
    assert "is implemented in both" not in result.stderr


def test_genuine_stderr_still_reaches_the_caller():
    """The filter must not silence unrelated output written during import."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import preserve; print('kept', file=sys.stderr)",
        ],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"},
        check=True,
    )
    assert "kept" in result.stderr
