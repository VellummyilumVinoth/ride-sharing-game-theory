"""Smoke tests: the app and every module page render without an exception."""
import pytest
from streamlit.testing.v1 import AppTest

from ui import nav


def test_app_renders():
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]


PAGE = """
import sys
sys.path.insert(0, {root!r})
from gt.params import DomainParams
from ui import nav, style
style.inject_css()
next(e for e in nav.ENTRIES if e.code == {code!r}).render(DomainParams())
"""


@pytest.mark.parametrize("code", [e.code for e in nav.ENTRIES])
def test_module_page_renders(code):
    import pathlib
    root = str(pathlib.Path(__file__).resolve().parents[1])
    at = AppTest.from_string(PAGE.format(root=root, code=code), default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]
