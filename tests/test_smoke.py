import flogboard
from flogboard.config import get_settings


def test_package_imports():
    assert flogboard.__version__


def test_settings_defaults():
    assert get_settings().segmentation_model == "birefnet-general-lite"
