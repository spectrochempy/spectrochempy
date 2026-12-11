# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Tests for metaconfigurable module."""

import tempfile
import warnings

import pytest
import traitlets as tr
from traitlets.config import Config
from traitlets.config.configurable import Configurable

from spectrochempy.utils.metaconfigurable import MetaConfigurable


class MockConfigManager:
    """Mock config manager for testing."""

    def __init__(self):
        self.config_dir = tempfile.mkdtemp()
        self.configs = {}

    def update(self, name, config):
        """Mock update method that stores configs in memory."""
        if name not in self.configs:
            self.configs[name] = {}
        self.configs[name].update(config)


class FailingConfigManager(MockConfigManager):
    """Config manager that always fails to persist."""

    def update(self, name, config):
        raise RuntimeError("simulated config persistence failure")


class MockParent(Configurable):
    """Mock parent with config and config_manager."""

    def __init__(self, config_manager=None):
        self.config_manager = (
            MockConfigManager() if config_manager is None else config_manager
        )
        self.config = Config()
        super().__init__()  # Initialize the parent Configurable class


class FailingMockParent(MockParent):
    """Mock parent that injects a failing config manager."""

    def __init__(self):
        super().__init__(config_manager=FailingConfigManager())


class A_Configurable(MetaConfigurable):
    """Test implementation of MetaConfigurable."""

    name = tr.Unicode("A_Configurable")
    test_param = tr.Int(42, config=True, help="Test parameter")
    another_param = tr.Unicode("default", config=True, help="Another test parameter")


@pytest.fixture
def test_configurable():
    """Create a test configurable instance."""
    parent = MockParent()
    return A_Configurable(parent=parent)


def test_init():
    """Test initialization of MetaConfigurable."""
    parent = MockParent()
    test_config = {"A_Configurable": {"test_param": 100}}
    parent.config = Config(test_config)

    tc = A_Configurable(parent=parent)

    assert tc.name == "A_Configurable"
    assert tc.test_param == 100  # Should use config value
    assert tc.another_param == "default"  # Should use default value


def test_to_dict(test_configurable):
    """Test to_dict method."""
    config_dict = test_configurable.to_dict()

    assert "test_param" in config_dict
    assert config_dict["test_param"] == 42
    assert "another_param" in config_dict
    assert config_dict["another_param"] == "default"


def test_params(test_configurable):
    """Test params method."""
    # Test current params
    params = test_configurable.params()
    assert params.test_param == 42
    assert params.another_param == "default"

    # Change a parameter
    test_configurable.test_param = 100
    params = test_configurable.params()
    assert params.test_param == 100

    # Test default params
    default_params = test_configurable.params(default=True)
    assert default_params.test_param == 42


def test_reset(test_configurable):
    """Test reset method."""
    test_configurable.test_param = 100
    test_configurable.another_param = "changed"

    assert test_configurable.test_param == 100
    assert test_configurable.another_param == "changed"

    test_configurable.reset()

    assert test_configurable.test_param == 42
    assert test_configurable.another_param == "default"


def test_trait_change_updates_config(test_configurable):
    """Test that changing a trait updates the config."""
    test_configurable.test_param = 100

    # Verify that update was called on config_manager
    assert "A_Configurable" in test_configurable.cfg.configs
    assert "A_Configurable" in test_configurable.cfg.configs["A_Configurable"]
    assert (
        "test_param"
        in test_configurable.cfg.configs["A_Configurable"]["A_Configurable"]
    )
    assert (
        test_configurable.cfg.configs["A_Configurable"]["A_Configurable"]["test_param"]
        == 100
    )


def test_trait_change_failure_warns_once_without_stdout(capsys):
    """Persistence failures should warn once and stay off stdout."""
    configurable = A_Configurable(parent=FailingMockParent())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        configurable.test_param = 100
        configurable.test_param = 101

    stdout = capsys.readouterr().out

    assert stdout == ""
    assert len(caught) == 1
    assert "Failed to persist SpectroChemPy configuration" in str(caught[0].message)
    assert "A_Configurable.test_param" in str(caught[0].message)


def test_quantity_trait_change_is_serialized():
    """A SpectroChemPy Quantity is stored as a string in the config."""
    from spectrochempy.core.units import Quantity

    class Q_Configurable(MetaConfigurable):
        name = tr.Unicode("Q_Configurable")
        delay = tr.Instance(Quantity, allow_none=True, config=True)

    configurable = Q_Configurable(parent=MockParent())
    configurable.delay = Quantity(4.0, "s")
    stored = configurable.cfg.configs["Q_Configurable"]["Q_Configurable"]["delay"]
    assert stored == str(Quantity(4.0, "s"))
    assert isinstance(stored, str)
