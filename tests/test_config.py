"""Unit tests for Config class."""

import json
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest

from screenbox.config import Config, _detect_platform_defaults


@pytest.mark.parametrize(
    ("system", "kernel_version", "desktop_limit"),
    [
        pytest.param("Darwin", None, 3, id="macos"),
        pytest.param("Linux", "Linux version 6.12", 5, id="linux"),
        pytest.param("Linux", "Linux version 6.6-microsoft-standard-WSL2", 3, id="wsl"),
        pytest.param("Linux", None, 5, id="no-proc-version"),
    ],
)
def test_platform_default_limits(system, kernel_version, desktop_limit):
    with (
        patch("screenbox.config.platform.system", return_value=system),
        patch("screenbox.config.os.path.exists", return_value=kernel_version is not None),
        patch("screenbox.config.open", mock_open(read_data=kernel_version or ""), create=True),
    ):
        assert _detect_platform_defaults() == {"max_desktops": desktop_limit, "memory_per_desktop": "2048m"}


class TestConfig:
    def test_first_run_creates_config_and_log_directories(self, tmp_config_dir):
        config = Config(base_dir=tmp_config_dir)
        assert config.logs_dir == tmp_config_dir / "logs"
        assert (config.logs_dir / "screenshots").is_dir()
        assert config.config_file == tmp_config_dir / "config.json"
        assert "max_desktops" in json.loads(config.config_file.read_text())

    def test_loads_existing_config(self, tmp_config_dir):
        # Write custom config
        tmp_config_dir.mkdir(parents=True, exist_ok=True)
        config_file = tmp_config_dir / "config.json"
        config_file.write_text(json.dumps({"max_desktops": 10, "image": "test:v1"}))

        config = Config(base_dir=tmp_config_dir)
        assert config.max_desktops == 10
        assert config.image == "test:v1"

    def test_viewport_parsing(self, tmp_config_dir):
        config = Config(base_dir=tmp_config_dir)
        assert config.viewport_width == 1920
        assert config.viewport_height == 1080

    def test_custom_viewport(self, tmp_config_dir):
        tmp_config_dir.mkdir(parents=True, exist_ok=True)
        (tmp_config_dir / "config.json").write_text(
            json.dumps({"default_viewport": "1366x768"})
        )
        config = Config(base_dir=tmp_config_dir)
        assert config.viewport_width == 1366
        assert config.viewport_height == 768

    def test_properties(self, tmp_config_dir):
        config = Config(base_dir=tmp_config_dir)
        assert isinstance(config.max_desktops, int)
        assert isinstance(config.memory_limit, str)
        assert isinstance(config.image, str)
        assert isinstance(config.desktops_dir, Path)
        assert isinstance(config.logs_dir, Path)

    def test_get_with_default(self, tmp_config_dir):
        config = Config(base_dir=tmp_config_dir)
        assert config.get("nonexistent", "fallback") == "fallback"

    def test_desktop_dir_creates_dir(self, tmp_config_dir):
        config = Config(base_dir=tmp_config_dir)
        d = config.desktop_dir("test-desktop")
        assert d.is_dir()
        assert d.name == "test-desktop"

    def test_getitem(self, tmp_config_dir):
        config = Config(base_dir=tmp_config_dir)
        assert config["image"] == config.image
        with pytest.raises(KeyError):
            _ = config["nonexistent_key"]
