# SPDX-FileCopyrightText: 2026 Jiri Vyskocil
# SPDX-License-Identifier: Apache-2.0

"""Taking a vault patch back out of a shared vendor config file.

Turning vault routing off for an agent must remove what terok wrote and
nothing the user wrote, in the file the user keeps editing.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from terok_util import yaml

from terok_executor.credentials.vault_config import (
    ConfigPatchError,
    VaultLocation,
    _apply_toml_patch,  # noqa: PLC2701
    _apply_yaml_patch,  # noqa: PLC2701
    _remove_records_from_config,  # noqa: PLC2701
    apply_shared_config_patches,
    snapshot_unrouted_config,
)
from terok_executor.roster import AgentRoster

_LOCATION = VaultLocation(url="http://vault", tls_url="", socket="/tmp/terok-testing/vault.sock")
_TABLE_PATCH = {
    "file": "config.toml",
    "toml_table": "providers",
    "toml_match": {"name": "mistral"},
    "toml_set": {"base_url": "{{ vault_url }}/v1"},
}


@pytest.fixture
def config(tmp_path: Path) -> Path:
    """The TOML file that terok and the user share."""
    return tmp_path / "config.toml"


def test_entry_terok_created_goes_with_its_table(config: Path) -> None:
    """A table that only ever held terok's entry leaves no empty shell behind."""
    config.write_text('theme = "dark"\n')
    records = _apply_toml_patch(config, _TABLE_PATCH, _LOCATION)
    assert tomllib.loads(config.read_text())["providers"][0]["base_url"] == "http://vault/v1"

    assert _remove_records_from_config(config, records)

    assert tomllib.loads(config.read_text()) == {"theme": "dark"}


def test_entry_of_the_user_only_loses_the_value_of_terok(config: Path) -> None:
    """The user's own entry stays, with the keys terok did not write."""
    config.write_text('[[providers]]\nname = "mistral"\nmodel = "large"\n')
    records = _apply_toml_patch(config, _TABLE_PATCH, _LOCATION)

    assert _remove_records_from_config(config, records)

    assert tomllib.loads(config.read_text()) == {
        "providers": [{"name": "mistral", "model": "large"}]
    }


def test_transparent_snapshot_preserves_user_endpoint_and_keys(config: Path) -> None:
    """Unmanaged settings are not a reason to clear the agent's provider table."""
    from tests.constants import EXAMPLE_PROVIDER_UPSTREAM

    config.write_text(
        '[[providers]]\nname = "mistral"\nmodel = "large"\n'
        f'base_url = "{EXAMPLE_PROVIDER_UPSTREAM}"\n'
    )
    patch = {**_TABLE_PATCH, "toml_set": {**_TABLE_PATCH["toml_set"], "model": "large"}}
    snapshot = snapshot_unrouted_config(config.parent, config.parent / "inputs", patch)
    assert snapshot.read_bytes() == config.read_bytes()


def test_transparent_snapshot_refuses_unsafe_source(config: Path) -> None:
    """A compromised task cannot make another task snapshot an arbitrary host file."""
    outside = config.parent / "other"
    outside.write_bytes(b"not vendor settings")
    config.symlink_to(outside)
    with pytest.raises(ConfigPatchError):
        snapshot_unrouted_config(config.parent, config.parent / "inputs", _TABLE_PATCH)


@pytest.mark.parametrize(
    "edited",
    [
        pytest.param(
            {"providers": [{"name": "mistral", "base_url": "https://mine.example"}]}, id="changed"
        ),
        pytest.param({"providers": [{"name": "other"}]}, id="entry-gone"),
        pytest.param({"providers": "none"}, id="table-replaced"),
    ],
)
def test_edits_of_the_user_after_the_patch_win(config: Path, edited: dict) -> None:
    """A value that is no longer terok's is left alone."""
    import tomli_w

    records = _apply_toml_patch(config, _TABLE_PATCH, _LOCATION)
    config.write_text(tomli_w.dumps(edited))

    assert _remove_records_from_config(config, records)

    assert tomllib.loads(config.read_text()) == edited


def test_yaml_values_are_removed_only_while_unchanged(tmp_path: Path) -> None:
    """YAML files follow the same rule for their top-level keys."""
    config = tmp_path / "config.yml"
    config.write_text("editor: vi\n")
    patch = {"file": "config.yml", "yaml_set": {"host": "{{ vault_url }}", "proto": "http"}}
    records = _apply_yaml_patch(config, patch, _LOCATION)
    config.write_text(config.read_text().replace("proto: http", "proto: https"))

    assert _remove_records_from_config(config, records)

    assert dict(yaml.load(config.read_text())) == {"editor": "vi", "proto": "https"}


@pytest.mark.parametrize(
    ("scope", "step", "message"),
    [
        ({"providers": frozenset({"codex"})}, "_write_patch", "Failed to apply .* for codex"),
        (
            {"providers": frozenset(), "disabled_providers": frozenset({"codex"})},
            "_remove_managed_patch_values",
            "Failed to remove .* for codex",
        ),
    ],
)
def test_unexpected_failure_names_the_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: dict, step: str, message: str
) -> None:
    """The launch is refused with an error that says whose config is affected."""

    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(f"terok_executor.credentials.vault_config.{step}", fail)
    roster = AgentRoster.shared()

    with pytest.raises(ConfigPatchError, match=message):
        apply_shared_config_patches(roster, tmp_path, **scope)
