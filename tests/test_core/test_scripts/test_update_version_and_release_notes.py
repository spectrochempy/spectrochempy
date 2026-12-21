"""
Tests for the RC-aware release notes machinery in
.github/workflows/scripts/update_version_and_release_notes.py.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[3] / ".github" / "workflows" / "scripts"
SCRIPT_PATH = SCRIPTS / "update_version_and_release_notes.py"
INDEX_TEMPLATE = Path(__file__).parents[3] / "docs" / "sources" / "index.rst.tmpl"

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("setuptools_scm") is None,
    reason="setuptools_scm not available in this environment",
)

_module = None


def load_module():
    global _module
    if _module is not None:
        return _module
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "update_version_and_release_notes", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec.loader.exec_module(module)
    _module = module
    return module


@pytest.fixture
def update_module():
    return load_module()


@pytest.fixture
def fake_whatsnew(update_module, tmp_path):
    update_module.WN = tmp_path
    for name in ("v0.12.8.rst", "v1.0.0rc1.rst", "v1.0.0.rst", "scripts-notes.rst"):
        (tmp_path / name).write_text("content", encoding="utf-8")
    return tmp_path


def test_release_index_includes_rc_notes(update_module, fake_whatsnew):
    (fake_whatsnew / "v1.5.0rc1.rst").write_text("first candidate\n")
    (fake_whatsnew / "v1.5.0rc2.rst").write_text("second candidate\n")
    (fake_whatsnew / "v1.5.0rc3.rst").write_text("future candidate\n")
    update_module._generate_release_index("1.5.0rc2")
    index = (fake_whatsnew / "index.rst").read_text(encoding="utf-8")
    assert "v1.5.0rc1" not in index
    assert "v1.5.0rc2" in index
    assert "v1.5.0rc3" not in index
    assert "v1.0.0rc1" not in index
    assert "v1.0.0" in index


@pytest.mark.parametrize("revision", ["1.5.0", "1.5.1.dev", "1.5.0rc2.dev"])
def test_stable_and_dev_indexes_hide_candidates(update_module, fake_whatsnew, revision):
    (fake_whatsnew / "v1.5.0rc1.rst").write_text("first candidate\n")
    update_module._generate_release_index(revision)
    index = (fake_whatsnew / "index.rst").read_text(encoding="utf-8")
    assert "rc1" not in index
    assert "v1.0.0" in index
    assert (fake_whatsnew / "v1.5.0rc1.rst").read_text() == "first candidate\n"


def test_final_notes_replace_candidates_in_index(update_module, fake_whatsnew):
    update_module._generate_release_index("1.0.0rc1")
    index = (fake_whatsnew / "index.rst").read_text(encoding="utf-8")
    assert "v1.0.0rc1" not in index
    assert "v1.0.0\n" in index


def test_dev_notes_stay_in_their_family_when_rc_entries_are_hidden(
    update_module, fake_whatsnew
):
    (fake_whatsnew / "v1.5.0rc1.rst").write_text("first candidate\n")
    update_module._generate_release_index("1.5.0rc2.dev")
    index = (fake_whatsnew / "index.rst").read_text(encoding="utf-8")
    current_family = index.split("Version 1.5\n", 1)[1].split("Version 1.0\n", 1)[0]
    assert "    latest\n" in current_family
    assert "rc1" not in index


def test_release_index_is_orphan(update_module, fake_whatsnew):
    update_module._generate_release_index("1.0.0rc1")
    index = (fake_whatsnew / "index.rst").read_text(encoding="utf-8")

    assert index.startswith(":orphan:\n\n.. _release:")


def test_release_notes_index_is_reachable_through_about_navigation():
    index_template = INDEX_TEMPLATE.read_text(encoding="utf-8")
    about_index = (INDEX_TEMPLATE.parent / "credits" / "index.rst").read_text(
        encoding="utf-8"
    )

    assert "\n    About <credits/index>\n" in index_template
    assert "\n    What's new </whatsnew/index>\n" in about_index
    assert "\n    whatsnew/latest\n" not in index_template
    assert "whatsnew/latest" not in about_index


def test_rc_version_keeps_rc_suffix_in_release_notes(update_module, tmp_path):
    # The "latest" note for a release candidate must be named v1.0.0rc1.rst
    notes = {
        "changelog.rst": "What's New in Revision {{ revision }}\n\nsome changes\n",
    }
    for name, content in notes.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    update_module.WN = tmp_path
    update_module.make_release_note_index("1.0.0rc1")
    assert (tmp_path / "v1.0.0rc1.rst").exists()
    assert not (tmp_path / "v1.0.0.rst").exists()


def test_final_release_notes_name(update_module, tmp_path):
    notes = {
        "changelog.rst": "What's New in Revision {{ revision }}\n\nsome changes\n",
    }
    for name, content in notes.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    update_module.WN = tmp_path
    update_module.make_release_note_index("1.0.0")
    assert (tmp_path / "v1.0.0.rst").exists()


def test_final_release_consolidates_release_candidate_notes(update_module, tmp_path):
    update_module.WN = tmp_path

    def changelog(change):
        return update_module._get_changelog_template().replace(
            ".. Add here new bug fixes (do not delete this comment)",
            f".. Add here new bug fixes (do not delete this comment)\n\n- {change}",
        )

    (tmp_path / "changelog.rst").write_text(
        changelog("Fixed the first candidate issue."),
        encoding="utf-8",
    )
    update_module.make_release_note_index("1.0.0rc1")

    (tmp_path / "changelog.rst").write_text(
        changelog("Fixed the second candidate issue."),
        encoding="utf-8",
    )
    update_module.make_release_note_index("1.0.0rc2")

    # Preparing the final release immediately after RC2 starts from the empty
    # changelog template, but its notes must still describe the complete cycle.
    update_module.make_release_note_index("1.0.0")

    final = (tmp_path / "v1.0.0.rst").read_text(encoding="utf-8")
    candidate = (tmp_path / "v1.0.0rc2.rst").read_text(encoding="utf-8")
    assert candidate.count("Fixed the first candidate issue.") == 1
    assert candidate.count("Fixed the second candidate issue.") == 1
    assert final.count("Fixed the first candidate issue.") == 1
    assert final.count("Fixed the second candidate issue.") == 1
    assert "Fixed the first candidate issue." in final
    assert "Fixed the second candidate issue." in final
    assert "1.0.0rc1" not in final
    assert "1.0.0rc2" not in final
    assert final.count("Bug Fixes\n~~~~~~~~~") == 1
    index = (tmp_path / "index.rst").read_text(encoding="utf-8")
    assert "v1.0.0\n" in index
    assert "rc1" not in index
    assert "rc2" not in index

    assert "Fixed the first candidate issue." in (tmp_path / "v1.0.0rc1.rst").read_text(
        encoding="utf-8"
    )
    assert "Fixed the second candidate issue." in (
        tmp_path / "v1.0.0rc2.rst"
    ).read_text(encoding="utf-8")


def test_cumulative_candidates_do_not_duplicate_history(update_module, tmp_path):
    update_module.WN = tmp_path

    def write_change(text):
        template = update_module._get_changelog_template()
        (tmp_path / "changelog.rst").write_text(
            template.replace(
                ".. Add here new bug fixes (do not delete this comment)",
                ".. Add here new bug fixes (do not delete this comment)\n\n- " + text,
            )
        )

    for number in (1, 2, 3):
        write_change(f"Candidate {number} fix (:pr:`{number}`).")
        update_module.make_release_note_index(f"1.5.0rc{number}")
        notes = (tmp_path / f"v1.5.0rc{number}.rst").read_text()
        for previous in range(1, number + 1):
            assert notes.count(f"Candidate {previous} fix") == 1
        index = (tmp_path / "index.rst").read_text()
        assert f"    v1.5.0rc{number}\n" in index
        for previous in range(1, number):
            assert f"    v1.5.0rc{previous}\n" not in index
        update_module.make_release_note_index(f"1.5.0rc{number}")
        assert (tmp_path / f"v1.5.0rc{number}.rst").read_text() == notes

    write_change("Final fix (:issue:`4`).")
    update_module.make_release_note_index("1.5.0")
    final = (tmp_path / "v1.5.0.rst").read_text()
    for number in (1, 2, 3):
        assert final.count(f"Candidate {number} fix") == 1
    assert final.count("Final fix") == 1
    assert "rc" not in (tmp_path / "index.rst").read_text()
    update_module.make_release_note_index("1.5.0")
    assert (tmp_path / "v1.5.0.rst").read_text() == final
    write_change("Additional final fix (:issue:`5`).")
    update_module.make_release_note_index("1.5.0")
    updated = (tmp_path / "v1.5.0.rst").read_text()
    assert updated.count("Final fix (:issue:`4`).") == 1
    assert updated.count("Additional final fix") == 1
    for number in (1, 2, 3):
        assert updated.count(f"Candidate {number} fix") == 1


@pytest.mark.parametrize("revision", ["1.5.0rc3", "1.5.0rc3.dev"])
def test_cumulative_notes_preserve_legacy_deltas_and_exclude_future_cycles(
    update_module, tmp_path, revision
):
    update_module.WN = tmp_path

    def notes(version, change):
        return f"Version {version}\n\nBug Fixes\n~~~~~~~~~\n\n- {change}\n"

    (tmp_path / "v1.5.0rc1.rst").write_text(notes("1.5.0rc1", "First legacy fix."))
    (tmp_path / "v1.5.0rc2.rst").write_text(notes("1.5.0rc2", "Second legacy fix."))
    (tmp_path / "v1.5.0rc4.rst").write_text(notes("1.5.0rc4", "Future fix."))
    (tmp_path / "v1.6.0rc1.rst").write_text(notes("1.6.0rc1", "Other cycle fix."))
    result = update_module._make_cumulative_release_notes(
        revision, notes(revision, "Current fix.")
    )
    assert result.count("First legacy fix.") == 1
    assert result.count("Second legacy fix.") == 1
    assert result.count("Current fix.") == 1
    assert "Future fix." not in result
    assert "Other cycle fix." not in result


@pytest.mark.parametrize("revision", ["unreleased", "1.5.0rc3.dev", "1.5.0rc3.dev4"])
def test_dev_notes_include_hidden_candidates_without_resetting_changelog(
    update_module, tmp_path, monkeypatch, revision
):
    update_module.WN = tmp_path
    monkeypatch.setattr(update_module, "gitversion", "1.5.0rc3.dev4")

    def write_change(change):
        content = update_module._get_changelog_template().replace(
            ".. Add here new bug fixes (do not delete this comment)",
            f".. Add here new bug fixes (do not delete this comment)\n\n- {change}",
        )
        (tmp_path / "changelog.rst").write_text(content)
        return content

    for number in (1, 2):
        write_change(f"Candidate {number} fix (:pr:`{number}`).")
        update_module.make_release_note_index(f"1.5.0rc{number}")
    archives = {p.name: p.read_bytes() for p in tmp_path.glob("v*.rst")}
    unreleased = write_change("Development fix (:issue:`3`).")
    update_module.make_release_note_index(revision)
    latest = (tmp_path / "latest.rst").read_text()
    for change in ("Candidate 1 fix", "Candidate 2 fix", "Development fix"):
        assert latest.count(change) == 1
    assert "This development version consolidates" in latest
    assert latest.count("Bug Fixes\n~~~~~~~~~") == 1
    assert "    latest\n" in (tmp_path / "index.rst").read_text()
    assert "    v1.5.0rc" not in (tmp_path / "index.rst").read_text()
    assert (tmp_path / "changelog.rst").read_text() == unreleased
    for name, content in archives.items():
        assert (tmp_path / name).read_bytes() == content
    update_module.make_release_note_index(revision)
    assert (tmp_path / "latest.rst").read_text() == latest


def test_dev_notes_after_final_do_not_repeat_the_released_cycle(
    update_module, tmp_path, monkeypatch
):
    update_module.WN = tmp_path
    monkeypatch.setattr(update_module, "gitversion", "1.5.0rc3.dev4")
    template = update_module._get_changelog_template()
    (tmp_path / "changelog.rst").write_text(
        template.replace(
            ".. Add here new bug fixes (do not delete this comment)",
            ".. Add here new bug fixes (do not delete this comment)\n\n- Released fix.",
        )
    )
    update_module.make_release_note_index("1.5.0rc1")
    update_module.make_release_note_index("1.5.0")
    (tmp_path / "changelog.rst").write_text(
        template.replace(
            ".. Add here new bug fixes (do not delete this comment)",
            ".. Add here new bug fixes (do not delete this comment)\n\n- Next patch fix.",
        )
    )
    update_module.make_release_note_index("unreleased")
    latest = (tmp_path / "latest.rst").read_text()
    assert "1.5.1.dev" in latest
    assert "Next patch fix." in latest
    assert "Released fix." not in latest
    assert "consolidates" not in latest
    assert "    v1.5.0\n" in (tmp_path / "index.rst").read_text()


def test_shared_helper_release_notes_name():
    from release_version import release_notes_name

    assert release_notes_name("1.0.0rc1") == "v1.0.0rc1.rst"
    assert release_notes_name("1.0.0") == "v1.0.0.rst"


@pytest.mark.parametrize(
    ("gitversion", "prepared", "expected"),
    [
        ("0.12.9.dev0", "1.0.0rc1", "1.0.0rc2.dev"),
        ("1.0.0rc2.dev4", "1.0.0rc1", "1.0.0rc2.dev"),
        ("1.0.0rc2.dev4", "1.0.0rc2", "1.0.0rc3.dev"),
        ("1.0.0rc3.dev2", "1.0.0rc1", "1.0.0rc3.dev"),
        ("1.0.0rc2.dev0", "1.0.0", "1.0.1.dev"),
        ("0.12.9.dev0", "0.12.8", "0.12.9.dev"),
    ],
)
def test_unreleased_notes_follow_prepared_release(
    update_module, tmp_path, monkeypatch, gitversion, prepared, expected
):
    monkeypatch.setattr(update_module, "WN", tmp_path)
    monkeypatch.setattr(update_module, "gitversion", gitversion)
    changelog = "What's New in Revision {{ revision }}\n\npending fix\n"
    (tmp_path / "changelog.rst").write_text(changelog, encoding="utf-8")
    release_note = tmp_path / f"v{prepared}.rst"
    release_note.write_text("frozen release notes\n", encoding="utf-8")
    (tmp_path / "v0.1.0.rst").write_text("older release\n", encoding="utf-8")

    update_module.make_release_note_index("unreleased")
    latest = (tmp_path / "latest.rst").read_text(encoding="utf-8")
    index = (tmp_path / "index.rst").read_text(encoding="utf-8")
    assert f"What's New in Revision {expected}\n" in latest
    assert "pending fix" in latest
    assert "    latest\n" in index
    assert release_note.read_text(encoding="utf-8") == "frozen release notes\n"
    assert (tmp_path / "changelog.rst").read_text(encoding="utf-8") == changelog

    update_module.make_release_note_index("unreleased")
    assert (tmp_path / "latest.rst").read_text(encoding="utf-8") == latest
    assert (tmp_path / "index.rst").read_text(encoding="utf-8") == index


def test_final_notes_consolidate_chronological_headings(update_module, tmp_path):
    update_module.WN = tmp_path
    (tmp_path / "v1.5.0rc3.rst").write_text(
        "Header\n\n.. cumulative-release-notes: 1.5.0\n\n"
        "New Features\n~~~~~~~~~~~~\n\n"
        "Fitting\n^^^^^^^\n\n- Existing fitting feature.\n\n"
        "Additional changes in 1.5.0rc2\n^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n\n"
        "- First later feature.\n\n"
        "Plotting\n^^^^^^^^\n\n- Plotting feature.\n\n"
        "Additional changes in 1.5.0rc3\n^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^\n\n"
        "- Second later feature.\n"
    )
    template = update_module._get_changelog_template()
    (tmp_path / "changelog.rst").write_text(template)
    update_module.make_release_note_index("1.5.0")
    final = (tmp_path / "v1.5.0.rst").read_text()
    assert "Fitting\n^^^^^^^" in final
    plotting = final.split("Plotting\n^^^^^^^^", 1)[1].split("Other changes", 1)[0]
    assert "Plotting feature." in plotting
    assert "First later feature." not in plotting
    assert "Second later feature." not in plotting
    assert final.count("Other changes\n^^^^^^^^^^^^^") == 1
    assert "Additional changes in" not in final
    assert "release-candidate cycle" not in final
    assert "1.5.0rc" not in final
    for entry in (
        "Existing fitting feature",
        "First later feature",
        "Second later feature",
    ):
        assert final.count(entry) == 1
    update_module.make_release_note_index("1.5.0")
    assert (tmp_path / "v1.5.0.rst").read_text() == final
    assert "v1.5.0rc3" not in (tmp_path / "index.rst").read_text()
    assert (tmp_path / "v1.5.0rc3.rst").exists()
