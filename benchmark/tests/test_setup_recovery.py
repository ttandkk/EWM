"""Exercise early tool failures and recovery against real local Git repositories."""
import json
from pathlib import Path
import subprocess

import pytest

from piper_bench.deployment import setup


@pytest.fixture
def source_plan(tmp_path, monkeypatch):
    origin, prefix = tmp_path / "origin", tmp_path / "install"
    origin.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(origin), *args], text=True).strip()
    git("init", "-q")
    (origin / "tracked.txt").write_text("locked\n")
    git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "locked")
    commit = git("rev-parse", "HEAD")
    (origin / "tracked.txt").write_text("new upstream head\n")
    git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "newer")
    target = prefix / "sources/fixture"
    plan = dict(eula_required=False, prefix=str(prefix), lock_release="fixture", profile="writer",
                python=str(prefix / "envs/writer/bin/python"), requirements_sha256="fixture",
                sources=[dict(name="fixture", commit=commit, url=str(origin))], first_party_snapshots=[],
                commands=[["git", "clone", "--no-checkout", str(origin), str(target)],
                          ["git", "-C", str(target), "checkout", "--detach", commit]])
    original_run = setup.subprocess.run
    def run(command, **kwargs):
        if command == [plan["python"], "-m", "pip", "check"]:
            return subprocess.CompletedProcess(command, 0, "No broken requirements found.\n", "")
        return original_run(command, **kwargs)
    monkeypatch.setattr(setup.subprocess, "run", run)
    return plan, target


def mark_managed(plan):
    prefix = Path(plan["prefix"])
    prefix.mkdir(exist_ok=True)
    setup.write_json(prefix / ".piper-managed.json",
                     dict(schema_version=1, managed_by="piper-bench", release="fixture"))


@pytest.mark.parametrize("missing", ["git", "git-lfs"])
def test_missing_source_tool_fails_before_prefix_or_commands(source_plan, monkeypatch, missing):
    plan, target = source_plan
    which = setup.shutil.which
    monkeypatch.setattr(setup.shutil, "which", lambda name: None if name == missing else which(name))
    monkeypatch.setattr(setup, "_run", lambda *a, **k: pytest.fail("installation started before preflight"))
    with pytest.raises(ValueError, match="Missing required tool: " + missing):
        setup.install(plan)
    assert not target.parents[1].exists()


@pytest.mark.parametrize("failure", ["nonzero", "timeout", "empty"])
def test_broken_git_lfs_fails_before_prefix(source_plan, monkeypatch, failure):
    plan, target = source_plan
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/tools/" + name)
    def run(command, **kwargs):
        if command == ["git", "lfs", "version"]:
            if failure == "nonzero":
                raise subprocess.CalledProcessError(1, command)
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, 15)
            return subprocess.CompletedProcess(command, 0, "", "")
        return subprocess.CompletedProcess(command, 0, "git version fixture", "")
    monkeypatch.setattr(setup.subprocess, "run", run)
    with pytest.raises(ValueError, match="Required tool git-lfs"):
        setup.install(plan)
    assert not target.parents[1].exists()


def test_git_lfs_preflight_runs_actual_git_subcommand(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/tools/" + name)
    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["timeout"] == 15 and kwargs["check"]
        return subprocess.CompletedProcess(command, 0, "version fixture", "")
    monkeypatch.setattr(setup.subprocess, "run", run)
    setup.check_source_tools()
    assert calls == [["git", "--version"], ["git", "lfs", "version"]]


def test_dry_run_requires_no_git_or_prefix(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    prefix = tmp_path / "install"
    root = Path(__file__).resolve().parents[2]
    assert setup.main(["--profile", "writer", "--prefix", str(prefix), "--project-root", str(root), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "git-lfs" in plan["system_requirements"]
    assert not prefix.exists()


def test_empty_clone_can_resume_when_upstream_head_differs(source_plan, monkeypatch):
    plan, target = source_plan
    monkeypatch.setattr(setup, "check_source_tools", lambda: None)
    mark_managed(plan)
    subprocess.run(plan["commands"][0], check=True)
    assert setup.unpopulated_clone(target)
    assert setup.install(plan)["installed"]
    assert (target / "tracked.txt").read_text() == "locked\n"


@pytest.mark.parametrize("failure_point", ["clone", "checkout", "legacy"])
def test_failed_source_recovery_preserves_all_files_and_reclones(source_plan, monkeypatch, failure_point):
    plan, target = source_plan
    prefix = Path(plan["prefix"])
    monkeypatch.setattr(setup, "check_source_tools", lambda: None)
    original_run = setup._run
    if failure_point == "legacy":
        mark_managed(plan)
        subprocess.run(plan["commands"][0], check=True)
        (target / "partial.txt").write_text("part of a failed checkout")
    else:
        def fail(command, **kwargs):
            is_clone = command[:2] == ["git", "clone"]
            if failure_point == "clone" and is_clone:
                target.mkdir(parents=True)
                (target / "partial.txt").write_text("part of a failed clone")
                raise subprocess.CalledProcessError(128, command)
            if failure_point == "checkout" and "checkout" in command:
                # A failed checkout may leave an index as well as worktree files.
                original_run(command, **kwargs)
                (target / "partial.txt").write_text("part of a failed checkout")
                raise subprocess.CalledProcessError(128, command)
            return original_run(command, **kwargs)
        monkeypatch.setattr(setup, "_run", fail)
        with pytest.raises(ValueError, match="--recover-source fixture"):
            setup.install(plan)
        report = json.loads((prefix / "setup-writer.json").read_text())
        assert report["installed"] is False and report["returncode"] == 128
        monkeypatch.setattr(setup, "_run", original_run)
    (target / "user-notes.txt").write_text("preserve my notes\n")
    saved = {p.relative_to(target): p.read_bytes() for p in target.rglob("*") if p.is_file()}
    # Failure is reported before any pip/download command is run on retry.
    with monkeypatch.context() as m:
        m.setattr(setup, "_run", lambda *a, **k: pytest.fail("retry started before inspecting sources"))
        with pytest.raises(ValueError, match="--recover-source fixture"):
            setup.install(plan)
    assert setup.install(plan, recover_sources=["fixture"])["installed"]
    backup, = (prefix / "source-recovery").iterdir()
    assert {p.relative_to(backup / "source"): p.read_bytes() for p in (backup / "source").rglob("*") if p.is_file()} == saved
    record = json.loads((backup / "recovery.json").read_text())
    assert record["original_path"] == str(target)
    assert (target / "tracked.txt").read_text() == "locked\n"
    assert not (target / "user-notes.txt").exists()
    assert json.loads((prefix / ".source-state/fixture.json").read_text())["phase"] == "ready"
    # Re-running the same recovery command is safe and makes no extra backup.
    assert setup.install(plan, recover_sources=["fixture"])["installed"]
    assert len(list((prefix / "source-recovery").iterdir())) == 1


@pytest.mark.parametrize("change", ["tracked", "origin", "revision"])
def test_recovery_does_not_override_completed_source_protection(source_plan, monkeypatch, change):
    plan, target = source_plan
    monkeypatch.setattr(setup, "check_source_tools", lambda: None)
    setup.install(plan)
    if change == "tracked":
        (target / "tracked.txt").write_text("user edit")
        error = "unrecognized changes"
    elif change == "origin":
        subprocess.run(["git", "-C", str(target), "remote", "set-url", "origin", "unexpected"], check=True)
        error = "origin differs"
    else:
        subprocess.run(["git", "-C", str(target), "checkout", "--detach", "origin/HEAD"], check=True)
        error = "revision differs"
    before = (target / "tracked.txt").read_bytes()
    with pytest.raises(ValueError, match=error):
        setup.install(plan, recover_sources=["fixture"])
    assert (target / "tracked.txt").read_bytes() == before
    assert not (target.parents[1] / "source-recovery").exists()


def test_unknown_recovery_source_creates_nothing(source_plan):
    plan, target = source_plan
    with pytest.raises(ValueError, match="Unknown recovery source"):
        setup.install(plan, recover_sources=["typo"])
    assert not target.parents[1].exists()


@pytest.mark.parametrize("directory", ["sources", ".source-state", "source-recovery"])
def test_source_recovery_refuses_symlink_escape(source_plan, monkeypatch, tmp_path, directory):
    plan, target = source_plan
    monkeypatch.setattr(setup, "check_source_tools", lambda: None)
    mark_managed(plan)
    outside = tmp_path / "outside"
    outside.mkdir()
    (Path(plan["prefix"]) / directory).symlink_to(outside, target_is_directory=True)
    if directory == "source-recovery":
        subprocess.run(plan["commands"][0], check=True)
        (target / "partial.txt").write_text("keep me")
    with pytest.raises(ValueError, match="escapes installation prefix"):
        setup.install(plan, recover_sources=["fixture"])
    assert not list(outside.iterdir())
    if directory == "source-recovery":
        assert (target / "partial.txt").read_text() == "keep me"


def test_real_required_lfs_filter_failure_can_be_recovered(source_plan, monkeypatch):
    plan, target = source_plan
    monkeypatch.setattr(setup, "check_source_tools", lambda: None)
    original_run = setup._run
    def install_broken_filter(command, **kwargs):
        result = original_run(command, **kwargs)
        if command[:2] == ["git", "clone"]:
            (target / ".git/info/attributes").write_text("tracked.txt filter=lfs\n")
            for key, value in (("filter.lfs.required", "true"),
                               ("filter.lfs.process", str(target / "missing-git-lfs") + " filter-process")):
                subprocess.run(["git", "-C", str(target), "config", key, value], check=True)
        return result
    monkeypatch.setattr(setup, "_run", install_broken_filter)
    with pytest.raises(ValueError, match="Source command failed.*--recover-source fixture"):
        setup.install(plan)
    monkeypatch.setattr(setup, "_run", original_run)
    with monkeypatch.context() as m:
        m.setattr(setup, "_run", lambda *a, **k: pytest.fail("failed filter retried before recovery"))
        with pytest.raises(ValueError, match="--recover-source fixture"):
            setup.install(plan)
    assert setup.install(plan, recover_sources=["fixture"])["installed"]
    assert (target / "tracked.txt").read_text() == "locked\n"
    backup, = (Path(plan["prefix"]) / "source-recovery").iterdir()
    assert (backup / "source/.git/info/attributes").read_text() == "tracked.txt filter=lfs\n"
