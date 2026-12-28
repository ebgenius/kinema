"""Development commands in tools/dev.py."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def dev():
    spec = importlib.util.spec_from_file_location("kinema_dev_tool", REPO_ROOT / "tools" / "dev.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def extension(dev, tmp_path, monkeypatch):
    """Keep both ends of a real link in the test's temporary directory."""
    config = tmp_path / "Blender config"
    source = tmp_path / "checkout"
    source.mkdir()
    monkeypatch.setattr(dev, "ADDON_SRC", source)
    monkeypatch.setattr(dev, "find_blender", lambda: Path("blender"))
    monkeypatch.setattr(dev, "blender_config_dir", lambda blender: config)
    monkeypatch.setattr(dev, "blender_version", lambda blender: "5.2")
    return config / "extensions" / dev.EXTENSION_REPO / "kinema"


class TestDevLink:
    def test_unlink_removes_only_the_link(self, dev, extension, capsys):
        source = dev.ADDON_SRC / "keep.py"
        source.write_text("original")
        assert dev.cmd_link(None) == 0
        if sys.platform == "win32":
            assert extension.is_junction()
        else:
            assert extension.is_symlink()
        assert (extension / source.name).samefile(source)
        assert dev.cmd_unlink(None) == 0
        assert not extension.exists()
        assert source.read_text() == "original"
        capsys.readouterr()
        assert dev.cmd_unlink(None) == 0
        assert "nothing linked" in capsys.readouterr().out

    def test_link_can_switch_checkouts(self, dev, extension, tmp_path, monkeypatch):
        old = dev.ADDON_SRC / "keep.py"
        old.touch()
        assert dev.cmd_link(None) == 0
        other = tmp_path / "other checkout"
        other.mkdir()
        monkeypatch.setattr(dev, "ADDON_SRC", other)
        assert dev.cmd_link(None) == 0
        assert extension.samefile(other)
        assert old.is_file()

    def test_unlink_removes_a_dangling_link(self, dev, extension):
        assert dev.cmd_link(None) == 0
        dev.ADDON_SRC.rmdir()
        assert dev.cmd_unlink(None) == 0
        with pytest.raises(FileNotFoundError):
            extension.lstat()

    def test_unlink_removes_an_installed_copy(self, dev, extension):
        extension.mkdir(parents=True)
        (extension / "installed.py").touch()
        assert dev.cmd_unlink(None) == 0
        assert not extension.exists()

    def test_an_unexpected_file_is_left_alone(self, dev, extension, capsys):
        extension.parent.mkdir(parents=True)
        extension.write_text("keep")
        with pytest.raises(SystemExit, match="Expected an extension"):
            dev.cmd_link(None)
        assert extension.read_text() == "keep"
        assert capsys.readouterr().out == ""

    def test_a_removal_that_does_nothing_is_not_success(self, dev, extension, monkeypatch, capsys):
        extension.mkdir(parents=True)
        monkeypatch.setattr(dev.shutil, "rmtree", lambda path: None)
        with pytest.raises(SystemExit, match="still exists"):
            dev.cmd_unlink(None)
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize("command", ["cmd_link", "cmd_unlink"])
    def test_a_failed_removal_stops_the_command(self, dev, extension, command, monkeypatch, capsys):
        extension.mkdir(parents=True)

        def locked(path):
            raise PermissionError("locked")

        monkeypatch.setattr(dev.shutil, "rmtree", locked)
        with pytest.raises(SystemExit, match="locked"):
            getattr(dev, command)(None)
        assert extension.is_dir()
        assert capsys.readouterr().out == ""


class FakeBlender:
    """A started process that runs until it is waited for, or stopped."""

    def __init__(self, cmd, env, stdout, stderr, interrupt=False):
        self.log, self.interrupt = stdout, interrupt
        self.code, self.stopped = None, False

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        if self.interrupt and not self.stopped:
            raise KeyboardInterrupt
        if self.code is None:
            self.code = 0
        return self.code

    def terminate(self):
        self.stopped, self.code = True, 1

    kill = terminate


def _starter(monkeypatch, dev, fail_at=None, interrupt_at=None):
    started = []
    opened = _opened(monkeypatch)

    def popen(cmd, env, stdout, stderr):
        if len(started) == fail_at:
            raise OSError("no Blender here")
        process = FakeBlender(cmd, env, stdout, stderr, interrupt=len(started) == interrupt_at)
        started.append(process)
        return process

    monkeypatch.setattr(dev.subprocess, "Popen", popen)
    return started, opened


def _opened(monkeypatch):
    """Every file opened through a Path from here on, to see each log closed."""
    files, real = [], Path.open

    def record(self, *args, **kwargs):
        handle = real(self, *args, **kwargs)
        files.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", record)
    return files


class TestRunningShares:
    def test_all_run_to_the_end_and_their_logs_are_closed(self, dev, monkeypatch, tmp_path):
        started, opened = _starter(monkeypatch, dev)
        assert dev._run_shares(["blender"], 3, tmp_path, lambda i: {}) == [0, 0, 0]
        assert not any(p.stopped for p in started)
        assert len(opened) == 3 and all(f.closed for f in opened)

    def test_one_failing_to_start_stops_those_already_running(self, dev, monkeypatch, tmp_path):
        started, opened = _starter(monkeypatch, dev, fail_at=2)
        with pytest.raises(OSError):
            dev._run_shares(["blender"], 4, tmp_path, lambda i: {})
        assert len(started) == 2
        assert all(p.stopped for p in started), "left running"
        assert len(opened) == 3, "the one that failed to start had its log opened"
        assert all(f.closed for f in opened)

    def test_an_interrupted_wait_stops_them_all(self, dev, monkeypatch, tmp_path):
        started, opened = _starter(monkeypatch, dev, interrupt_at=0)
        with pytest.raises(KeyboardInterrupt):
            dev._run_shares(["blender"], 3, tmp_path, lambda i: {})
        assert all(p.stopped for p in started), "left running"
        assert all(f.closed for f in opened)

    def test_one_that_will_not_stop_is_killed(self, dev, monkeypatch, tmp_path):
        started, _ = _starter(monkeypatch, dev, fail_at=1)

        def deaf(timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("blender", timeout)
            return 1

        killed = []
        monkeypatch.setattr(FakeBlender, "terminate", lambda self: None)
        monkeypatch.setattr(FakeBlender, "kill", lambda self: killed.append(self))
        monkeypatch.setattr(FakeBlender, "wait", lambda self, timeout=None: deaf(timeout))
        with pytest.raises(OSError):
            dev._run_shares(["blender"], 2, tmp_path, lambda i: {})
        assert killed == started


def _part(times, whole=True):
    return {"whole": whole, "collected": ["a", "b", "c"], "times": times}


class TestMergingDurations:
    RECORDED = {"a": 1.0, "c": 4.0, "gone": 9.0}

    def test_the_whole_suite_drops_a_test_that_is_gone(self, dev):
        merged = dev._merged_durations(self.RECORDED, [_part({"a": 2.0}), _part({"b": 3.0})])
        assert merged == {"a": 2.0, "b": 3.0, "c": 4.0}

    def test_part_of_it_or_a_failed_import_keeps_the_rest(self, dev):
        """Either way a process says it didn't collect the whole suite."""
        parts = [_part({"a": 2.0}), _part({"b": 3.0}, whole=False)]
        merged = dev._merged_durations(self.RECORDED, parts)
        assert merged == {"a": 2.0, "b": 3.0, "c": 4.0, "gone": 9.0}

    def test_a_report_that_cannot_be_read_keeps_the_rest(self, dev):
        merged = dev._merged_durations(self.RECORDED, [_part({"a": 2.0}), None])
        assert merged["gone"] == 9.0

    def test_no_process_reporting_drops_nothing(self, dev):
        assert dev._merged_durations({"a": 1.0}, []) == {"a": 1.0}

    @pytest.mark.parametrize("recorded", [None, [], "x", {"a": "slow", "b": None}])
    def test_a_bad_file_is_written_over_with_the_times_measured(self, dev, recorded):
        assert dev._merged_durations(recorded, [_part({"a": 2.0})]) == {"a": 2.0}

    def test_a_file_cut_short_reads_as_none(self, dev, tmp_path):
        path = tmp_path / "durations.json"
        path.write_text('{"a": 1.', encoding="utf-8")
        assert dev._read_json(path) is None
        assert dev._read_json(tmp_path / "missing.json") is None


class TestReports:
    def test_a_process_that_wrote_none_is_none(self, dev, tmp_path):
        (tmp_path / "durations-0.json").write_text('{"whole": true}', encoding="utf-8")
        assert dev._reports(tmp_path, 2) == [{"whole": True}, None]


class TestSummary:
    @pytest.mark.parametrize(
        ("log", "summary"),
        [
            ("..\n1 failed, 3 passed in 2s\n", "1 failed, 3 passed in 2s"),
            ("[kinema-test] pytest -q\n\n26 deselected in 0.02s\n", "26 deselected in 0.02s"),
            ("Blender quit\n", "no summary: see its log"),
        ],
    )
    def test_each_share_says_what_it_ran(self, dev, log, summary):
        assert dev._summary(log) == summary


class TestExitCode:
    @pytest.mark.parametrize(
        ("codes", "code"),
        [
            ([0, 0], 0),
            ([5, 1], 1),  # an empty share first never hides a failed one
            ([1, 5], 1),
            ([0, 5], 0),  # nor counts as one
            ([5, 5], 5),  # every share empty: nothing was collected
            ([0, 2, 1], 2),
        ],
    )
    def test_an_empty_share_neither_fails_the_run_nor_hides_a_failure(self, dev, codes, code):
        assert dev._exit_code(codes) == code


class TestShareEnv:
    def test_every_share_splits_by_the_same_copy(self, dev, tmp_path):
        snapshot = tmp_path / "durations.json"
        envs = [dev._share_env({"PATH": "x"}, i, 3, tmp_path, snapshot, False) for i in range(3)]
        assert [env["KINEMA_TEST_SHARD"] for env in envs] == ["0/3", "1/3", "2/3"]
        assert {env["KINEMA_TEST_DURATIONS"] for env in envs} == {str(snapshot)}
        assert all(env["PATH"] == "x" and "KINEMA_RECORD_DURATIONS" not in env for env in envs)

    def test_recording_each_reports_to_a_file_of_its_own(self, dev, tmp_path):
        env = dev._share_env({}, 1, 3, tmp_path, tmp_path / "d.json", True)
        assert env["KINEMA_RECORD_DURATIONS"] == str(tmp_path / "durations-1.json")


class TestSnapshot:
    def test_it_is_a_copy_the_file_changing_after_does_not_touch(self, dev, tmp_path, monkeypatch):
        source = tmp_path / "durations.json"
        source.write_text('{"a": 1.0}', encoding="utf-8")
        logs = tmp_path / "logs"
        logs.mkdir()
        monkeypatch.setattr(dev, "DURATIONS", source)
        snapshot = dev._snapshot_durations(logs)
        source.write_text('{"a": 9.0}', encoding="utf-8")
        assert snapshot.parent == logs
        assert dev._read_json(snapshot) == {"a": 1.0}

    def test_no_times_is_an_empty_copy(self, dev, tmp_path, monkeypatch):
        monkeypatch.setattr(dev, "DURATIONS", tmp_path / "missing.json")
        assert dev._read_json(dev._snapshot_durations(tmp_path)) == {}


class TestWritingDurations:
    def test_it_lands_whole_and_leaves_nothing_beside_it(self, dev, tmp_path):
        path = tmp_path / "durations.json"
        path.write_text('{"old": 1.0}', encoding="utf-8")
        dev._write_durations(path, {"a": 2.0})
        assert dev._read_json(path) == {"a": 2.0}
        assert [p.name for p in tmp_path.iterdir()] == ["durations.json"]

    def test_two_runs_write_files_of_their_own(self, dev, tmp_path, monkeypatch):
        """Each moves its own file over the times: not one another's, half written."""
        moved, real = [], dev.os.replace

        def replace(source, destination):
            moved.append(Path(source))
            real(source, destination)

        monkeypatch.setattr(dev.os, "replace", replace)
        path = tmp_path / "durations.json"
        dev._write_durations(path, {"a": 1.0})
        dev._write_durations(path, {"a": 2.0})
        assert moved[0] != moved[1]
        assert all(source.parent == tmp_path for source in moved), "beside it, to move"

    def test_it_keeps_the_mode_of_the_file_it_replaces(self, dev, tmp_path, monkeypatch):
        """mkstemp makes a file only its owner can read: moved over the times, it
        would take that mode with it."""
        given, real = [], dev.os.chmod

        def chmod(target, mode):
            given.append(mode)
            real(target, mode)

        monkeypatch.setattr(dev.os, "chmod", chmod)
        path = tmp_path / "durations.json"
        dev._write_durations(path, {"a": 1.0})
        path.write_text("{}", encoding="utf-8")
        before = path.stat().st_mode & 0o777
        dev._write_durations(path, {"a": 2.0})
        assert given == [0o644, before], "a new file is 644; one written over keeps its mode"

    def test_a_failed_write_leaves_the_times_and_no_file(self, dev, tmp_path, monkeypatch):
        path = tmp_path / "durations.json"
        path.write_text('{"old": 1.0}', encoding="utf-8")

        def refuse(source, destination):
            raise OSError("in use")

        monkeypatch.setattr(dev.os, "replace", refuse)
        with pytest.raises(OSError):
            dev._write_durations(path, {"a": 2.0})
        assert dev._read_json(path) == {"old": 1.0}
        assert [p.name for p in tmp_path.iterdir()] == ["durations.json"]


class TestFreeMemory:
    def test_a_v2_limit_less_what_it_uses(self, dev, tmp_path):
        (tmp_path / "memory.max").write_text(f"{8 * 2**30}\n", encoding="ascii")
        (tmp_path / "memory.current").write_text(f"{3 * 2**30}\n", encoding="ascii")
        assert dev._container_free_gb(tmp_path) == 5.0

    def test_no_v2_limit_is_none(self, dev, tmp_path):
        (tmp_path / "memory.max").write_text("max\n", encoding="ascii")
        assert dev._container_free_gb(tmp_path) is None

    def test_a_v1_limit_less_what_it_uses_and_its_none_is_none(self, dev, tmp_path):
        (tmp_path / "memory").mkdir()
        limit = tmp_path / "memory" / "memory.limit_in_bytes"
        limit.write_text(f"{12 * 2**30}\n", encoding="ascii")
        used = tmp_path / "memory" / "memory.usage_in_bytes"
        used.write_text(f"{2 * 2**30}\n", encoding="ascii")
        assert dev._container_free_gb(tmp_path) == 10.0
        limit.write_text("9223372036854771712\n", encoding="ascii")
        assert dev._container_free_gb(tmp_path) is None

    def test_no_control_group_is_none(self, dev, tmp_path):
        assert dev._container_free_gb(tmp_path) is None

    def test_what_linux_says_is_available(self, dev, tmp_path):
        meminfo = tmp_path / "meminfo"
        meminfo.write_text(
            "MemTotal:       65536000 kB\nMemFree:  1000 kB\nMemAvailable:   20971520 kB\n",
            encoding="ascii",
        )
        assert dev._available_gb(meminfo) == 20.0
        assert dev._available_gb(tmp_path / "missing") is None


class TestBuild:
    """#91: fetch_wheels.py said "Build with --split-platforms", and dev.py build
    refused the flag. Splitting is its default; the flag now says so explicitly."""

    def _built(self, dev, monkeypatch, *flags) -> list[str]:
        """The Blender command line ``dev.py build`` runs with ``flags``."""
        calls = []
        monkeypatch.setattr(dev, "preflight", lambda: None)
        monkeypatch.setattr(dev, "find_blender", lambda: Path("blender"))
        monkeypatch.setattr(dev.subprocess, "call", lambda cmd: calls.append(cmd) or 1)
        monkeypatch.setattr("sys.argv", ["dev.py", "build", *flags])
        assert dev.main() == 1
        return calls[0]

    def test_it_splits_by_platform_by_default(self, dev, monkeypatch):
        assert "--split-platforms" in self._built(dev, monkeypatch)

    def test_the_hint_s_flag_is_taken(self, dev, monkeypatch):
        assert "--split-platforms" in self._built(dev, monkeypatch, "--split-platforms")

    def test_single_builds_one_zip(self, dev, monkeypatch):
        assert "--split-platforms" not in self._built(dev, monkeypatch, "--single")

    def test_both_at_once_is_refused(self, dev, monkeypatch):
        with pytest.raises(SystemExit):
            self._built(dev, monkeypatch, "--single", "--split-platforms")

    def test_fetch_wheels_hint_is_a_command_that_runs(self):
        """The hint names dev.py build, which splits, rather than a bare flag."""
        hint = (REPO_ROOT / "tools" / "fetch_wheels.py").read_text(encoding="utf-8")
        assert "Build with --split-platforms" not in hint
        assert "tools/dev.py build" in hint
