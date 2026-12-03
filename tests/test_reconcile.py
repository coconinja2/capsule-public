from pathlib import Path

import pytest

from capsule.reconcile import DictEnvironmentAdapter, Reconciler, SafeFilesystemAdapter
from capsule.schemas import CompactionCapsule, MemoryRecord


def test_stale_process_is_verified_but_unavailable_is_not_false():
    capsule = CompactionCapsule(processes=[MemoryRecord(record_id="worker", content="worker", kind="process", status="active", metadata={"process_id": "p1"})])
    stale = Reconciler(DictEnvironmentAdapter(processes={"p1": "failed"})).reconcile(capsule, {}, {})
    assert stale.issues[0].issue_type == "stale_process"
    assert stale.verified_corrections[0]["status"] == "failed"
    unavailable = Reconciler(DictEnvironmentAdapter()).reconcile(capsule, {}, {})
    assert not unavailable.issues
    assert unavailable.unavailable_observations == ["process:p1"]


def test_filesystem_adapter_only_observes_allowlisted_root(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello")
    adapter = SafeFilesystemAdapter(tmp_path)
    manifest = adapter.manifest()
    assert manifest["a.txt"]["size"] == 5
    with pytest.raises(PermissionError):
        adapter._safe(Path("/"))


def test_modified_and_missing_files_are_detected():
    remembered = {"same": {"v": 1}, "gone": {"v": 1}}
    result = Reconciler(DictEnvironmentAdapter(files={"same": {"v": 2}, "new": {"v": 1}})).reconcile(CompactionCapsule(), {}, remembered)
    assert {issue.issue_type for issue in result.issues} == {"modified_file", "missing_file", "new_file"}

