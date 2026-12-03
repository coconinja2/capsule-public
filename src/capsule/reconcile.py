from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Protocol

from .schemas import CompactionCapsule, ReconciliationIssue, ReconciliationResult


class EnvironmentAdapter(Protocol):
    def manifest(self) -> dict[str, Any]: ...
    def process_status(self, process_id: str) -> str | None: ...


class SafeFilesystemAdapter:
    """Read-only filesystem observation constrained to one resolved root."""

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace).resolve(strict=True)

    def _safe(self, path: Path) -> Path:
        resolved = path.resolve(strict=True)
        if resolved != self.workspace and self.workspace not in resolved.parents:
            raise PermissionError(f"path outside allowlisted workspace: {resolved}")
        return resolved

    def manifest(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for path in sorted(self.workspace.rglob("*")):
            if not path.is_file() or ".git" in path.parts:
                continue
            safe = self._safe(path)
            data = safe.read_bytes()
            result[str(safe.relative_to(self.workspace))] = {
                "size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                "modified_ns": safe.stat().st_mtime_ns,
            }
        return result

    def process_status(self, process_id: str) -> str | None:
        return None  # unavailable is deliberately not interpreted as stopped


class DictEnvironmentAdapter:
    """Deterministic environment for benchmarks."""

    def __init__(self, files: dict[str, Any] | None = None, processes: dict[str, str] | None = None) -> None:
        self.files = files or {}
        self.processes = processes or {}

    def manifest(self) -> dict[str, Any]:
        return dict(self.files)

    def process_status(self, process_id: str) -> str | None:
        return self.processes.get(process_id)


class Reconciler:
    def __init__(self, environment: EnvironmentAdapter) -> None:
        self.environment = environment

    def reconcile(self, capsule: CompactionCapsule, evidence: dict[str, Any], workspace_manifest: dict[str, Any]) -> ReconciliationResult:
        result = ReconciliationResult()
        current = self.environment.manifest()
        for path, remembered in workspace_manifest.items():
            if path not in current:
                result.issues.append(ReconciliationIssue(
                    issue_type="missing_file", severity="error", description=f"Remembered file is missing: {path}",
                    verified=True,
                ))
            elif current[path] != remembered:
                result.issues.append(ReconciliationIssue(
                    issue_type="modified_file", description=f"File changed since observation: {path}", verified=True,
                ))
        for path in current.keys() - workspace_manifest.keys():
            result.issues.append(ReconciliationIssue(
                issue_type="new_file", severity="info", description=f"New file observed: {path}", verified=True,
            ))
        for process in capsule.processes:
            process_id = str(process.metadata.get("process_id", process.record_id))
            actual = self.environment.process_status(process_id)
            if actual is None:
                result.unavailable_observations.append(f"process:{process_id}")
            elif actual != process.status:
                result.issues.append(ReconciliationIssue(
                    issue_type="stale_process", severity="error",
                    description=f"Process {process_id}: capsule={process.status}, environment={actual}",
                    record_id=process.record_id, verified=True,
                ))
                result.verified_corrections.append({"record_id": process.record_id, "status": actual})
        active_by_scope: dict[str, list[str]] = {}
        for constraint in capsule.constraints:
            if constraint.active:
                active_by_scope.setdefault(constraint.scope, []).append(constraint.record_id)
        for scope, ids in active_by_scope.items():
            if len(ids) > 1:
                result.issues.append(ReconciliationIssue(
                    issue_type="conflicting_constraints", severity="error",
                    description=f"Multiple active constraints in scope {scope}: {ids}", verified=False,
                ))
        return result

