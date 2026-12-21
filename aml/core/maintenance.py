"""Decay (soft forgetting) and retention (hard deletion). Run periodically, e.g. a k8s CronJob.

* Retention: a memory whose category *or* any PII tag has a retention period, and which is
  older than that period, is hard-deleted with a tombstone (reason ``retention``).
* Decay: an *episodic* memory whose effective importance (see ``retrieval.effective_importance``)
  has fallen below ``forget_threshold`` is archived: kept for the user's listing and export,
  excluded from retrieval, revived if the user mentions it again.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from aml.core.retrieval import effective_importance
from aml.core.write import ALL_STATUSES, Auditor, WritePipeline
from aml.domain import MaintenanceReport, MemoryKind, Status
from aml.observability import MAINTENANCE
from aml.ports import Clock, MemoryStore


@dataclass(frozen=True)
class RetentionPolicy:
    days: dict[str, int] = field(default_factory=dict)  # category or PII tag -> days
    forget_threshold: float = 0.12
    episodic_half_life_days: float = 45.0


class Maintenance:
    def __init__(self, store: MemoryStore, writer: WritePipeline, auditor: Auditor, clock: Clock,
                 policy: RetentionPolicy) -> None:
        self._store = store
        self._writer = writer
        self._audit = auditor
        self._clock = clock
        self.policy = policy

    def run(self) -> MaintenanceReport:
        now = self._clock.now()
        report = MaintenanceReport()
        for user_id in self._store.users():
            report.users += 1
            expired: list[str] = []
            for m in self._store.list_memories(user_id, ALL_STATUSES):
                limits = [self.policy.days[k] for k in [str(m.category), *m.pii_tags] if k in self.policy.days]
                if limits and (now - m.created_at).days >= min(limits):
                    expired.append(m.id)
                    continue
                if (m.status is Status.ACTIVE and m.kind is MemoryKind.EPISODIC
                        and effective_importance(m, now, self.policy.episodic_half_life_days)
                        < self.policy.forget_threshold):
                    m.status = Status.ARCHIVED
                    self._store.update(m)
                    self._audit.log(user_id, "memory.archived", "maintenance", m.id, reason="decay")
                    report.archived += 1
            if expired:
                report.deleted_retention += len(
                    self._writer.hard_delete(user_id, expired, reason="retention", actor="maintenance")
                )
        MAINTENANCE.labels(action="archived").inc(report.archived)
        MAINTENANCE.labels(action="deleted_retention").inc(report.deleted_retention)
        return report
