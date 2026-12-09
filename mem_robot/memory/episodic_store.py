"""Vision-only structured episodic ledger for events, entities, and induced rules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any


@dataclass
class EpisodicEvent:
    """One timestamped visual event observed by the VLM reasoner."""

    t_start_s: float
    t_end_s: float
    zone_id: str
    summary: str
    frame_ids: list[int] = field(default_factory=list)


@dataclass
class EntityNote:
    """Persistent vision-only note about an observed object or entity."""

    label: str
    origin_zone: str = ""
    origin_container: str = ""
    observation_count: int = 1
    last_seen_t_s: float = 0.0
    notes: str = ""


@dataclass
class InducedRule:
    """Task or sorting rule inferred solely from visual demonstration frames."""

    rule_text: str
    source_demo_id: str = ""
    confidence: float = 1.0


def _safe_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int | None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


class EpisodicStore:
    """Deduplicating ledger of VLM-written episodic events, entities, and rules."""

    def __init__(self) -> None:
        self._events: list[EpisodicEvent] = []
        self._event_keys: set[tuple[float, float, str, str]] = set()
        self._entities: dict[str, EntityNote] = {}
        self._rules: dict[str, InducedRule] = {}

    def clear(self) -> None:
        """Reset all stored episodic entries."""
        self._events.clear()
        self._event_keys.clear()
        self._entities.clear()
        self._rules.clear()

    def _upsert_event(self, item: dict[str, Any], current_t_s: float) -> None:
        summary = str(item.get("summary") or "").strip()
        if not summary:
            return
        t0 = _safe_float(item.get("t_start_s"), current_t_s)
        t1 = _safe_float(item.get("t_end_s"), t0)
        t_start, t_end = min(t0, t1), max(t0, t1)
        zone_id = str(item.get("zone_id") or "table").strip() or "table"
        raw_fids = item.get("frame_ids")
        frame_ids = (
            [int(f) for f in raw_fids if isinstance(f, (int, float)) and not isinstance(f, bool)]
            if isinstance(raw_fids, (list, tuple))
            else []
        )

        key = (round(t_start, 2), round(t_end, 2), zone_id.lower(), summary.lower())
        if key in self._event_keys:
            if frame_ids:
                for ev in self._events:
                    ev_key = (round(ev.t_start_s, 2), round(ev.t_end_s, 2), ev.zone_id.lower(), ev.summary.lower())
                    if ev_key == key:
                        ev.frame_ids = sorted(set(ev.frame_ids) | set(frame_ids))
                        break
            return

        self._event_keys.add(key)
        self._events.append(
            EpisodicEvent(
                t_start_s=t_start,
                t_end_s=t_end,
                zone_id=zone_id,
                summary=summary,
                frame_ids=frame_ids,
            )
        )

    def _upsert_entity(self, item: dict[str, Any], current_t_s: float) -> None:
        label = str(item.get("label") or "").strip()
        if not label:
            return
        key = label.lower()
        origin_zone = str(item.get("origin_zone") or "").strip()
        origin_container = str(item.get("origin_container") or "").strip()
        notes = str(item.get("notes") or "").strip()
        last_seen = _safe_float(item.get("last_seen_t_s"), float(current_t_s))
        parsed_count = _safe_int(item.get("observation_count"), None)

        existing = self._entities.get(key)
        if existing is None:
            count = max(0, parsed_count) if parsed_count is not None else 1
            self._entities[key] = EntityNote(
                label=label,
                origin_zone=origin_zone,
                origin_container=origin_container,
                observation_count=count,
                last_seen_t_s=last_seen,
                notes=notes,
            )
            return

        if origin_zone:
            existing.origin_zone = origin_zone
        if origin_container:
            existing.origin_container = origin_container
        if notes:
            existing.notes = notes
        if parsed_count is not None:
            existing.observation_count = max(0, parsed_count)
        existing.last_seen_t_s = max(existing.last_seen_t_s, last_seen)

    def _upsert_rule(self, item: dict[str, Any]) -> None:
        rule_text = str(item.get("rule_text") or "").strip()
        if not rule_text:
            return
        key = rule_text.lower()
        source_demo_id = str(item.get("source_demo_id") or "").strip()
        raw_conf = item.get("confidence")
        parsed_conf = _safe_float(raw_conf, 1.0) if raw_conf is not None else None
        confidence = max(0.0, min(1.0, parsed_conf)) if parsed_conf is not None else 1.0

        existing = self._rules.get(key)
        if existing is None:
            self._rules[key] = InducedRule(
                rule_text=rule_text,
                source_demo_id=source_demo_id,
                confidence=confidence,
            )
            return

        if source_demo_id:
            existing.source_demo_id = source_demo_id
        if parsed_conf is not None:
            existing.confidence = confidence

    def apply_updates(self, updates: dict[str, Any], *, current_t_s: float) -> None:
        """Apply incremental VLM memory updates with deduplicating upserts."""
        if not isinstance(updates, dict) or not updates:
            return

        events = updates.get("events")
        if isinstance(events, (list, tuple)):
            for item in events:
                if isinstance(item, dict):
                    self._upsert_event(item, current_t_s)

        entities = updates.get("entities")
        if isinstance(entities, (list, tuple)):
            for item in entities:
                if isinstance(item, dict):
                    self._upsert_entity(item, current_t_s)

        rules = updates.get("rules")
        if isinstance(rules, (list, tuple)):
            for item in rules:
                if isinstance(item, dict):
                    self._upsert_rule(item)

    def to_prompt_dict(self, max_events: int = 16, max_entities: int = 12) -> dict[str, Any]:
        """Return a bounded JSON-serializable view of episodic memory for prompts."""
        events = self._events[-max_events:] if max_events > 0 else []
        entities_list = list(self._entities.values())
        entities = entities_list[-max_entities:] if max_entities > 0 else []
        return {
            "events": [asdict(ev) for ev in events],
            "entities": [asdict(ent) for ent in entities],
            "rules": [asdict(rule) for rule in self._rules.values()],
        }

    def to_json(self) -> str:
        """Serialize the complete episodic store state to JSON."""
        payload = {
            "events": [asdict(ev) for ev in self._events],
            "entities": [asdict(ent) for ent in self._entities.values()],
            "rules": [asdict(rule) for rule in self._rules.values()],
        }
        return json.dumps(payload, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> EpisodicStore:
        """Reconstruct an ``EpisodicStore`` instance from serialized JSON."""
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("EpisodicStore JSON payload must be a JSON object")
        store = cls()
        store.apply_updates(data, current_t_s=0.0)
        return store
