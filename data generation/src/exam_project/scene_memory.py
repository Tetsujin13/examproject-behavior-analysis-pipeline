from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Literal, Tuple

Role = Literal["user", "assistant"]

# The DM will append this at end of response:
SCENE_META_EXTRACT_RE = re.compile(
    r"SCENE_META_JSON_START\s*(\{.*?\})\s*SCENE_META_JSON_END",
    re.DOTALL,
)

SCENE_META_STRIP_RE = re.compile(
    r"SCENE_META_JSON_START.*?SCENE_META_JSON_END",
    re.DOTALL,
)

DEFAULT_ENTITIES: Dict[str, List[str]] = {"npcs": [], "places": [], "items": [], "quests": []}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _append_jsonl(path: Path, record: dict) -> None:
    _ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_scene_meta(text: str) -> Optional[dict]:
    """Extract the FIRST SCENE_META JSON object found (if present)."""
    m = SCENE_META_EXTRACT_RE.search(text or "")
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def strip_scene_meta(text: str) -> str:
    """Remove ALL SCENE_META blocks before showing the response to the user."""
    return SCENE_META_STRIP_RE.sub("", text or "").strip()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class Scene:
    scene_id: str
    scene_type: str
    title: str
    start_event_id: str
    start_timestamp: str
    last_event_id: str
    last_timestamp: str
    last_meta: Optional[dict] = None  # last observed scene meta


@dataclass
class SceneRecord:
    session_id: str
    scene_id: str
    scene_type: str
    title: str
    start_event_id: str
    end_event_id: str
    start_timestamp: str
    end_timestamp: str
    summary_bullets: List[str]
    labels: List[str]
    entities: Dict[str, List[str]]


class AuditTrail:
    """
    Writes:
      - events.jsonl: every user+assistant message (audit trail)
      - scenes.jsonl: one record per ended scene (index)
    """

    def __init__(self, session_id: str, base_dir: Path):
        self.session_id = session_id
        self.base_dir = base_dir / "sessions" / session_id
        self.events_path = self.base_dir / "events.jsonl"
        self.scenes_path = self.base_dir / "scenes.jsonl"

    def log_event(
        self,
        scene_id: str,
        role: Role,
        text: str,
        meta: Optional[dict] = None,
    ) -> dict:
        record = {
            "session_id": self.session_id,
            "event_id": new_id("e"),
            "scene_id": scene_id,
            "timestamp": _now_iso(),
            "role": role,
            "text": text,
            "meta": meta or {},
        }
        _append_jsonl(self.events_path, record)
        return record

    def log_scene_end(self, record: SceneRecord) -> None:
        _append_jsonl(self.scenes_path, asdict(record))


class SceneManager:
    """
    In-memory scene tracking for a session + JSONL logging via AuditTrail.
    Create one SceneManager per session.
    """

    def __init__(self, session_id: str, base_dir: Path):
        self.session_id = session_id
        self.audit = AuditTrail(session_id=session_id, base_dir=base_dir)

        self.closed_scenes: List[SceneRecord] = []

        # Start in a default "Prologue" scene
        now = _now_iso()
        self.current_scene = Scene(
            scene_id=new_id("sc"),
            scene_type="other",
            title="Prologue",
            start_event_id="",
            start_timestamp=now,
            last_event_id="",
            last_timestamp=now,
            last_meta=None,
        )

    def get_scene_id(self) -> str:
        return self.current_scene.scene_id

    def on_user_message(self, user_text: str) -> dict:
        ev = self.audit.log_event(
            scene_id=self.current_scene.scene_id,
            role="user",
            text=user_text,
            meta={"scene_type": self.current_scene.scene_type, "scene_title": self.current_scene.title},
        )

        # initialize scene start on first event
        if not self.current_scene.start_event_id:
            self.current_scene.start_event_id = ev["event_id"]
            self.current_scene.start_timestamp = ev["timestamp"]

        self.current_scene.last_event_id = ev["event_id"]
        self.current_scene.last_timestamp = ev["timestamp"]
        return ev

    def on_assistant_message(self, assistant_text: str) -> Tuple[dict, str, dict]:
        """
        Logs assistant output (without SCENE_META_JSON).
        Applies deterministic scene transitions based on extracted scene meta.

        IMPORTANT:
        - If a NEW scene starts, we close the previous scene at the PREVIOUS event boundary
          (usually the user's action), then start the new scene BEFORE logging this assistant event.
        - If a scene ENDS, we log this assistant event into the current scene, then close it using
          THIS assistant event as the end boundary.
        """
        scene_meta = extract_scene_meta(assistant_text) or {}
        clean_text = strip_scene_meta(assistant_text)

        # Fallback: if the model forgot SCENE_META, keep scene stable instead of breaking boundaries
        if not scene_meta:
            scene_meta = {
                "scene_type": self.current_scene.scene_type,
                "ruleset": self.current_scene.scene_type,
                "initiative_state": "none",
                "primary_objective": "continue current objective",
                "scene_status": "continue",
                "scene_title": self.current_scene.title,
                "labels": [],
                "entities": DEFAULT_ENTITIES,
                "key_outcomes": [],
                "scene_reason": None,
                "transition_to": None,
                "transition_title": None,
                "arena_shift": {"type": "none"},
            }

        prev_meta = self.current_scene.last_meta or {}
        decision = self._boundary_decision(prev_meta, scene_meta)

        # ---- CASE 1: start_new ----
        # Close previous scene at PREVIOUS boundary, then start new BEFORE logging this assistant event.
        if decision == "start_new":
            prev_end_event_id = self.current_scene.last_event_id
            prev_end_timestamp = self.current_scene.last_timestamp

            labels = prev_meta.get("labels", []) or []
            entities = prev_meta.get("entities", DEFAULT_ENTITIES) or DEFAULT_ENTITIES
            key_outcomes = prev_meta.get("key_outcomes", []) or []

            self._close_current_scene(
                end_event_id=prev_end_event_id,
                end_timestamp=prev_end_timestamp,
                summary_bullets=key_outcomes,
                labels=labels,
                entities=entities,
            )

            self._start_new_scene(
                scene_type=scene_meta.get("scene_type", "other"),
                title=scene_meta.get("scene_title", "New Scene"),
                start_event_id=prev_end_event_id,
                start_timestamp=prev_end_timestamp,
            )

        # Now that we’re in the correct scene, update type/title/meta for accurate logging
        if "scene_type" in scene_meta:
            self.current_scene.scene_type = str(scene_meta["scene_type"])
        if "scene_title" in scene_meta:
            self.current_scene.title = str(scene_meta["scene_title"])
        self.current_scene.last_meta = scene_meta

        # ---- Log THIS assistant event into CURRENT scene (possibly new) ----
        ev = self.audit.log_event(
            scene_id=self.current_scene.scene_id,
            role="assistant",
            text=clean_text,
            meta={
                "scene_type": self.current_scene.scene_type,
                "scene_title": self.current_scene.title,
                "scene_meta": scene_meta,
            },
        )

        self.current_scene.last_event_id = ev["event_id"]
        self.current_scene.last_timestamp = ev["timestamp"]

        # ---- CASE 2: end ----
        # Close scene on THIS assistant boundary, then start aftermath scene for subsequent messages.
        if decision == "end":
            labels = scene_meta.get("labels", []) or []
            entities = scene_meta.get("entities", DEFAULT_ENTITIES) or DEFAULT_ENTITIES
            key_outcomes = scene_meta.get("key_outcomes", []) or []

            self._close_current_scene(
                end_event_id=ev["event_id"],
                end_timestamp=ev["timestamp"],
                summary_bullets=key_outcomes,
                labels=labels,
                entities=entities,
            )

            self._start_new_scene(
                scene_type=scene_meta.get("transition_to") or "other",
                title=scene_meta.get("transition_title") or "Aftermath",
                start_event_id=ev["event_id"],
                start_timestamp=ev["timestamp"],
            )

        return ev, clean_text, scene_meta

    def _boundary_decision(self, prev: dict, curr: dict) -> str:
        prev = prev or {}
        curr = curr or {}

        prev_init = prev.get("initiative_state", "none")
        curr_init = curr.get("initiative_state", "none")

        prev_ruleset = prev.get("ruleset")
        curr_ruleset = curr.get("ruleset")

        arena_shift = curr.get("arena_shift") or {}
        arena_type = (arena_shift.get("type", "none") or "none").strip().lower()

        # Prefer explicit scene_reason to avoid drift
        scene_reason = curr.get("scene_reason")

        # Initiative transitions define combat boundaries
        if prev_init != curr_init:
            if curr_init == "active":
                return "start_new"
            if curr_init == "resolved":
                return "end"

        # Ruleset change => new scene
        if prev_ruleset and curr_ruleset and prev_ruleset != curr_ruleset:
            return "start_new"

        # Objective resolved/failed/abandoned => end scene
        if scene_reason in ("objective_achieved", "objective_failed", "objective_abandoned"):
            return "end"

        # Objective replaced => new scene
        if scene_reason == "objective_replaced":
            return "start_new"

        # Discontinuous arena shift => new scene
        if arena_type == "discontinuous":
            return "start_new"

        return "continue"

    def _close_current_scene(
        self,
        end_event_id: str,
        end_timestamp: str,
        summary_bullets: List[str],
        labels: List[str],
        entities: Dict[str, List[str]],
    ) -> None:
        s = self.current_scene
        rec = SceneRecord(
            session_id=self.session_id,
            scene_id=s.scene_id,
            scene_type=s.scene_type,
            title=s.title,
            start_event_id=s.start_event_id or s.last_event_id,
            end_event_id=end_event_id,
            start_timestamp=s.start_timestamp,
            end_timestamp=end_timestamp,
            summary_bullets=list(summary_bullets)[:10],
            labels=list(labels)[:20],
            entities={
                "npcs": list((entities or {}).get("npcs", [])),
                "places": list((entities or {}).get("places", [])),
                "items": list((entities or {}).get("items", [])),
                "quests": list((entities or {}).get("quests", [])),
            },
        )
        self.audit.log_scene_end(rec)
        self.closed_scenes.append(rec)

    def _start_new_scene(self, scene_type: str, title: str, start_event_id: str, start_timestamp: str) -> None:
        self.current_scene = Scene(
            scene_id=new_id("sc"),
            scene_type=str(scene_type),
            title=str(title),
            start_event_id=start_event_id,
            start_timestamp=start_timestamp,
            last_event_id=start_event_id,
            last_timestamp=start_timestamp,
            last_meta=None,
        )

    def pop_closed_scenes(self) -> List[SceneRecord]:
        out = self.closed_scenes[:]
        self.closed_scenes.clear()
        return out

    def flush_open_scene(self) -> None:
        """
        Close current scene at session end so it's indexed in scenes.jsonl.
        Uses the last observed meta (if any) for labels/entities/outcomes.
        """
        if not self.current_scene.last_event_id:
            return
        meta = self.current_scene.last_meta or {}
        self._close_current_scene(
            end_event_id=self.current_scene.last_event_id,
            end_timestamp=self.current_scene.last_timestamp,
            summary_bullets=meta.get("key_outcomes", []) or [],
            labels=meta.get("labels", []) or [],
            entities=meta.get("entities", DEFAULT_ENTITIES) or DEFAULT_ENTITIES,
        )


class SessionMemory(SceneManager):
    """
    Backward-compatible name retained for callers that still import SessionMemory.
    """
    pass
