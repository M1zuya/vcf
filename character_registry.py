"""Data-only character package registry for the multi-character VCF shell.

The current live audio/video engine remains shared.  A package becomes
selectable only after its manifest declares it ready; this prevents a new
persona from accidentally speaking with Su Shi's voice/video assets.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CharacterProfile:
    character_id: str
    name: str
    title: str
    short_description: str
    greeting: str
    ready: bool
    legacy_runtime: bool
    prompt_file: Path | None
    knowledge_namespace: str
    voice_reference: str | None
    idle_video: str | None

    def public(self) -> dict[str, Any]:
        return {
            "id": self.character_id,
            "name": self.name,
            "title": self.title,
            "description": self.short_description,
            "greeting": self.greeting,
            "ready": self.ready,
        }

    def system_prompt(self) -> str | None:
        if self.legacy_runtime or self.prompt_file is None or not self.prompt_file.exists():
            return None
        return self.prompt_file.read_text(encoding="utf-8").strip() or None


class CharacterRegistry:
    def __init__(self, root: str | Path, default_id: str = "su_shi") -> None:
        self.root = Path(root)
        self.default_id = default_id
        self._profiles = self._load_profiles()
        self._selected_by_token: dict[str, str] = {}
        self._lock = threading.RLock()
        if default_id not in self._profiles:
            raise RuntimeError(f"default character missing: {default_id}")

    def _load_profiles(self) -> dict[str, CharacterProfile]:
        profiles: dict[str, CharacterProfile] = {}
        for manifest_path in sorted(self.root.glob("*/manifest.json")):
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            character_id = str(raw["id"])
            ui = raw.get("ui", {})
            runtime = raw.get("runtime", {})
            assets = raw.get("assets", {})
            knowledge = raw.get("knowledge", {})
            profiles[character_id] = CharacterProfile(
                character_id=character_id,
                name=str(ui.get("name", character_id)),
                title=str(ui.get("title", "")),
                short_description=str(ui.get("description", "")),
                greeting=str(ui.get("greeting", "")),
                ready=bool(raw.get("ready", False)),
                legacy_runtime=bool(runtime.get("legacy_runtime", False)),
                prompt_file=(manifest_path.parent / str(runtime["prompt_file"]))
                if runtime.get("prompt_file") else None,
                knowledge_namespace=str(knowledge.get("namespace", character_id)),
                voice_reference=assets.get("voice_reference"),
                idle_video=assets.get("idle_video"),
            )
        return profiles

    def list_public(self) -> list[dict[str, Any]]:
        return [profile.public() for profile in self._profiles.values()]

    def get(self, character_id: str) -> CharacterProfile:
        return self._profiles.get(character_id, self._profiles[self.default_id])

    def select(self, token: str, character_id: str) -> CharacterProfile:
        profile = self.get(character_id)
        if profile.character_id != character_id:
            raise KeyError(character_id)
        if not profile.ready:
            raise ValueError(f"character package is not ready: {character_id}")
        with self._lock:
            self._selected_by_token[token] = character_id
        return profile

    def for_token(self, token: str) -> CharacterProfile:
        with self._lock:
            return self.get(self._selected_by_token.get(token, self.default_id))
