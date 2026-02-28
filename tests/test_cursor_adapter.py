"""Tests for Cursor agent session adapter."""

import json
from datetime import datetime

import pytest

from fast_resume.adapters.cursor import CursorAdapter


@pytest.fixture
def adapter():
    """Create a CursorAdapter instance."""
    return CursorAdapter()


def _write_transcript(path, entries) -> None:
    """Write transcript JSONL entries to a file."""
    with open(path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


@pytest.fixture
def cursor_projects_dir(temp_dir):
    """Create a Cursor projects layout with one project directory."""
    project_dir = temp_dir / "Users-test-project"
    transcripts_dir = project_dir / "agent-transcripts"
    transcripts_dir.mkdir(parents=True)
    return temp_dir, project_dir, transcripts_dir


class TestCursorAdapter:
    """Tests for CursorAdapter."""

    def test_name_and_attributes(self, adapter):
        """Adapter exposes expected metadata."""
        assert adapter.name == "cursor"
        assert adapter.badge == "cursor"
        assert adapter.supports_yolo is False
        assert adapter.color is not None

    def test_parse_session_extracts_user_query_and_workspace(self, cursor_projects_dir):
        """Parser extracts title from <user_query> and resolves workspace path."""
        projects_root, project_dir, transcripts_dir = cursor_projects_dir

        # Cursor stores workspace path in this metadata file.
        trusted_file = project_dir / ".workspace-trusted"
        trusted_file.write_text(
            json.dumps({"workspacePath": "/Users/test/work/project"})
        )

        session_file = transcripts_dir / "session-flat-1.jsonl"
        _write_transcript(
            session_file,
            [
                {
                    "role": "user",
                    "message": {
                        "content": [
                            {
                                "type": "text",
                                "text": "<user_query>\nFind bug in auth middleware\n</user_query>",
                            }
                        ]
                    },
                },
                {
                    "role": "assistant",
                    "message": {
                        "content": [
                            {"type": "text", "text": "Let's inspect auth middleware."}
                        ]
                    },
                },
            ],
        )

        adapter = CursorAdapter(projects_dir=projects_root)
        session = adapter._parse_session_file(session_file)

        assert session is not None
        assert session.agent == "cursor"
        assert session.id == f"cursor-{project_dir.name}-session-flat-1"
        assert session.title == "Find bug in auth middleware"
        assert session.directory == "/Users/test/work/project"
        assert "Find bug in auth middleware" in session.content
        assert "inspect auth middleware" in session.content
        assert isinstance(session.timestamp, datetime)

    def test_scan_supports_flat_and_nested_transcript_layouts(
        self, cursor_projects_dir
    ):
        """Scanner discovers both flat and nested transcript files."""
        projects_root, project_dir, transcripts_dir = cursor_projects_dir

        flat_file = transcripts_dir / "flat-session.jsonl"
        _write_transcript(
            flat_file,
            [
                {
                    "role": "user",
                    "message": {"content": [{"type": "text", "text": "Flat session"}]},
                }
            ],
        )

        nested_dir = transcripts_dir / "nested-session"
        nested_dir.mkdir()
        nested_file = nested_dir / "nested-session.jsonl"
        _write_transcript(
            nested_file,
            [
                {
                    "role": "user",
                    "message": {
                        "content": [{"type": "text", "text": "Nested session"}]
                    },
                }
            ],
        )

        adapter = CursorAdapter(projects_dir=projects_root)
        scanned = adapter._scan_session_files()

        assert len(scanned) == 2
        assert f"cursor-{project_dir.name}-flat-session" in scanned
        assert f"cursor-{project_dir.name}-nested-session" in scanned

    def test_find_sessions_incremental_detects_deleted_transcripts(
        self, cursor_projects_dir
    ):
        """Incremental indexing reports deleted session IDs for missing files."""
        projects_root, project_dir, transcripts_dir = cursor_projects_dir

        existing_file = transcripts_dir / "exists.jsonl"
        _write_transcript(
            existing_file,
            [
                {
                    "role": "user",
                    "message": {"content": [{"type": "text", "text": "Keep this"}]},
                }
            ],
        )

        adapter = CursorAdapter(projects_dir=projects_root)
        known = {
            f"cursor-{project_dir.name}-exists": (
                existing_file.stat().st_mtime,
                "cursor",
            ),
            f"cursor-{project_dir.name}-deleted": (
                existing_file.stat().st_mtime,
                "cursor",
            ),
        }
        new_or_modified, deleted = adapter.find_sessions_incremental(known)

        assert len(new_or_modified) == 0
        assert f"cursor-{project_dir.name}-deleted" in deleted
        assert f"cursor-{project_dir.name}-exists" not in deleted

    def test_get_resume_command_uses_workspace_when_available(self, adapter):
        """Resume command opens Cursor in the session workspace."""
        from fast_resume.adapters.base import Session

        session = Session(
            id="cursor-session-1",
            agent="cursor",
            title="Cursor test session",
            directory="/Users/test/work/project",
            timestamp=datetime.now(),
            content="",
        )

        cmd = adapter.get_resume_command(session)
        assert cmd == ["cursor", "/Users/test/work/project"]
