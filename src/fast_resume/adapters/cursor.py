"""Cursor agent transcript adapter.

Parses Cursor agent transcripts stored under:
    ~/.cursor/projects/*/agent-transcripts/**/*.jsonl

Supports both known layouts:
1) Flat:   agent-transcripts/<session>.jsonl
2) Nested: agent-transcripts/<session>/<session>.jsonl
"""

import logging
import re
from datetime import datetime
from pathlib import Path

import orjson

from ..config import AGENTS, CURSOR_PROJECTS_DIR
from ..logging_config import log_parse_error
from .base import BaseSessionAdapter, ErrorCallback, ParseError, Session, truncate_title

logger = logging.getLogger(__name__)


class CursorAdapter(BaseSessionAdapter):
    """Adapter for Cursor agent transcripts."""

    name = "cursor"
    color = AGENTS["cursor"]["color"]
    badge = AGENTS["cursor"]["badge"]
    supports_yolo = False

    # Matches the high-signal user query wrapper commonly found in transcripts.
    _USER_QUERY_RE = re.compile(
        r"<user_query>\s*(.*?)\s*</user_query>",
        flags=re.IGNORECASE | re.DOTALL,
    )

    def __init__(self, projects_dir: Path | None = None) -> None:
        self._sessions_dir = (
            projects_dir if projects_dir is not None else CURSOR_PROJECTS_DIR
        )
        self._workspace_cache: dict[Path, str] = {}

    def is_available(self) -> bool:
        """Check whether Cursor transcript root exists."""
        return self._sessions_dir.exists() and self._sessions_dir.is_dir()

    def _extract_project_dir(self, session_file: Path) -> Path | None:
        """Extract the Cursor project directory from a transcript file path."""
        # Walk up parents to find the "agent-transcripts" anchor folder.
        for parent in session_file.parents:
            if parent.name == "agent-transcripts":
                return parent.parent
        return None

    def _build_session_id(self, session_file: Path, project_dir: Path) -> str:
        """Build a globally unique session ID for the Tantivy index."""
        # Prefix by agent + project key to avoid cross-agent/session ID collisions.
        return f"cursor-{project_dir.name}-{session_file.stem}"

    def _resolve_workspace_path(self, project_dir: Path) -> str:
        """Resolve the source workspace path from Cursor's trust metadata."""
        cached = self._workspace_cache.get(project_dir)
        if cached is not None:
            return cached

        trusted_file = project_dir / ".workspace-trusted"
        workspace_path = ""
        if trusted_file.exists():
            try:
                metadata = orjson.loads(trusted_file.read_bytes())
                workspace_path_val = metadata.get("workspacePath", "")
                if isinstance(workspace_path_val, str):
                    workspace_path = workspace_path_val
            except (orjson.JSONDecodeError, OSError, TypeError, AttributeError):
                logger.debug(
                    "cursor: failed to parse workspace metadata for %s",
                    project_dir,
                    exc_info=True,
                )

        self._workspace_cache[project_dir] = workspace_path
        return workspace_path

    def _extract_text_from_entry(self, entry: dict) -> str:
        """Extract human-readable text from a transcript JSON line."""
        message = entry.get("message", {})
        content = message.get("content", [])

        if isinstance(content, str):
            return content
        if isinstance(content, dict):
            text = content.get("text", "")
            return text if isinstance(text, str) else ""

        text_parts: list[str] = []
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") != "text":
                    continue
                text = part.get("text", "")
                if isinstance(text, str) and text.strip():
                    text_parts.append(text)
        return "\n".join(text_parts)

    def _extract_meaningful_user_text(self, text: str) -> str:
        """Extract the most meaningful user-facing text for title/content."""
        # Prefer content inside <user_query>...</user_query> when present.
        match = self._USER_QUERY_RE.search(text)
        if match:
            cleaned = match.group(1).strip()
        else:
            cleaned = text.strip()
        # Collapse excessive whitespace for stable titles and cleaner content.
        return " ".join(cleaned.split())

    def _scan_session_files(self) -> dict[str, tuple[Path, float]]:
        """Scan all Cursor transcript files for incremental indexing."""
        current_files: dict[str, tuple[Path, float]] = {}
        if not self.is_available():
            return current_files

        scanned = 0
        for session_file in self._sessions_dir.rglob("*.jsonl"):
            project_dir = self._extract_project_dir(session_file)
            if project_dir is None:
                continue

            scanned += 1
            try:
                session_id = self._build_session_id(session_file, project_dir)
                mtime = session_file.stat().st_mtime
                current_files[session_id] = (session_file, mtime)
            except OSError:
                logger.debug(
                    "cursor: skipping unreadable transcript file %s",
                    session_file,
                    exc_info=True,
                )
                continue

        logger.debug(
            "cursor: scanned %d transcript files, indexed %d session candidates",
            scanned,
            len(current_files),
        )
        return current_files

    def _parse_session_file(
        self, session_file: Path, on_error: ErrorCallback = None
    ) -> Session | None:
        """Parse a single Cursor transcript JSONL file."""
        project_dir = self._extract_project_dir(session_file)
        if project_dir is None:
            return None

        try:
            session_id = self._build_session_id(session_file, project_dir)
            directory = self._resolve_workspace_path(project_dir)
            timestamp = datetime.fromtimestamp(session_file.stat().st_mtime)
            messages: list[str] = []
            first_user_message = ""
            turn_count = 0

            with open(session_file, "rb") as f:
                for line in f:
                    if not line.strip():
                        continue

                    try:
                        data = orjson.loads(line)
                    except orjson.JSONDecodeError:
                        # Keep parsing: single malformed lines should not kill the session.
                        continue

                    role = data.get("role", "")
                    text = self._extract_text_from_entry(data)
                    if not text:
                        continue

                    if role == "user":
                        normalized_text = self._extract_meaningful_user_text(text)
                        if not normalized_text:
                            continue
                        messages.append(f"» {normalized_text}")
                        if not first_user_message:
                            first_user_message = normalized_text
                        turn_count += 1
                    elif role == "assistant":
                        # Keep assistant output as-is for better search context.
                        messages.append(f"  {text.strip()}")
                        turn_count += 1

            if not first_user_message or not messages:
                logger.debug(
                    "cursor: skipping transcript with no searchable conversation: %s",
                    session_file,
                )
                return None

            title = truncate_title(first_user_message)
            full_content = "\n\n".join(messages)

            return Session(
                id=session_id,
                agent=self.name,
                title=title,
                directory=directory,
                timestamp=timestamp,
                content=full_content,
                message_count=turn_count,
            )
        except OSError as e:
            error = ParseError(
                agent=self.name,
                file_path=str(session_file),
                error_type="OSError",
                message=str(e),
            )
            log_parse_error(
                error.agent, error.file_path, error.error_type, error.message
            )
            if on_error:
                on_error(error)
            return None
        except (KeyError, TypeError, AttributeError) as e:
            error = ParseError(
                agent=self.name,
                file_path=str(session_file),
                error_type=type(e).__name__,
                message=str(e),
            )
            log_parse_error(
                error.agent, error.file_path, error.error_type, error.message
            )
            if on_error:
                on_error(error)
            return None

    def find_sessions(self) -> list[Session]:
        """Find and parse all Cursor sessions."""
        if not self.is_available():
            return []

        sessions: list[Session] = []
        for _session_id, (session_file, mtime) in self._scan_session_files().items():
            session = self._parse_session_file(session_file)
            if session:
                session.mtime = mtime
                sessions.append(session)

        logger.debug("cursor: parsed %d sessions", len(sessions))
        return sessions

    def get_resume_command(self, session: Session, yolo: bool = False) -> list[str]:
        """Get command to open Cursor for the session workspace."""
        _ = yolo  # Cursor has no yolo-equivalent resume mode.
        if session.directory:
            return ["cursor", session.directory]
        return ["cursor"]
