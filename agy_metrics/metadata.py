"""Read-only Antigravity desktop metadata reader (projects, conversation titles, subagent links)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any
import urllib.parse

_PBTXT_TITLE_DBL_RE = re.compile(r'(?:^|\s)title\s*:\s*"((?:\\.|[^"\\])*)"')
_PBTXT_TITLE_SGL_RE = re.compile(r"(?:^|\s)title\s*:\s*'((?:\\.|[^'\\])*)'")
_PBTXT_SIDE_Q_ID_RE = re.compile(
    r'(?:^|\s)side_question_cascade_ids\s*:\s*"((?:\\.|[^"\\])*)"'
)
_PBTXT_SIDE_Q_TITLE_RE = re.compile(
    r'side_question_titles\s*:\s*\{\s*key\s*:\s*"((?:\\.|[^"\\])*)"\s+value\s*:\s*"((?:\\.|[^"\\])*)"\s*\}'
)
_ANN_SMALL_CACHE_LIMIT = 100
_ANN_FULL_SCAN_INTERVAL_S = 10.0
_SIMPLE_ESCAPES = {
    "n": b"\n",
    "r": b"\r",
    "t": b"\t",
    "v": b"\v",
    "f": b"\f",
    "a": b"\a",
    "b": b"\b",
    "\\": b"\\",
    '"': b'"',
    "'": b"'",
    "?": b"?",
}


@dataclass(frozen=True)
class ProjectMeta:
    project_id: str
    name: str
    folder_paths: tuple[str, ...]
    is_sidecar: bool = False


@dataclass(frozen=True)
class ConversationExternalMeta:
    conversation_id: str
    title: str
    project_id: str
    workspace_paths: tuple[str, ...]
    agent_name: str
    parent_id: str
    nesting_depth: int
    archived: bool = False


def uri_or_path_to_norm_path(raw: str | None) -> str:
    """Normalize a file:// URI or local filesystem path, returning '' if invalid/relative."""
    if not raw or not isinstance(raw, str):
        return ""
    text = raw.strip()
    if not text:
        return ""
    if text.startswith("file://"):
        try:
            parsed = urllib.parse.urlsplit(text)
        except ValueError:
            return ""
        path = urllib.parse.unquote(parsed.path or "")
        if len(path) >= 3 and path[0] == "/" and path[2] == ":" and path[1].isalpha():
            path = path[1:]
    else:
        path = text

    is_win_abs = len(path) >= 3 and path[0].isalpha() and path[1] == ":" and path[2] in ("/", "\\")
    if not os.path.isabs(path) and not is_win_abs:
        return ""
    norm = os.path.normpath(path)
    return "" if norm in ("", ".") else norm


def _unescape_pbtxt_string(escaped: str) -> str:
    buf = bytearray()
    n = len(escaped)
    i = 0
    while i < n:
        ch = escaped[i]
        if ch != "\\" or i + 1 >= n:
            buf.extend(ch.encode("utf-8"))
            i += 1
            continue
        nxt = escaped[i + 1]
        if "0" <= nxt <= "7":
            j = i + 1
            while j < n and j < i + 4 and "0" <= escaped[j] <= "7":
                j += 1
            buf.append(int(escaped[i + 1 : j], 8) & 0xFF)
            i = j
        elif nxt in ("x", "X"):
            j = i + 2
            while j < n and j < i + 4 and escaped[j] in "0123456789abcdefABCDEF":
                j += 1
            if j > i + 2:
                buf.append(int(escaped[i + 2 : j], 16) & 0xFF)
                i = j
            else:
                buf.extend(nxt.encode("utf-8"))
                i += 2
        elif nxt == "u" and i + 6 <= n:
            hex_part = escaped[i + 2 : i + 6]
            try:
                buf.extend(chr(int(hex_part, 16)).encode("utf-8"))
                i += 6
                continue
            except ValueError:
                pass
            buf.extend(nxt.encode("utf-8"))
            i += 2
        elif nxt == "U" and i + 10 <= n:
            hex_part = escaped[i + 2 : i + 10]
            try:
                cp = int(hex_part, 16)
                if 0 <= cp <= 0x10FFFF:
                    buf.extend(chr(cp).encode("utf-8"))
                    i += 10
                    continue
            except ValueError:
                pass
            buf.extend(nxt.encode("utf-8"))
            i += 2
        elif nxt in _SIMPLE_ESCAPES:
            buf.extend(_SIMPLE_ESCAPES[nxt])
            i += 2
        else:
            buf.extend(nxt.encode("utf-8"))
            i += 2
    return bytes(buf).decode("utf-8", errors="replace").strip()


def parse_pbtxt_title(raw_text: str) -> str:
    """Extract and unescape the top-level `title:` field from an annotation .pbtxt file."""
    if not raw_text:
        return ""
    m = _PBTXT_TITLE_DBL_RE.search(raw_text) or _PBTXT_TITLE_SGL_RE.search(raw_text)
    if not m:
        return ""
    return _unescape_pbtxt_string(m.group(1))


def parse_pbtxt_annotation(
    raw_text: str,
) -> tuple[str, tuple[str, ...], dict[str, str]]:
    """Extract `(title, side_question_ids, side_question_titles)` from an annotation .pbtxt."""
    if not raw_text:
        return "", (), {}
    title = parse_pbtxt_title(raw_text)
    sq_ids: list[str] = []
    seen_sq: set[str] = set()
    for m in _PBTXT_SIDE_Q_ID_RE.finditer(raw_text):
        val = _unescape_pbtxt_string(m.group(1))
        if val and val not in seen_sq:
            seen_sq.add(val)
            sq_ids.append(val)
    sq_titles: dict[str, str] = {}
    for m in _PBTXT_SIDE_Q_TITLE_RE.finditer(raw_text):
        key = _unescape_pbtxt_string(m.group(1))
        val = _unescape_pbtxt_string(m.group(2))
        if key and val:
            sq_titles[key] = val
    return title, tuple(sq_ids), sq_titles


def _stat_tuple(path: Path) -> tuple[int, int, int]:
    try:
        st = path.stat()
    except OSError:
        return (0, 0, 0)
    return (int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))


def _parse_workspace_uris(raw: Any) -> tuple[str, ...]:
    items: list[Any]
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ()
        if text.startswith("["):
            try:
                decoded = json.loads(text)
                items = decoded if isinstance(decoded, list) else [text]
            except json.JSONDecodeError:
                items = [text]
        else:
            items = [text]
    else:
        return ()

    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            continue
        norm = uri_or_path_to_norm_path(item)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return tuple(out)


class MetadataIndex:
    """Stat-cached reader for Antigravity projects, summaries DB, and annotation titles."""

    def __init__(self, app_data_dir: Path, projects_dir: Path) -> None:
        self.app_data_dir = Path(app_data_dir)
        self.projects_dir = Path(projects_dir)
        self.projects: dict[str, ProjectMeta] = {}
        self.conversations: dict[str, ConversationExternalMeta] = {}

        self._proj_file_cache: dict[str, tuple[tuple[int, int], ProjectMeta | None]] = {}
        self._db_sig: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None
        self._db_mtime_ns: int = 0
        self._db_rows: dict[
            str, tuple[str, str, tuple[str, ...], str, str, int, str, int, bool]
        ] = {}
        self._ann_file_cache: dict[
            str, tuple[tuple[int, int], str, int, tuple[str, ...], dict[str, str]]
        ] = {}
        self._ann_titles: dict[str, tuple[str, int]] = {}
        self._ann_side_questions: dict[str, tuple[str, str]] = {}
        self._ann_dir_mtime_ns: int = 0
        self._last_ann_full_scan_mono: float = 0.0
        self._prev_title_sources: dict[str, tuple[str, str]] = {}
        self._prev_activity_sig: dict[str, tuple[str, int, str, bool]] = {}
        self._has_baseline_activity: bool = False
        self._dirty_cids: set[str] = set()

    def _refresh_projects(self) -> dict[str, ProjectMeta]:
        if not self.projects_dir.is_dir():
            self._proj_file_cache.clear()
            return {}

        seen_names: set[str] = set()
        out: dict[str, ProjectMeta] = {}
        try:
            with os.scandir(self.projects_dir) as it:
                for entry in it:
                    if not entry.name.endswith(".json") or not entry.is_file():
                        continue
                    seen_names.add(entry.name)
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    sig = (int(st.st_mtime_ns), int(st.st_size))
                    cached = self._proj_file_cache.get(entry.name)
                    if cached is not None and cached[0] == sig:
                        meta = cached[1]
                    else:
                        meta = self._parse_project_file(Path(entry.path))
                        self._proj_file_cache[entry.name] = (sig, meta)
                    if meta is not None:
                        out[meta.project_id] = meta
        except OSError:
            return dict(self.projects)

        for stale in set(self._proj_file_cache.keys()) - seen_names:
            self._proj_file_cache.pop(stale, None)
        return out

    @staticmethod
    def _parse_project_file(path: Path) -> ProjectMeta | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        pid = str(data.get("id") or path.stem).strip()
        name = str(data.get("name") or pid).strip()
        if not pid:
            return None
        sidecar_info = data.get("sidecar")
        is_sidecar = bool(
            isinstance(sidecar_info, dict) and sidecar_info.get("sidecarId")
        )
        folder_paths: list[str] = []
        seen: set[str] = set()
        proj_res = data.get("projectResources")
        if isinstance(proj_res, dict):
            resources = proj_res.get("resources")
            if isinstance(resources, list):
                for res in resources:
                    if not isinstance(res, dict):
                        continue
                    candidates = [res.get("folderUri")]
                    git_folder = res.get("gitFolder")
                    if isinstance(git_folder, dict):
                        candidates.append(git_folder.get("folderUri"))
                    for cand in candidates:
                        norm = uri_or_path_to_norm_path(cand)
                        if norm and norm not in seen:
                            seen.add(norm)
                            folder_paths.append(norm)
        return ProjectMeta(
            project_id=pid,
            name=name or pid,
            folder_paths=tuple(folder_paths),
            is_sidecar=is_sidecar,
        )

    def _refresh_summaries_db(self) -> None:
        db_path = self.app_data_dir / "conversation_summaries.db"
        if not db_path.is_file():
            self._db_sig = None
            self._db_mtime_ns = 0
            self._db_rows.clear()
            return

        wal_path = Path(f"{db_path}-wal")
        db_stat = _stat_tuple(db_path)
        wal_stat = _stat_tuple(wal_path)
        cur_sig = (db_stat, wal_stat)
        if self._db_sig == cur_sig:
            return

        conn: sqlite3.Connection | None = None
        try:
            uri = f"{db_path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=1.0)
            tables = {
                str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "conversation_summaries" not in tables:
                self._db_sig = cur_sig
                self._db_mtime_ns = max(db_stat[2], wal_stat[2])
                self._db_rows.clear()
                return

            avail_cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(conversation_summaries)").fetchall()
            }
            if "conversation_id" not in avail_cols:
                self._db_sig = cur_sig
                self._db_mtime_ns = max(db_stat[2], wal_stat[2])
                self._db_rows.clear()
                return

            wanted = (
                "conversation_id",
                "title",
                "workspace_uris",
                "project_id",
                "agent_name",
                "parent_conversation_id",
                "nesting_depth",
                "last_modified_time",
                "step_count",
            )
            select_exprs = [
                col
                if col in avail_cols
                else ("0" if col in ("nesting_depth", "step_count") else "''")
                for col in wanted
            ]
            rows = conn.execute(
                f"SELECT {', '.join(select_exprs)} FROM conversation_summaries"
            ).fetchall()

            parent_map: dict[str, str] = {}
            if "conversation_parents" in tables:
                p_cols = {
                    str(r[1])
                    for r in conn.execute("PRAGMA table_info(conversation_parents)").fetchall()
                }
                if {"conversation_id", "parent_id"}.issubset(p_cols):
                    for prow in conn.execute(
                        "SELECT conversation_id, parent_id FROM conversation_parents"
                    ).fetchall():
                        pcid = str(prow[0] or "").strip()
                        ppid = str(prow[1] or "").strip()
                        if pcid and ppid:
                            parent_map[pcid] = ppid

            fts_meta: dict[str, tuple[bool, str]] = {}
            if "conversations_fts" in tables:
                f_cols = {
                    str(r[1])
                    for r in conn.execute("PRAGMA table_info(conversations_fts)").fetchall()
                }
                if "conversation_id" in f_cols:
                    f_arch_col = "archived" if "archived" in f_cols else "0"
                    f_title_col = "title" if "title" in f_cols else "''"
                    for frow in conn.execute(
                        f"SELECT conversation_id, {f_arch_col}, {f_title_col} FROM conversations_fts"
                    ).fetchall():
                        fcid = str(frow[0] or "").strip()
                        if not fcid:
                            continue
                        try:
                            f_arch = bool(int(frow[1] or 0))
                        except (TypeError, ValueError):
                            f_arch = bool(frow[1])
                        f_title = str(frow[2] or "").strip()
                        prev_arch, prev_title = fts_meta.get(fcid, (False, ""))
                        fts_meta[fcid] = (
                            prev_arch or f_arch,
                            f_title or prev_title,
                        )

            parsed_rows: dict[
                str, tuple[str, str, tuple[str, ...], str, str, int, str, int, bool]
            ] = {}
            for row in rows:
                cid = str(row[0] or "").strip()
                if not cid:
                    continue
                title = str(row[1] or "").strip()
                ws_paths = _parse_workspace_uris(row[2])
                proj_id = str(row[3] or "").strip()
                agent_name = str(row[4] or "").strip()
                parent_id = str(row[5] or "").strip() or parent_map.get(cid, "")
                try:
                    depth = max(0, int(row[6] or 0))
                except (TypeError, ValueError):
                    depth = 0
                last_mod = str(row[7] or "").strip()
                try:
                    step_cnt = max(0, int(row[8] or 0))
                except (TypeError, ValueError):
                    step_cnt = 0
                is_archived = fts_meta.get(cid, (False, ""))[0]
                parsed_rows[cid] = (
                    title,
                    proj_id,
                    ws_paths,
                    agent_name,
                    parent_id,
                    depth,
                    last_mod,
                    step_cnt,
                    is_archived,
                )

            for pcid, ppid in parent_map.items():
                if pcid not in parsed_rows:
                    f_arch, f_title = fts_meta.get(pcid, (False, ""))
                    parsed_rows[pcid] = (
                        f_title,
                        "",
                        (),
                        "btw",
                        ppid,
                        1,
                        "",
                        0,
                        f_arch,
                    )

            for fcid, (f_arch, _f_title) in fts_meta.items():
                if f_arch and fcid not in parsed_rows:
                    parsed_rows[fcid] = ("", "", (), "", "", 0, "", 0, True)

            self._db_rows = parsed_rows
            self._db_mtime_ns = max(db_stat[2], wal_stat[2])
            self._db_sig = cur_sig
        except (sqlite3.Error, OSError):
            return
        finally:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    def _read_ann_file(
        self, path: Path, sig: tuple[int, int]
    ) -> tuple[tuple[int, int], str, int, tuple[str, ...], dict[str, str]]:
        try:
            raw_text = path.read_text(encoding="utf-8", errors="replace")
            title, sq_ids, sq_titles = parse_pbtxt_annotation(raw_text)
        except OSError:
            title, sq_ids, sq_titles = "", (), {}
        return (sig, title, sig[0], sq_ids, sq_titles)

    def _refresh_annotations(
        self,
        hot_ids: set[str] | None = None,
        force_full: bool = False,
    ) -> None:
        ann_dir = self.app_data_dir / "annotations"
        if not ann_dir.is_dir():
            self._ann_file_cache.clear()
            self._ann_titles.clear()
            self._ann_side_questions.clear()
            self._ann_dir_mtime_ns = 0
            self._last_ann_full_scan_mono = 0.0
            return

        try:
            dir_mtime_ns = int(ann_dir.stat().st_mtime_ns)
        except OSError:
            return

        now_mono = time.monotonic()
        do_full_scan = (
            force_full
            or self._last_ann_full_scan_mono == 0.0
            or dir_mtime_ns != self._ann_dir_mtime_ns
            or len(self._ann_file_cache) <= _ANN_SMALL_CACHE_LIMIT
            or (now_mono - self._last_ann_full_scan_mono) >= _ANN_FULL_SCAN_INTERVAL_S
        )

        if do_full_scan:
            seen_names: set[str] = set()
            try:
                with os.scandir(ann_dir) as it:
                    for entry in it:
                        if not entry.name.endswith(".pbtxt") or not entry.is_file():
                            continue
                        seen_names.add(entry.name)
                        try:
                            st = entry.stat()
                        except OSError:
                            continue
                        sig = (int(st.st_mtime_ns), int(st.st_size))
                        cached = self._ann_file_cache.get(entry.name)
                        if cached is None or cached[0] != sig:
                            self._ann_file_cache[entry.name] = self._read_ann_file(
                                Path(entry.path), sig
                            )
            except OSError:
                return
            for stale in set(self._ann_file_cache.keys()) - seen_names:
                self._ann_file_cache.pop(stale, None)
            self._ann_dir_mtime_ns = dir_mtime_ns
            self._last_ann_full_scan_mono = now_mono
        elif hot_ids:
            for cid in hot_ids:
                if not cid:
                    continue
                fname = f"{cid}.pbtxt"
                fpath = ann_dir / fname
                try:
                    st = fpath.stat()
                except OSError:
                    self._ann_file_cache.pop(fname, None)
                    continue
                sig = (int(st.st_mtime_ns), int(st.st_size))
                cached = self._ann_file_cache.get(fname)
                if cached is None or cached[0] != sig:
                    self._ann_file_cache[fname] = self._read_ann_file(fpath, sig)

        titles: dict[str, tuple[str, int]] = {}
        side_questions: dict[str, tuple[str, str]] = {}
        for fname, cached_entry in self._ann_file_cache.items():
            parent_cid = fname[: -len(".pbtxt")]
            _, title, mtime_ns, sq_ids, sq_titles = cached_entry
            if title:
                titles[parent_cid] = (title, mtime_ns)
            for sq_id in sq_ids:
                side_questions[sq_id] = (parent_cid, sq_titles.get(sq_id, ""))
            for sq_id, sq_title in sq_titles.items():
                if sq_id not in side_questions:
                    side_questions[sq_id] = (parent_cid, sq_title)

        self._ann_titles = titles
        self._ann_side_questions = side_questions

    def consume_dirty_ids(self) -> set[str]:
        """Return and clear conversation IDs whose DB activity signature changed."""
        dirty = set(self._dirty_cids)
        self._dirty_cids.clear()
        return dirty

    def refresh_if_changed(
        self,
        hot_ids: set[str] | None = None,
        force_full: bool = False,
    ) -> bool:
        """Refresh external project, summary DB, and annotation metadata if files changed."""
        new_projects = self._refresh_projects()
        self._refresh_summaries_db()
        self._refresh_annotations(hot_ids=hot_ids, force_full=force_full)

        new_convs: dict[str, ConversationExternalMeta] = {}
        new_title_sources: dict[str, tuple[str, str]] = {}
        new_activity_sig: dict[str, tuple[str, int, str, bool]] = {}
        all_cids = (
            set(self._db_rows.keys())
            | set(self._ann_titles.keys())
            | set(self._ann_side_questions.keys())
        )
        for cid in all_cids:
            db_entry = self._db_rows.get(cid)
            ann_entry = self._ann_titles.get(cid)
            sq_entry = self._ann_side_questions.get(cid)
            db_title = db_entry[0] if db_entry is not None else ""
            ann_title = ann_entry[0] if ann_entry is not None else ""
            ann_mtime_ns = ann_entry[1] if ann_entry is not None else 0
            sq_parent_id = sq_entry[0] if sq_entry is not None else ""
            sq_title = sq_entry[1] if sq_entry is not None else ""
            effective_ann_title = ann_title or sq_title
            new_title_sources[cid] = (db_title, effective_ann_title)

            if effective_ann_title and db_title:
                if effective_ann_title == db_title:
                    title = effective_ann_title
                elif cid in self._prev_title_sources and cid in self.conversations:
                    prev_db, prev_ann = self._prev_title_sources[cid]
                    db_changed = db_title != prev_db
                    ann_changed = effective_ann_title != prev_ann
                    if ann_changed and not db_changed:
                        title = effective_ann_title
                    elif db_changed and not ann_changed:
                        title = db_title
                    elif ann_changed and db_changed:
                        title = (
                            effective_ann_title
                            if ann_mtime_ns >= self._db_mtime_ns
                            else db_title
                        )
                    else:
                        title = self.conversations[cid].title
                elif sq_title and not ann_title:
                    title = sq_title
                else:
                    title = (
                        effective_ann_title
                        if ann_mtime_ns >= self._db_mtime_ns
                        else db_title
                    )
            else:
                title = effective_ann_title or db_title

            if db_entry is not None:
                (
                    _,
                    proj_id,
                    ws_paths,
                    agent_name,
                    parent_id,
                    depth,
                    last_mod,
                    step_cnt,
                    is_archived,
                ) = db_entry
            else:
                proj_id, ws_paths, agent_name, parent_id, depth, last_mod, step_cnt, is_archived = (
                    "",
                    (),
                    "",
                    "",
                    0,
                    "",
                    0,
                    False,
                )

            if not parent_id and sq_parent_id:
                parent_id = sq_parent_id
            if not agent_name and sq_parent_id:
                agent_name = "btw"
            if parent_id and depth <= 0:
                depth = 1

            act_sig = (last_mod, step_cnt, parent_id, is_archived)
            new_activity_sig[cid] = act_sig
            if self._has_baseline_activity and self._prev_activity_sig.get(cid) != act_sig:
                self._dirty_cids.add(cid)

            new_convs[cid] = ConversationExternalMeta(
                conversation_id=cid,
                title=title,
                project_id=proj_id,
                workspace_paths=ws_paths,
                agent_name=agent_name,
                parent_id=parent_id,
                nesting_depth=depth,
                archived=is_archived,
            )

        self._prev_title_sources = new_title_sources
        self._prev_activity_sig = new_activity_sig
        self._has_baseline_activity = True
        changed = new_projects != self.projects or new_convs != self.conversations
        if changed:
            self.projects = new_projects
            self.conversations = new_convs
        return changed

    def resolve_project_for_paths(self, paths: Iterable[str]) -> tuple[str, str]:
        """Resolve `(project_id, project_name)` from workspace paths or folder basename."""
        norm_paths: list[str] = []
        seen: set[str] = set()
        for raw in paths:
            norm = uri_or_path_to_norm_path(raw)
            if norm and norm not in seen:
                seen.add(norm)
                norm_paths.append(norm)

        if not norm_paths:
            return ("", "")

        best_match: tuple[int, str, str] | None = None
        for proj in self.projects.values():
            if proj.is_sidecar or not proj.folder_paths:
                continue
            for fp in proj.folder_paths:
                for p in norm_paths:
                    if (
                        p == fp
                        or (fp == os.sep and p.startswith(os.sep))
                        or p.startswith(fp + os.sep)
                    ):
                        cand = (len(fp), proj.project_id, proj.name)
                        if best_match is None or (
                            cand[0] > best_match[0]
                            or (cand[0] == best_match[0] and cand[1] < best_match[1])
                        ):
                            best_match = cand

        if best_match is not None:
            return (best_match[1], best_match[2])

        first_path = norm_paths[0]
        return (f"path:{first_path}", os.path.basename(first_path) or first_path)
