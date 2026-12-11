"""Deterministic natural-language local task routing for file tools, index queries, and allowlisted apps."""

from __future__ import annotations

from datetime import datetime
import re
from pathlib import Path
from typing import Any, Callable, Optional

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.files.tools import file_info, find, format_size, list_dir
from spark_cli.providers.base import BaseProvider
from spark_cli.ui.theme import CYAN, DIM_GRAY, PURPLE, YELLOW, create_console

_KNOWN_EXTS = (
    "pdf",
    "mp4",
    "mov",
    "mkv",
    "webm",
    "avi",
    "txt",
    "md",
    "csv",
    "json",
    "yaml",
    "yml",
    "docx",
    "xlsx",
    "pptx",
    "png",
    "jpg",
    "jpeg",
    "zip",
    "py",
)

_FOLDER_RE = re.compile(r"(?:in|from|inside|under|folder|dir|at)\s+([~./][^\s'\"]+|/[^\s'\"]+)", re.I)
_TRAILING_PATH_RE = re.compile(r"([~./][^\s'\"]+|/[^\s'\"]+)")


def _extract_path_token(task: str) -> Optional[str]:
    """Extract a filesystem path token cleanly from a natural-language task."""
    m = _FOLDER_RE.search(task or "")
    if m:
        return m.group(1).rstrip(".,;)?!")
    m2 = _TRAILING_PATH_RE.search(task or "")
    if m2:
        return m2.group(1).rstrip(".,;)?!")
    return None


def _strip_where_prefix(raw: str) -> str:
    cleaned = re.sub(
        r"^(?:where\s+is|where\s+are|where's|wheres|locate|find\s+my)\s+(?:the\s+|my\s+|a\s+)?",
        "",
        raw.strip(),
        flags=re.I,
    )
    return cleaned.rstrip("?.! ").strip()


def _strip_mentions_prefix(raw: str) -> str:
    m = re.search(
        r"(?:mentions?|mentioning|contains?|containing|has|about|talks?\s+about)\s+(.+)$",
        raw.strip(),
        flags=re.I,
    )
    if m:
        return m.group(1).strip(" \"'?.!")
    return raw.strip(" \"'?.!")


def classify_local_route(task: str) -> Optional[dict[str, Any]]:
    """Deterministically route natural-language file/index/app prompts without arbitrary shell execution."""
    raw = (task or "").strip()
    low = raw.lower()
    if not raw:
        return None

    # Do not intercept browser upload or web URLs (allow local paths whose folder names include 'YouTube')
    if "http://" in low or "https://" in low or "google form" in low or ("upload" in low and "youtube" in low):
        return None

    path_tok = _extract_path_token(raw)

    # 0. Office convert & PDF merge deterministic routes
    m_conv = re.search(r"\bconvert\s+(.+?)\s+to\s+(pdf|docx|xlsx|csv|txt)\b", raw, flags=re.I)
    if m_conv:
        raw_target = m_conv.group(1).strip().strip("'\"")
        to_fmt = m_conv.group(2).lower()
        target_tok = path_tok or raw_target
        ext_hint: Optional[str] = None
        low_t = raw_target.lower()
        if "word" in low_t or "docx" in low_t:
            ext_hint = "docx"
        elif "excel" in low_t or "xlsx" in low_t:
            ext_hint = "xlsx"
        elif "csv" in low_t:
            ext_hint = "csv"
        elif "pptx" in low_t or "powerpoint" in low_t:
            ext_hint = "pptx"
        elif "pdf" in low_t:
            ext_hint = "pdf"
        return {
            "route": "office_convert",
            "target": target_tok,
            "is_path": bool(path_tok),
            "ext_hint": ext_hint,
            "to_fmt": to_fmt,
        }

    if re.search(r"\bmerge\b", low) and re.search(r"\bpdfs?\b", low):
        m_out = re.search(r"--out\s+(['\"]?)([^\s'\"]+)\1", raw)
        out_override = m_out.group(2).rstrip(".,;)?!") if m_out else None
        cleaned_raw = re.sub(r"--out\s+(['\"]?)[^\s'\"]+\1", "", raw)
        all_paths = [m.rstrip(".,;)?!") for m in _TRAILING_PATH_RE.findall(cleaned_raw)]
        return {
            "route": "office_pdf_merge",
            "paths": all_paths,
            "out": out_override,
        }

    # 1. Duplicates: "find duplicates", "duplicate files in <folder>"
    if re.search(r"\bduplicates?\b", low):
        return {"route": "index_duplicates", "path": path_tok}

    # 2. Folder summary: "what's in <folder>", "whats in <folder>", "folder summary <folder>"
    m_whats = re.match(r"^(?:what'?s|what\s+is)\s+in\s+(.+?)\s*\??$", raw, flags=re.I)
    if m_whats:
        target = (path_tok or m_whats.group(1).strip().strip("'\"")).rstrip("?.!")
        return {"route": "index_folder_summary", "path": target}
    if ("folder summary" in low or "summarize folder" in low) and path_tok:
        return {"route": "index_folder_summary", "path": path_tok}

    # 3. Explain file: "explain <file>" (never intercept mail/email references)
    m_explain = re.match(r"^explain(?:\s+the)?(?:\s+file)?\s+(.+)$", raw, flags=re.I)
    if m_explain:
        target = path_tok or m_explain.group(1).strip().strip("'\"").rstrip("?.!")
        if not re.search(r"\b(?:mail|mails|email|emails|gmail|inbox|message|messages)\b", target, flags=re.I):
            return {"route": "index_explain", "target": target, "is_path": bool(path_tok)}

    # 4. Content questions: "which file mentions exam timetable", "what file contains ..."
    if re.search(r"\b(?:which|what)\s+(?:file|files|doc|docs|document|documents)\s+(?:mentions?|contains?|has|talks?\s+about)\b", low) or re.search(
        r"\bfind\s+files?\s+(?:mentioning|containing)\b", low
    ):
        return {"route": "index_ask", "question": raw, "query": _strip_mentions_prefix(raw)}

    # 5. Date queries: "what did I download today", "files changed this week", "recent files"
    if any(
        phrase in low
        for phrase in (
            "download today",
            "downloaded today",
            "changed today",
            "modified today",
            "created today",
            "changed this week",
            "modified this week",
            "downloaded this week",
            "recent files",
            "files from today",
            "files from this week",
        )
    ):
        days = 1 if "today" in low else 7
        matched_exts = [ext for ext in _KNOWN_EXTS if re.search(rf"\b\.?{re.escape(ext)}s?\b", low)]
        return {
            "route": "index_recent",
            "days": days,
            "ext": ",".join(matched_exts) if matched_exts else None,
            "folder": path_tok,
        }

    # 6. Size queries: "biggest videos", "largest pdfs", "biggest files"
    if re.search(r"\b(?:biggest|largest)\b", low) and any(
        w in low for w in ("video", "videos", "file", "files", "pdf", "pdfs", "movie", "movies", "doc", "docs")
    ):
        kind = "video" if any(w in low for w in ("video", "videos", "movie", "movies")) else None
        matched_exts = [ext for ext in _KNOWN_EXTS if re.search(rf"\b\.?{re.escape(ext)}s?\b", low)]
        return {
            "route": "index_biggest",
            "kind": kind,
            "ext": ",".join(matched_exts) if (matched_exts and not kind) else None,
            "folder": path_tok,
        }

    # 7. Location queries: "where is my resume", "locate my timetable"
    if re.match(r"^(?:where\s+is|where\s+are|where's|wheres|locate)\b", low) or (
        low.startswith("find my ") and not path_tok
    ):
        return {"route": "index_where", "query": _strip_where_prefix(raw)}

    # 8. Extension-filtered find in explicit folder: e.g., "list the pdf files in <folder>"
    if any(w in low for w in ("list", "find", "show", "search")) and (
        "file" in low or "pdf" in low or "video" in low or "mp4" in low or "folder" in low or "dir" in low
    ):
        if path_tok:
            matched_exts = [
                ext
                for ext in _KNOWN_EXTS
                if re.search(rf"\b\.?{re.escape(ext)}s?\b", low)
            ]
            if matched_exts:
                return {"route": "files_find", "path": path_tok, "ext": ",".join(matched_exts)}
            if any(w in low for w in ("video", "videos", "movie", "movies")):
                return {"route": "files_find", "path": path_tok, "ext": "mp4,mov,mkv,webm"}
            return {"route": "files_ls", "path": path_tok}

    # 9. File info: e.g. "file info for <path>" / "info about <path>"
    if ("file info" in low or "info on" in low or "info about" in low or "inspect file" in low) and path_tok:
        return {"route": "files_info", "path": path_tok}

    # 10. Allowlisted app/path open: e.g. "open folder <path>" / "open file <path>"
    if path_tok and any(low.startswith(p) for p in ("open folder ", "open file ", "open path ")):
        return {"route": "open_path", "path": path_tok}

    return None


async def execute_local_route(
    route_spec: dict[str, Any],
    *,
    console: Optional[Console] = None,
    provider: Optional[BaseProvider] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    out_path: Optional[str] = None,
) -> bool:
    """Execute a routed local file/index/app task via allowlist-guarded tools."""
    out = console or create_console()
    rtype = route_spec.get("route")

    if rtype == "files_find":
        path_str = str(route_spec["path"])
        ext_str = str(route_spec.get("ext") or "")
        matches = await find(path_str, ext=ext_str or None)
        table = Table(
            title=f"[bold {YELLOW}]⚡ Files matching ({ext_str}) in {Path(path_str).expanduser()}[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
        )
        table.add_column("#", justify="right", width=4)
        table.add_column("Name", style=f"bold {CYAN}")
        table.add_column("Path", style="dim", overflow="fold")
        table.add_column("Size", justify="right", width=10)
        table.add_column("Modified", style="dim", width=20)
        for i, ent in enumerate(matches, 1):
            table.add_row(str(i), ent.name, ent.path, ent.size_human, ent.modified)
        out.print(table)
        return True

    if rtype == "files_ls":
        path_str = str(route_spec["path"])
        entries = await list_dir(path_str)
        table = Table(
            title=f"[bold {YELLOW}]⚡ Files in {Path(path_str).expanduser()}[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
        )
        table.add_column("Type", width=6)
        table.add_column("Name", style=f"bold {CYAN}")
        table.add_column("Size", justify="right", width=10)
        table.add_column("Modified", style="dim", width=20)
        for ent in entries:
            kind = "[purple]dir[/]" if ent.is_dir else "file"
            table.add_row(kind, ent.name + ("/" if ent.is_dir else ""), ent.size_human, ent.modified)
        out.print(table)
        return True

    if rtype == "files_info":
        info = await file_info(str(route_spec["path"]))
        out.print(f"[{CYAN}]{info.name}[/] | {info.kind} | {info.size_human} | {info.modified}")
        return True

    if rtype == "open_path":
        from spark_cli.system import open_path

        opened = open_path(str(route_spec["path"]))
        out.print(f"[{CYAN}]Opened allowlisted path:[/] {opened}")
        return True

    if rtype == "index_where":
        from spark_cli.index.query import check_index_health, render_file_results, search
        from spark_cli.index.store import IndexStore

        query = str(route_spec.get("query") or "")
        with IndexStore() as store:
            health = check_index_health(store)
            hits = search(query, store=store, provider=provider, rerank=provider is not None)
        render_file_results(
            hits,
            title=f"⚡ File Search: {query}",
            console=out,
            health_warning=health,
            show_snippet=True,
            input_fn=input_fn,
        )
        return True

    if rtype == "index_ask":
        from spark_cli.index.query import answer_file_question, render_file_results
        from spark_cli.providers.factory import get_provider

        active_provider = provider
        if active_provider is None:
            try:
                active_provider = get_provider(warn_on_fallback=False)
            except Exception:
                active_provider = None

        question = str(route_spec.get("question") or route_spec.get("query") or "")
        res = answer_file_question(question, provider=active_provider)
        out.print(
            Panel(
                res["answer"],
                title=f"[bold {CYAN}]⚡ File Answer[/]",
                border_style=PURPLE,
                padding=(0, 2),
            )
        )
        render_file_results(
            res["hits"],
            title=f"⚡ Matching Files ({len(res['hits'])})",
            console=out,
            health_warning=res.get("health_warning"),
            show_snippet=True,
            input_fn=input_fn,
        )
        return True

    if rtype == "index_recent":
        from spark_cli.index.query import check_index_health, recent_files, render_file_results
        from spark_cli.index.store import IndexStore

        days = int(route_spec.get("days") or 7)
        with IndexStore() as store:
            health = check_index_health(store)
            rows = recent_files(
                days=days,
                ext=route_spec.get("ext"),
                folder=route_spec.get("folder"),
                store=store,
            )
        render_file_results(
            rows,
            title=f"⚡ Recent Files (last {days} day(s))",
            console=out,
            health_warning=health,
            input_fn=input_fn,
        )
        return True

    if rtype == "index_biggest":
        from spark_cli.index.query import SearchFilters, check_index_health, render_file_results, search
        from spark_cli.index.store import IndexStore

        kind = route_spec.get("kind")
        ext = route_spec.get("ext")
        with IndexStore() as store:
            health = check_index_health(store)
            rows = search(
                "",
                SearchFilters(
                    kind=kind,
                    ext=ext,
                    folder=route_spec.get("folder"),
                    sort_by="size_desc",
                    limit=20,
                ),
                store=store,
                rerank=False,
            )
        label = kind or ext or "files"
        render_file_results(
            rows,
            title=f"⚡ Largest {label}",
            console=out,
            health_warning=health,
            input_fn=input_fn,
        )
        return True

    if rtype == "index_duplicates":
        from spark_cli.index.query import check_index_health, find_duplicates, maybe_prompt_open_folder
        from spark_cli.index.store import IndexStore

        with IndexStore() as store:
            health = check_index_health(store)
            groups = find_duplicates(route_spec.get("path"), store=store)
        if health:
            out.print(f"[{YELLOW}]⚠ {health}[/]")
        if not groups:
            out.print(f"[{CYAN}]No duplicate files found in the local index.[/]")
            return True

        table = Table(
            title=f"[bold {YELLOW}]⚡ Duplicate Files ({len(groups)} group(s))[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
        )
        table.add_column("Group", justify="right", width=6)
        table.add_column("Name", style=f"bold {CYAN}")
        table.add_column("Folder", style=DIM_GRAY)
        table.add_column("Size", justify="right", width=10)
        table.add_column("Modified", style=DIM_GRAY, width=19)
        flat_paths: list[str] = []
        for g_idx, grp in enumerate(groups, 1):
            for f in grp["files"]:
                mod_str = datetime.fromtimestamp(float(f["modified"])).isoformat(timespec="seconds")
                table.add_row(str(g_idx), str(f["name"]), str(f["folder"]), format_size(int(f["size"])), mod_str)
                flat_paths.append(str(f["path"]))
        out.print(table)
        out.print(f"[bold {YELLOW}]Full paths:[/]")
        for i, p in enumerate(flat_paths, 1):
            out.print(f"  {i}. {p}", soft_wrap=True, highlight=False)
        if flat_paths:
            maybe_prompt_open_folder(flat_paths[0], console=out, input_fn=input_fn)
        return True

    if rtype == "index_folder_summary":
        from spark_cli.index.query import folder_summary, maybe_prompt_open_folder
        from spark_cli.providers.factory import get_provider

        active_provider = provider
        if active_provider is None:
            try:
                active_provider = get_provider(warn_on_fallback=False)
            except Exception:
                active_provider = None

        summary = folder_summary(str(route_spec["path"]), provider=active_provider)
        lines = [
            f"[bold {YELLOW}]Folder:[/] {summary['folder']}",
            f"[bold {YELLOW}]Total Files:[/] {summary['total_files']}  [bold {YELLOW}]Total Size:[/] {format_size(summary['total_bytes'])}",
            f"[bold {YELLOW}]Summary:[/] {summary['description']}",
        ]
        if summary["counts_by_kind"]:
            counts_txt = ", ".join(f"{k}: {v}" for k, c in sorted(summary["counts_by_kind"].items()) for v in [c])
            lines.append(f"[bold {YELLOW}]By Type:[/] {counts_txt}")
        out.print(Panel("\n".join(lines), title=f"[bold {CYAN}]⚡ Folder Summary[/]", border_style=PURPLE, padding=(0, 2)))
        if summary["newest_files"]:
            table = Table(
                title=f"[bold {YELLOW}]Newest Files[/]",
                box=box.ROUNDED,
                border_style=PURPLE,
                header_style=f"bold {YELLOW}",
                padding=(0, 1),
            )
            table.add_column("Name", style=f"bold {CYAN}")
            table.add_column("Folder", style=DIM_GRAY)
            table.add_column("Size", justify="right", width=10)
            table.add_column("Modified", style=DIM_GRAY, width=19)
            for f in summary["newest_files"]:
                mod_str = datetime.fromtimestamp(float(f["modified"])).isoformat(timespec="seconds")
                table.add_row(str(f["name"]), str(f["folder"]), format_size(int(f["size"])), mod_str)
            out.print(table)
            out.print(f"[bold {YELLOW}]Full paths:[/]")
            for i, f in enumerate(summary["newest_files"], 1):
                out.print(f"  {i}. {f['path']}", soft_wrap=True, highlight=False)
        maybe_prompt_open_folder(summary["folder"], console=out, input_fn=input_fn)
        return True

    if rtype == "index_explain":
        from spark_cli.index.query import SearchFilters, explain_file, maybe_prompt_open_folder, search
        from spark_cli.providers.factory import get_provider

        target = str(route_spec.get("target") or "")
        target_path: Optional[Path] = None
        if route_spec.get("is_path"):
            target_path = Path(target).expanduser()
        else:
            hits = search(target, SearchFilters(limit=5), rerank=False)
            if not hits:
                out.print(
                    f"[{YELLOW}]Could not find '{target}' in the local index.[/] "
                    "Provide a full path or run [cyan]spark index build[/cyan]."
                )
                return True
            target_path = Path(hits[0]["path"])

        active_provider = provider or get_provider(warn_on_fallback=False)
        res = explain_file(target_path, provider=active_provider)
        out.print(
            Panel(
                f"[bold {YELLOW}]File:[/] {res['path']}\n"
                f"[bold {YELLOW}]Chunks Read:[/] {res['chunks_used']}\n\n"
                f"{res['explanation']}",
                title=f"[bold {CYAN}]⚡ File Explanation[/]",
                border_style=PURPLE,
                padding=(0, 2),
            )
        )
        maybe_prompt_open_folder(res["path"], console=out, input_fn=input_fn)
        return True

    if rtype == "office_convert":
        from spark_cli.index.query import SearchFilters, search
        from spark_cli.index.store import IndexStore
        from spark_cli.office.common import convert_office_file
        from spark_cli.office.recipes import _prompt_confirm_line, resolve_file_or_name

        to_fmt = str(route_spec["to_fmt"])
        target = str(route_spec.get("target") or "")
        ext_hint = route_spec.get("ext_hint")

        if route_spec.get("is_path"):
            src_path = Path(target).expanduser()
        elif any(phrase in target.lower() for phrase in ("this word file", "word file", "this file", "this document")):
            with IndexStore() as store:
                hits = search(
                    "",
                    SearchFilters(ext=ext_hint, sort_by="modified_desc", limit=5),
                    store=store,
                    rerank=False,
                )
            if not hits:
                out.print(
                    f"[{YELLOW}]No matching file found in the local index.[/] "
                    "Provide a file path or run [cyan]spark index build[/cyan]."
                )
                return True
            src_path = Path(hits[0]["path"])
            out.print(f"[{CYAN}]Resolved '{target}' ->[/] {src_path}", highlight=False)
            ans = _prompt_confirm_line(f"Convert '{src_path}' to .{to_fmt}? [y/n]: ", input_fn=input_fn)
            if not ans or ans.strip().lower() not in ("y", "yes"):
                out.print(f"[{YELLOW}]Conversion cancelled.[/]")
                return True
        else:
            src_path = resolve_file_or_name(
                target,
                ext_hint=ext_hint,
                console=out,
                input_fn=input_fn,
                confirm_resolved=True,
            )

        res = convert_office_file(src_path, to_fmt)
        out.print(
            Panel(
                f"[bold {CYAN}]Input:[/] {res['input']}\n[bold {CYAN}]Output:[/] {res['output']}",
                title=f"[bold {YELLOW}]⚡ Converted to .{to_fmt}[/]",
                border_style=PURPLE,
                padding=(0, 2),
            )
        )
        return True

    if rtype == "office_pdf_merge":
        from spark_cli.index.query import SearchFilters, search
        from spark_cli.index.store import IndexStore
        from spark_cli.office.pdf import merge_pdfs
        from spark_cli.office.recipes import _prompt_confirm_line

        pdf_paths = [str(p) for p in (route_spec.get("paths") or [])]
        if len(pdf_paths) < 2:
            with IndexStore() as store:
                hits = search("", SearchFilters(ext="pdf", sort_by="modified_desc", limit=10), store=store, rerank=False)
            if len(hits) < 2:
                out.print(
                    f"[{YELLOW}]Need at least 2 PDF files to merge.[/] "
                    "Pass explicit paths or index your PDFs with [cyan]spark index build[/cyan]."
                )
                return True
            pdf_paths = [str(h["path"]) for h in hits]
            out.print(f"[bold {YELLOW}]Resolved PDFs from index:[/]")
            for idx, p in enumerate(pdf_paths, 1):
                out.print(f"  {idx}. {p}", soft_wrap=True, highlight=False)
            ans = _prompt_confirm_line(f"Merge these {len(pdf_paths)} PDFs? [y/n]: ", input_fn=input_fn)
            if not ans or ans.strip().lower() not in ("y", "yes"):
                out.print(f"[{YELLOW}]PDF merge cancelled.[/]")
                return True

        out_override = out_path or str(route_spec.get("out") or "").strip() or None
        res = merge_pdfs(pdf_paths, out=out_override)
        out.print(
            Panel(
                f"[bold {CYAN}]Merged {len(pdf_paths)} PDFs ({res['total_pages']} pages) ->[/] {res['output']}",
                title=f"[bold {YELLOW}]⚡ PDF Merge Complete[/]",
                border_style=PURPLE,
                padding=(0, 2),
            )
        )
        return True

    return False
