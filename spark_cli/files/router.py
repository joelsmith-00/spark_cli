"""Deterministic natural-language local task routing for file tools, index queries, and allowlisted apps."""

from __future__ import annotations

from datetime import datetime
from difflib import get_close_matches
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

_FOLDER_RE = re.compile(r"(?:in|from|inside|under|folder|dir|at)\s+(@?[~./][^\s'\"]+|@?/[^\s'\"]+)", re.I)
_TRAILING_PATH_RE = re.compile(r"(@?[~./][^\s'\"]+|@?/[^\s'\"]+|[A-Za-z0-9._-]+\.(?:pdf|docx|doc|txt|md))")
_PDF_FILL_VOCAB = (
    "fill",
    "format",
    "sample",
    "template",
    "content",
    "analyze",
    "analyse",
    "pdf",
    "form",
    "using",
    "put",
    "research",
    "paper",
    "type",
    "conference",
    "write",
    "guided",
    "reference",
    "following",
)


def _strip_at(tok: str) -> str:
    return tok[1:] if tok.startswith("@") else tok


def _normalize_fuzzy_intent(raw: str) -> str:
    """Normalize common single-word typos (e.g. 'sampl', 'frmat', 'fll') for routing only."""
    def _rep(m: re.Match[str]) -> str:
        w = m.group(0)
        wl = w.lower()
        if wl in _PDF_FILL_VOCAB or len(wl) < 3 or len(wl) > 10:
            return w
        hit = get_close_matches(wl, _PDF_FILL_VOCAB, n=1, cutoff=0.76)
        return hit[0] if hit else w

    return re.sub(r"\b[a-zA-Z]{3,10}\b", _rep, raw or "").lower()


def _extract_path_token(task: str) -> Optional[str]:
    """Extract a filesystem path token cleanly from a natural-language task."""
    m = _FOLDER_RE.search(task or "")
    if m:
        return _strip_at(m.group(1).rstrip(".,;)?!"))
    m2 = _TRAILING_PATH_RE.search(task or "")
    if m2:
        return _strip_at(m2.group(1).rstrip(".,;)?!"))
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

    # -1b. Workspace-aware natural phrases ("the paper in my spark folder", "use my pdf", "upload the videos in my spark folder")
    if (
        re.search(r"\b(?:upload|publish)\b", low)
        and "video" in low
        and ("spark folder" in low or "spark workspace" in low or "my workspace" in low or "in my spark" in low)
    ):
        if "http://" not in low and "https://" not in low:
            return {"route": "youtube_workspace_upload", "task": raw}

    # Do not intercept browser upload or web URLs (allow local paths whose folder names include 'YouTube')
    if "http://" in low or "https://" in low or "google form" in low or ("upload" in low and "youtube" in low):
        return None

    path_tok = _extract_path_token(raw)
    fuzzy_low = _normalize_fuzzy_intent(raw)

    # -1. PDF analysis & PDF form filling natural-language routes (supports @paths & minor typos)
    raw_no_flags = re.sub(r"--(?:out|ref|content|mode|text)\s+(['\"]?)[^\s'\"]+\1", "", raw)
    all_doc_paths = [_strip_at(p.rstrip(".,;)?!")) for p in re.findall(r"(@?(?:[~./][^\s'\"]+|/[^\s'\"]+|[A-Za-z0-9._-]+\.(?:pdf|docx|txt|md)))", raw_no_flags, re.I)]
    pdf_paths = [p for p in all_doc_paths if p.lower().endswith(".pdf")]
    non_pdf_docs = [p for p in all_doc_paths if Path(p).suffix.lower() in (".txt", ".md", ".docx")]

    # -1a. Guided conference/reference paper flow (Stage 16A): user gives only reference PDF/DOCX + write intent
    ref_doc_paths = [
        p for p in all_doc_paths if Path(p).suffix.lower() in (".pdf", ".docx", ".dotx")
    ]
    non_ref_content_docs = [
        p for p in all_doc_paths if Path(p).suffix.lower() in (".txt", ".md")
    ]
    has_guided_paper_cue = (
        "--content" not in low
        and not non_ref_content_docs
        and not re.search(r"\b(?:fill|put\s+my\s+content|type\s+my\s+research\s+paper)\b", fuzzy_low)
        and (
            "conference paper" in fuzzy_low
            or "guided paper" in fuzzy_low
            or re.search(r"\bwrite\s+(?:a|my)(?:\s+research)?\s+paper\b", fuzzy_low) is not None
            or (
                "paper" in fuzzy_low
                and "write" in fuzzy_low
                and any(k in fuzzy_low for k in ("format", "reference", "following", "using"))
            )
        )
    )
    if has_guided_paper_cue:
        m_resume = re.search(r"--resume\s+([^\s'\"]+)", raw)
        m_ref = re.search(
            r"(?:paper\s+at|format\s+of|reference(?:\s+paper)?(?:\s+at)?|using|following|--ref|-r)\s+(@?[^\s'\"]+\.(?:pdf|docx|dotx))\b",
            raw,
            re.I,
        )
        ref_target = (
            _strip_at(m_ref.group(1).rstrip(".,;)?!"))
            if m_ref
            else (ref_doc_paths[0] if ref_doc_paths else path_tok)
        )
        has_ws_paper_phrase = (
            re.search(r"\b(?:the|my|a)\s+paper\b", fuzzy_low) is not None
            and ("spark folder" in fuzzy_low or "workspace" in fuzzy_low or "in my spark" in fuzzy_low)
        )
        if not ref_target and has_ws_paper_phrase:
            from spark_cli.workspace.resolver import find_workspace_candidates

            cands = find_workspace_candidates("", preferred_subfolders=("papers",), extensions=(".pdf", ".docx", ".dotx"))
            if len(cands) == 1:
                ref_target = str(cands[0])
        return {
            "route": "paper_guided",
            "ref": ref_target,
            "path": ref_target or "",
            "resume": m_resume.group(1) if m_resume else None,
            "docs": ("google docs" in low or "in docs" in low or "--docs" in low),
            "headless": "--headless" in low,
            "yes": "--yes" in low,
        }

    if pdf_paths and re.search(r"\b(?:analyze|analyse|inspect|classify)\b", fuzzy_low) and not re.search(r"\b(?:fill|put|format)\b", fuzzy_low):
        return {"route": "pdf_analyze", "path": pdf_paths[0]}

    has_ws_pdf_phrase = (
        ("use my pdf" in fuzzy_low or "fill my pdf" in fuzzy_low or "pdf in my spark" in fuzzy_low or "pdf in my workspace" in fuzzy_low)
        and re.search(r"\b(?:use|fill|put|content|format)\b", fuzzy_low) is not None
    )
    has_fill_pdf_cue = (
        bool(pdf_paths)
        and (
            (re.search(r"\bfill\b", fuzzy_low) and ("pdf" in fuzzy_low or "form" in fuzzy_low or "format" in fuzzy_low or "sample" in fuzzy_low or "content" in fuzzy_low or "paper" in fuzzy_low))
            or (re.search(r"\b(?:format\s+of|sample\s+pdf|use\s+the\s+sample|same\s+format|in\s+this\s+format)\b", fuzzy_low) and re.search(r"\b(?:content|fill|put|in\s+it|using|paper|type)\b", fuzzy_low))
            or ("research paper" in fuzzy_low and ("format" in fuzzy_low or "template" in fuzzy_low))
        )
    ) or (
        re.search(r"\b(?:type\s+my\s+(?:research\s+)?paper|fill\s+this\s+paper\s+template)\b", fuzzy_low) is not None
        and ("format" in fuzzy_low or "template" in fuzzy_low or "content" in fuzzy_low)
    ) or has_ws_pdf_phrase
    if has_fill_pdf_cue:
        m_out = re.search(r"--out\s+(['\"]?)([^\s'\"]+)\1", raw)
        m_mode = re.search(r"--mode\s+([a-zA-Z_-]+)", raw)
        m_ref = re.search(r"(?:format\s+of|sample\s+pdf(?:\s+at)?|ref|template|using)\s+(@?[^\s'\"]+\.pdf)\b", raw, re.I)
        ref_pdf = _strip_at(m_ref.group(1).rstrip(".,;)?!")) if m_ref else (pdf_paths[0] if pdf_paths else None)
        if not ref_pdf and has_ws_pdf_phrase:
            from spark_cli.workspace.resolver import find_workspace_candidates

            cands = find_workspace_candidates("", preferred_subfolders=("pdf", "papers"), extensions=(".pdf",))
            if len(cands) == 1:
                ref_pdf = str(cands[0])
        content_file = non_pdf_docs[0] if non_pdf_docs else None
        inline_text: Optional[str] = None
        if content_file is None:
            m_with = re.search(r"\b(?:with|content[:\s]+)\s*(.+)$", raw, re.I)
            if m_with and (not ref_pdf or ref_pdf not in m_with.group(1)):
                cand_inline = m_with.group(1).strip()
                if cand_inline.lower() not in ("my content", "the content", "content", "same format"):
                    inline_text = cand_inline
        mode_val = m_mode.group(1).lower() if m_mode else ("document" if ("paper" in fuzzy_low or "research" in fuzzy_low) else "auto")
        return {
            "route": "pdf_fill",
            "ref": ref_pdf,
            "content": content_file,
            "text": inline_text,
            "out": m_out.group(2).rstrip(".,;)?!") if m_out else None,
            "mode": mode_val,
            "flatten": "--flatten" in low,
            "preview": "--preview" in low,
            "blank_images": False if "--keep-images" in low else (True if "--blank-images" in low else None),
            "to_google_docs": "--to-google-docs" in low,
            "yes": "--yes" in low,
        }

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

    # 5. Date queries: "what did I download today", "files changed this week", "recent files", "recent"
    if re.match(r"^recent(?:\s+(?:pdf|docx|txt|md|mp4|files?)s?)?$", low) or any(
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
    headless: Optional[bool] = None,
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

    if rtype == "pdf_analyze":
        from spark_cli.pdfx.analyze import analyze_pdf

        an = analyze_pdf(str(route_spec["path"]))
        rows = [
            f"[bold {CYAN}]File:[/] {an.path}",
            f"[bold {CYAN}]Classification:[/] [bold {YELLOW}]{an.classification}[/]  ([dim]engine: {an.engine}, pages: {an.page_count}[/])",
            f"[bold {CYAN}]Body Font:[/] {an.body_font} {an.body_font_size}pt",
            f"[bold {CYAN}]Counts:[/] fields={len(an.fields)}, blank_regions={len(an.regions)}, checkboxes={len(an.checkboxes)}, images={len(an.images)}",
        ]
        if an.notes:
            rows.append(f"[{YELLOW}]Notes:[/] {'; '.join(an.notes)}")
        out.print(Panel("\n".join(rows), title=f"[bold {YELLOW}]⚡ PDF Analysis[/]", border_style=PURPLE, padding=(0, 2)))
        return True

    if rtype == "paper_guided":
        import os
        from spark_cli.browser import BrowserSession
        from spark_cli.config import load_config
        from spark_cli.paper.collector import collect_paper_content
        from spark_cli.paper.docs_writer import execute_google_docs_paper
        from spark_cli.ui.theme import GREEN

        active_provider = provider
        if active_provider is None:
            try:
                from spark_cli.providers.factory import get_provider

                active_provider = get_provider(warn_on_fallback=False)
            except Exception:
                active_provider = None
        project = await collect_paper_content(
            ref_path=route_spec.get("ref"),
            resume_id=route_spec.get("resume"),
            provider=active_provider,
            console=out,
            input_fn=input_fn,
            yes=bool(route_spec.get("yes")),
        )
        if project.status in ("approved", "completed"):
            should_docs = bool(route_spec.get("docs"))
            if not should_docs and not route_spec.get("yes"):
                from spark_cli.office.recipes import _prompt_confirm_line

                ans = _prompt_confirm_line("Write approved paper in Google Docs now? [y/n] ", input_fn=input_fn)
                should_docs = bool(ans and ans.strip().lower() in ("y", "yes"))
            if should_docs:
                cfg = load_config()
                eff_headless = (
                    headless
                    if headless is not None
                    else (True if route_spec.get("headless") else cfg.headless)
                )
                docs_url = "https://docs.new?hl=en"
                drive_url = "https://drive.google.com/drive/u/0/my-drive?hl=en"
                env_docs = os.environ.get("SPARK_TEST_DOCS_URL", "").strip()
                if env_docs.startswith(("http://127.0.0.1:", "http://localhost:")):
                    docs_url = env_docs
                env_drive = os.environ.get("SPARK_TEST_DRIVE_URL", "").strip()
                if env_drive.startswith(("http://127.0.0.1:", "http://localhost:")):
                    drive_url = env_drive
                async with BrowserSession(
                    profile=cfg.profile,
                    headless=eff_headless,
                    downloads_dir=out_path or cfg.downloads_dir,
                    config=cfg,
                ) as sess:
                    res = await execute_google_docs_paper(
                        project,
                        sess,
                        docs_url=docs_url,
                        drive_url=drive_url,
                        dl_dir=out_path,
                        provider=active_provider,
                        config=cfg,
                        ui=out,
                        yes=bool(route_spec.get("yes")),
                        input_fn=input_fn,
                    )
                fid_val = res.outputs.get("fidelity_score")
                aspects_map = res.outputs.get("aspect_scores") or {}
                aspects_line = ", ".join(f"{k}={v:.2f}" for k, v in aspects_map.items()) if aspects_map else "-"
                out.print(
                    Panel(
                        f"Route: {res.outputs.get('route_used') or '-'}\n"
                        f"Title: {res.outputs.get('title')}\n"
                        f"Google Docs URL: {res.outputs.get('doc_url') or '-'}\n"
                        f"Word (.docx): {res.outputs.get('docx_path') or '-'}\n"
                        f"PDF (.pdf): {res.outputs.get('pdf_path') or '-'}\n"
                        f"Verification: {res.outputs.get('verification') or '-'}\n"
                        f"Fidelity Score: {f'{fid_val:.2f}' if isinstance(fid_val, (int, float)) else '-'}\n"
                        f"Aspect Scores: {aspects_line}\n"
                        f"Side-by-side PNG: {res.outputs.get('side_by_side_path') or '-'}",
                        title=f"[bold {YELLOW}]⚡ Google Docs Paper Complete[/]",
                        border_style=GREEN,
                    )
                )
        return True

    if rtype == "pdf_fill":
        from spark_cli.pdfx.fill import run_pdf_fill_workflow

        active_provider = provider
        if active_provider is None:
            try:
                from spark_cli.providers.factory import get_provider

                active_provider = get_provider(warn_on_fallback=False)
            except Exception:
                active_provider = None
        await run_pdf_fill_workflow(
            ref=route_spec.get("ref"),
            content=route_spec.get("content"),
            text=route_spec.get("text"),
            out=out_path or route_spec.get("out"),
            mode=str(route_spec.get("mode") or "auto"),
            flatten=bool(route_spec.get("flatten")),
            preview=bool(route_spec.get("preview")),
            yes=bool(route_spec.get("yes")),
            blank_images=route_spec.get("blank_images"),
            to_google_docs=bool(route_spec.get("to_google_docs")),
            provider=active_provider,
            console=out,
            input_fn=input_fn,
        )
        return True

    if rtype == "youtube_workspace_upload":
        from spark_cli.recipes.runner import run_recipe
        from spark_cli.workspace.manager import get_workspace_root, is_workspace_initialized

        if not is_workspace_initialized():
            out.print(
                f"[{YELLOW}]Spark workspace is not initialized yet.[/] Run [cyan]spark workspace init[/] first."
            )
            return True
        videos_dir = get_workspace_root() / "videos"
        out.print(f"[{CYAN}]Resolved YouTube upload folder ->[/] {videos_dir}")
        await run_recipe(
            "youtube-upload",
            raw_inputs={"folder": str(videos_dir)},
            console=out,
            input_fn=input_fn,
        )
        return True

    return False
