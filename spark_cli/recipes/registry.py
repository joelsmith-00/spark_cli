"""Recipe registry, RAG indexing, semantic/keyword routing, and input extraction."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
from typing import Any, Optional

from spark_cli.agent.actions import _parse_dict_tolerantly, _strip_markdown_fences
from spark_cli.config import SparkConfig, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.rag.retriever import retrieve
from spark_cli.rag.store import RAGStore
from spark_cli.recipes.attendance_form import AttendanceFormRecipe
from spark_cli.recipes.base import Recipe
from spark_cli.recipes.data_scraper import DataScraperRecipe
from spark_cli.recipes.forms.google_form import GoogleFormRecipe
from spark_cli.recipes.loader import discover_user_recipes
from spark_cli.recipes.page_summarizer import PageSummarizerRecipe
from spark_cli.recipes.quiz_from_pdf import QuizFromPdfRecipe
from spark_cli.recipes.youtube_upload import YouTubeUploadRecipe

_URL_IN_TASK_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)


def get_builtin_recipes() -> list[Recipe]:
    """Return built-in Spark recipes."""
    from spark_cli.classroom.downloader import ClassroomDownloadRecipe
    from spark_cli.docs.documents import (
        MeetingMinutesRecipe,
        NoticeRecipe,
        ReportOutlineRecipe,
    )
    from spark_cli.docs.letters.google_docs import GoogleDocLetterRecipe
    from spark_cli.office.recipes import (
        ExcelFromTextRecipe,
        FixDocumentRecipe,
        MakeSlidesRecipe,
        SummarizeDocumentRecipe,
    )
    from spark_cli.mail.reader import GmailSearchRecipe
    from spark_cli.mail.sender import GmailSendFilesRecipe
    from spark_cli.office.fill_template import FillTemplateRecipe
    from spark_cli.office.template_builder import DocFromReferenceRecipe
    from spark_cli.paper.docs_writer import GoogleDocPaperRecipe
    from spark_cli.pdfx.fill import PdfFillRecipe

    return [
        PageSummarizerRecipe(),
        GoogleFormRecipe(),
        AttendanceFormRecipe(),
        QuizFromPdfRecipe(),
        DataScraperRecipe(),
        YouTubeUploadRecipe(),
        GoogleDocLetterRecipe(),
        GoogleDocPaperRecipe(),
        MeetingMinutesRecipe(),
        NoticeRecipe(),
        ReportOutlineRecipe(),
        SummarizeDocumentRecipe(),
        MakeSlidesRecipe(),
        ExcelFromTextRecipe(),
        FixDocumentRecipe(),
        DocFromReferenceRecipe(),
        FillTemplateRecipe(),
        PdfFillRecipe(),
        ClassroomDownloadRecipe(),
        GmailSearchRecipe(),
        GmailSendFilesRecipe(),
    ]


def list_all_recipes() -> list[Recipe]:
    """Return built-in, user YAML, and enabled hash-verified plugin recipes."""
    builtin = get_builtin_recipes()
    user = discover_user_recipes()
    try:
        from spark_cli.plugins.manager import discover_plugin_recipes

        plugin_recipes = discover_plugin_recipes()
    except Exception:
        plugin_recipes = []
    seen = {r.name for r in builtin}
    combined = list(builtin)
    for ur in [*user, *plugin_recipes]:
        if ur.name not in seen:
            combined.append(ur)
            seen.add(ur.name)
    return combined


def get_recipe_by_name(name: str) -> Optional[Recipe]:
    """Lookup a built-in or user YAML recipe by name (case-insensitive)."""
    target = (name or "").strip().lower()
    for r in list_all_recipes():
        if r.name.lower() == target:
            return r
    return None


def index_recipes_in_rag(
    recipes: Optional[list[Recipe]] = None,
    *,
    config: Optional[SparkConfig] = None,
    provider: Optional[BaseProvider] = None,
    store: Optional[RAGStore] = None,
) -> int:
    """Index each recipe's description and keywords into Stage 2's ``recipes`` collection."""
    items = recipes if recipes is not None else list_all_recipes()
    if not items:
        return 0
    try:
        from spark_cli.providers.factory import get_provider

        cfg = config or load_config()
        emb_provider = provider or get_provider(config=cfg, warn_on_fallback=False)
        rag_store = store or RAGStore()
        ids = [f"recipe_{r.name}" for r in items]
        docs = [
            f"{r.name}: {r.description} Keywords: {', '.join(r.keywords)}"
            for r in items
        ]
        vecs = emb_provider.embed(docs)
        if not vecs:
            return 0
        metas = [
            {"recipe": r.name, "source": f"recipe:{r.source}"}
            for r in items
        ]
        rag_store.add_chunks("recipes", ids=ids, documents=docs, embeddings=vecs, metadatas=metas)
        return len(ids)
    except Exception:
        return 0


def strip_leading_spark_command(task: str) -> str:
    """Strip an accidental leading ``spark`` CLI prefix inside interactive prompts or NL routing."""
    raw = (task or "").strip()
    if not raw:
        return ""
    m = re.match(r"^spark(?:\s+|$)(.*)$", raw, flags=re.I | re.S)
    return m.group(1).strip() if m else raw


def parse_google_form_command_flags(task: str) -> Optional[dict[str, Any]]:
    """Deterministically parse ``form build ...``, ``form ...``, and explicit form CLI flags."""
    cleaned = strip_leading_spark_command(task)
    if not cleaned:
        return None
    try:
        tokens = shlex.split(cleaned)
    except ValueError:
        tokens = cleaned.split()
    if not tokens:
        return None

    low_tokens = [t.lower() for t in tokens]
    url_override: Optional[str] = None
    if low_tokens and low_tokens[0].startswith(("http://", "https://")) and len(tokens) >= 2:
        url_override = tokens[0]
        rest_str = strip_leading_spark_command(" ".join(tokens[1:]))
        try:
            tokens = shlex.split(rest_str)
        except ValueError:
            tokens = rest_str.split()
        low_tokens = [t.lower() for t in tokens]
        if not tokens:
            return None

    is_cli_form_cmd = low_tokens[0] in ("form", "/form", "google-form", "form-draft")
    has_explicit_flags = any(
        t.startswith(("--questions", "-n", "--type", "--quiz", "--email", "--topic", "--copy"))
        for t in low_tokens
    )
    if not is_cli_form_cmd and not has_explicit_flags:
        return None

    idx = 1 if is_cli_form_cmd else 0
    if is_cli_form_cmd and idx < len(tokens) and tokens[idx].lower() == "build":
        idx += 1

    out: dict[str, Any] = {}
    if url_override:
        out["forms_url"] = url_override
        out["url"] = url_override
    pos: list[str] = []
    while idx < len(tokens):
        tok = tokens[idx]
        tl = tok.lower()
        if tl in ("--questions", "-n") and idx + 1 < len(tokens):
            try:
                out["questions"] = max(1, min(30, int(tokens[idx + 1])))
            except ValueError:
                pass
            idx += 2
            continue
        if tl.startswith("--questions="):
            try:
                out["questions"] = max(1, min(30, int(tl.split("=", 1)[1])))
            except ValueError:
                pass
            idx += 1
            continue
        if tl in ("--type", "-t") and idx + 1 < len(tokens):
            out["type"] = tokens[idx + 1].strip()
            idx += 2
            continue
        if tl.startswith("--type="):
            out["type"] = tok.split("=", 1)[1].strip()
            idx += 1
            continue
        if tl == "--topic" and idx + 1 < len(tokens):
            out["topic"] = tokens[idx + 1].strip()
            idx += 2
            continue
        if tl.startswith("--topic="):
            out["topic"] = tok.split("=", 1)[1].strip()
            idx += 1
            continue
        if tl == "--quiz":
            out["quiz"] = True
            idx += 1
            continue
        if tl == "--email":
            out["email"] = True
            idx += 1
            continue
        if tl == "--copy":
            out["copy"] = True
            idx += 1
            continue
        if tl in ("--yes", "-y"):
            out["yes"] = True
            idx += 1
            continue
        if tl in ("--show", "--headless", "--no-dashboard", "--yolo"):
            idx += 1
            continue
        if tl in ("--profile", "--out", "--model", "--provider") and idx + 1 < len(tokens):
            idx += 2
            continue
        pos.append(tok)
        idx += 1

    if "topic" not in out and pos:
        out["topic"] = " ".join(pos).strip()
    if not str(out.get("topic") or "").strip():
        return None
    out.setdefault("questions", 5)
    out.setdefault("type", "mcq")
    out.setdefault("quiz", False)
    out.setdefault("email", False)
    out.setdefault("copy", False)
    return out


def _strip_quoted_and_titled_segments(task: str, topic_hint: Optional[str] = None) -> str:
    """Remove quoted title/topic strings so words like 'Quiz' inside a title don't trigger quiz mode."""
    txt = re.sub(r'"[^"]*"|\'[^\']*\'', " ", task or "")
    txt = re.sub(r"\btitle\s+[^,.;]+", " ", txt, flags=re.I)
    if topic_hint and topic_hint.strip():
        txt = txt.replace(topic_hint.strip(), " ")
    return txt.lower()


def _infer_form_quiz_from_nl(task: str, topic_hint: Optional[str] = None) -> bool:
    """Enable quiz mode ONLY when requested explicitly (flag, quiz form, answers, points), not merely a 'Quiz' title."""
    cleaned = strip_leading_spark_command(task)
    if re.search(r"(?:^|\s)--quiz(?:\s|$)", cleaned, flags=re.I):
        return True
    non_title_low = _strip_quoted_and_titled_segments(cleaned, topic_hint=topic_hint)
    return bool(
        re.search(
            r"\b(?:quiz\s+(?:form|mode)|make\s+a\s+quiz|as\s+a\s+quiz|answer\s+key|correct\s+answers?|points?\s+per\s+question|with\s+points?)\b",
            non_title_low,
        )
    )


_RECIPE_TYPO_VOCAB = (
    "google",
    "form",
    "forms",
    "feedback",
    "create",
    "build",
    "quiz",
    "questions",
    "classroom",
    "classrooms",
    "download",
    "notes",
    "letter",
    "leave",
    "gmail",
    "mails",
    "explain",
    "second",
    "template",
    "slides",
    "reference",
    "youtube",
    "upload",
    "preview",
)


def _fuzzy_normalize_recipe_text(task_low: str) -> str:
    """Correct common single-word typing slips for recipe keyword scoring."""
    from difflib import get_close_matches

    def _rep(m: re.Match[str]) -> str:
        w = m.group(0)
        if w in _RECIPE_TYPO_VOCAB or len(w) < 3 or len(w) > 12:
            return w
        hit = get_close_matches(w, _RECIPE_TYPO_VOCAB, n=1, cutoff=0.78)
        return hit[0] if hit else w

    return re.sub(r"\b[a-z]{3,12}\b", _rep, task_low)


def _keyword_match_score(task: str, recipe: Recipe) -> float:
    """Compute a deterministic [0.0, 1.0] keyword & phrase match score."""
    cleaned_task = strip_leading_spark_command(task)
    task_low = cleaned_task.strip().lower()
    if not task_low:
        return 0.0
    if recipe.name == "google-form" and parse_google_form_command_flags(cleaned_task) is not None:
        return 0.96

    fuzzy_task_low = _fuzzy_normalize_recipe_text(task_low)

    best = 0.0
    name_low = recipe.name.lower().replace("-", " ")
    if recipe.name.lower() in task_low or name_low in task_low:
        best = max(best, 0.9)

    for kw in recipe.keywords:
        kw_low = kw.strip().lower()
        if not kw_low:
            continue
        if re.search(r"\b" + re.escape(kw_low) + r"\b", task_low):
            weight = 0.78 if len(kw_low.split()) >= 3 else (0.72 if " " in kw_low else 0.55)
            best = max(best, weight)
        elif re.search(r"\b" + re.escape(kw_low) + r"\b", fuzzy_task_low):
            weight = 0.74 if len(kw_low.split()) >= 3 else (0.68 if " " in kw_low else 0.50)
            best = max(best, weight)

    # Token overlap over meaningful content keywords (exclude stopwords so 2 stopwords like 'what'/'the' never match)
    _STOPWORDS = frozenset(
        {"the", "and", "for", "from", "what", "which", "this", "that", "with", "into", "your", "are", "how", "all"}
    )
    task_tokens = set(re.findall(r"[a-z0-9]{3,}", task_low)) - _STOPWORDS
    kw_tokens = set()
    for kw in recipe.keywords:
        kw_tokens.update(re.findall(r"[a-z0-9]{3,}", kw.lower()))
    kw_tokens -= _STOPWORDS
    shared = task_tokens & kw_tokens
    if kw_tokens and len(shared) >= 2:
        overlap = len(shared) / max(1, min(len(task_tokens), len(kw_tokens)))
        best = max(best, min(0.8, overlap * 0.65))

    # URL presence slightly reinforces recipes expecting a URL when keyword already matched
    has_url = bool(_URL_IN_TASK_RE.search(task_low))
    if best >= 0.4 and any(inp.name == "url" for inp in recipe.inputs) and has_url:
        best = min(1.0, best + 0.15)
    # Disambiguate summarize-document vs page-summarizer when no URL/webpage cue is present
    if best >= 0.4 and recipe.name == "summarize-document" and not has_url:
        if not any(w in task_low for w in ("page", "website", "webpage", "url", "http")):
            best = min(1.0, best + 0.20)
    # Prioritize fill-template whenever the user explicitly asks to fill a canva/ppt template
    if recipe.name == "fill-template":
        if re.search(r"\bfill\b", task_low) and any(w in task_low for w in ("template", "canva", "ppt", "pptx", "slide", "presentation")):
            best = max(best, 0.94)
        elif "canva" in task_low:
            best = max(best, 0.88)
    elif recipe.name == "make-slides" and re.search(r"\bfill\b.*\b(template|canva|ppt|pptx)\b", task_low):
        best = min(best, 0.30)
    elif recipe.name == "fill-pdf" and not any(w in task_low for w in ("pdf", "acroform", "paper", "flat form")):
        best = min(best, 0.15)
    return round(best, 4)


def match_recipe(
    task: str,
    *,
    config: Optional[SparkConfig] = None,
    provider: Optional[BaseProvider] = None,
    store: Optional[RAGStore] = None,
) -> tuple[Optional[Recipe], float]:
    """Match a natural language task to the best registered recipe using keywords + RAG."""
    cfg = config or load_config()
    recipes = list_all_recipes()
    if not recipes:
        return None, 0.0

    rag_scores: dict[str, float] = {}
    if provider is not None:
        try:
            index_recipes_in_rag(recipes, config=cfg, provider=provider, store=store)
            hits = retrieve(
                task,
                collections="recipes",
                k=3,
                store=store or RAGStore(),
                provider=provider,
            )
            for h in hits:
                rname = str(h.get("metadata", {}).get("recipe", ""))
                if rname:
                    rag_scores[rname] = max(rag_scores.get(rname, 0.0), float(h.get("score", 0.0)))
        except Exception:
            pass

    best_recipe: Optional[Recipe] = None
    best_score = 0.0

    for recipe in recipes:
        kw_score = _keyword_match_score(task, recipe)
        rag_sim = rag_scores.get(recipe.name, 0.0)
        # Combine keyword signal cleanly with RAG similarity (RAG alone cannot override unrelated keywords below threshold)
        score = kw_score if rag_sim <= 0 else round(max(kw_score, 0.7 * kw_score + 0.3 * rag_sim), 4)
        if score > best_score:
            best_score = score
            best_recipe = recipe

    if best_recipe is not None and best_score >= cfg.recipe_match_threshold:
        return best_recipe, best_score
    return None, best_score


def build_input_extraction_schema(recipe: Recipe) -> dict[str, Any]:
    """Build strict JSON schema for extracting a recipe's inputs from natural language."""
    props: dict[str, Any] = {}
    req: list[str] = []
    for inp in recipe.inputs:
        req.append(inp.name)
        if inp.type == "bool":
            props[inp.name] = {"type": ["boolean", "null"]}
        elif inp.type == "int":
            props[inp.name] = {"type": ["integer", "null"]}
        else:
            props[inp.name] = {"type": ["string", "null"]}
    return {
        "type": "object",
        "properties": props,
        "required": req,
        "additionalProperties": False,
    }


async def extract_recipe_inputs(
    recipe: Recipe,
    task: str,
    url: Optional[str],
    provider: BaseProvider,
) -> dict[str, Any]:
    """Extract typed inputs for ``recipe`` from task + URL with ONE forced-JSON LLM call."""
    if not recipe.inputs:
        return {}

    if recipe.name == "google-form":
        cli_parsed = parse_google_form_command_flags(task)
        if cli_parsed is not None:
            if url:
                cli_parsed["forms_url"] = url
                cli_parsed["url"] = url
            return recipe.resolve_inputs(cli_parsed)

    if recipe.name in ("google-doc-letter", "meeting-minutes", "notice", "report-outline"):
        doc_inputs: dict[str, Any] = {"request": (task or "").strip()}
        if url:
            doc_inputs["url"] = url
        else:
            m = _URL_IN_TASK_RE.search(task or "")
            if m:
                doc_inputs["url"] = m.group(0).rstrip(".,;)")
        if " --local" in f" {(task or '').lower()}":
            doc_inputs["local"] = True
        return recipe.resolve_inputs(doc_inputs)

    if recipe.name in ("summarize-document", "fix-document"):
        cleaned_task = (task or "").strip()
        target = re.sub(
            r"^(?:summarize|summary\s+of|proofread|fix|edit)\s+(?:the\s+|this\s+|document\s+|file\s+)*",
            "",
            cleaned_task,
            flags=re.I,
        ).strip().strip("'\"")
        fmt_val = "md" if re.search(r"\bmarkdown\b|\.md\b", cleaned_task, re.I) else "docx"
        out_inputs: dict[str, Any] = {"file": target or cleaned_task}
        if recipe.name == "summarize-document":
            out_inputs["format"] = fmt_val
        return recipe.resolve_inputs(out_inputs)

    if recipe.name == "make-slides":
        cleaned_task = (task or "").strip()
        topic = re.sub(
            r"^(?:make|create|build|generate)\s+(?:a\s+)?(?:ppt|pptx|powerpoint|slides?|deck|presentation)\s*(?:on|about|for)?\s*",
            "",
            cleaned_task,
            flags=re.I,
        ).strip()
        slides_inputs: dict[str, Any] = {"topic": topic or cleaned_task}
        m_cnt = re.search(r"\b(\d{1,2})\s+slides?\b", cleaned_task, re.I)
        if m_cnt:
            slides_inputs["slides"] = int(m_cnt.group(1))
        m_file = re.search(r"(?:from|using)\s+([~./][^\s'\"]+|/[^\s'\"]+)", cleaned_task, re.I)
        if m_file:
            slides_inputs["file"] = m_file.group(1).rstrip(".,;)")
        return recipe.resolve_inputs(slides_inputs)

    if recipe.name == "excel-from-text":
        cleaned_task = (task or "").strip()
        text_body = re.sub(
            r"^(?:create|make|convert|turn)?\s*(?:an?\s+)?(?:excel|spreadsheet|table)\s*(?:from\s+text|from|to\s+excel)?[:\s]*",
            "",
            cleaned_task,
            flags=re.I,
        ).strip()
        return recipe.resolve_inputs({"text": text_body or cleaned_task})

    if recipe.name == "fill-template":
        cleaned_task = (task or "").strip()
        ft_inputs: dict[str, Any] = {}
        eff_url = url
        if not eff_url:
            m_u = _URL_IN_TASK_RE.search(cleaned_task)
            if m_u:
                eff_url = m_u.group(0).rstrip(".,;)")
        if eff_url:
            ft_inputs["canva"] = eff_url
            ft_inputs["url"] = eff_url
        ft_inputs["mode"] = (
            "canva-live" if re.search(r"--mode\s+canva-live\b|\bcanva-live\b", cleaned_task, re.I) else "pptx"
        )
        m_tpl = re.search(r"([~./]?[^\s'\"]+\.pptx)\b", cleaned_task, re.I)
        if m_tpl:
            ft_inputs["template"] = m_tpl.group(1)
        m_cnt_file = re.search(r"([~./]?[^\s'\"]+\.(?:docx|txt|md))\b", cleaned_task, re.I)
        if m_cnt_file:
            ft_inputs["content"] = m_cnt_file.group(1)
        elif not m_tpl and eff_url:
            # Allow routing a Canva URL directly so generate() can emit the pptx guidance note cleanly
            ft_inputs["text"] = cleaned_task
        else:
            m_with = re.search(r"\bwith\s+(.+)$", cleaned_task, re.I)
            ft_inputs["text"] = m_with.group(1).strip() if m_with else cleaned_task
        return recipe.resolve_inputs(ft_inputs)

    if recipe.name == "fill-pdf":
        cleaned_task = (task or "").strip()
        pf_inputs: dict[str, Any] = {}
        pdfs = [p.lstrip("@").rstrip(".,;)?!") for p in re.findall(r"(@?(?:[~./][^\s'\"]+|/[^\s'\"]+)\.pdf)\b", cleaned_task, re.I)]
        others = [p.lstrip("@").rstrip(".,;)?!") for p in re.findall(r"(@?(?:[~./][^\s'\"]+|/[^\s'\"]+)\.(?:txt|md|docx))\b", cleaned_task, re.I)]
        if pdfs:
            pf_inputs["ref"] = pdfs[0]
        if others:
            pf_inputs["content"] = others[0]
        else:
            m_w = re.search(r"\bwith\s+(.+)$", cleaned_task, re.I)
            if m_w:
                pf_inputs["text"] = m_w.group(1).strip()
        m_out = re.search(r"--out\s+([^\s'\"]+)", cleaned_task, re.I)
        if m_out:
            pf_inputs["out"] = m_out.group(1)
        m_mode = re.search(r"--mode\s+([a-zA-Z_-]+)", cleaned_task, re.I)
        if m_mode:
            pf_inputs["mode"] = m_mode.group(1).lower()
        if "--flatten" in cleaned_task.lower():
            pf_inputs["flatten"] = True
        if "--preview" in cleaned_task.lower():
            pf_inputs["preview"] = True
        if "--yes" in cleaned_task.lower():
            pf_inputs["yes"] = True
        if "ref" in pf_inputs:
            return recipe.resolve_inputs(pf_inputs)

    if recipe.name == "doc-from-reference":
        cleaned_task = (task or "").strip()
        dfr_inputs: dict[str, Any] = {}
        ref_matches = re.findall(r"([~/][^\s'\"]+\.(?:docx|dotx|pdf)|\.?/[^\s'\"]+\.(?:docx|dotx|pdf))", cleaned_task, re.I)
        cnt_matches = re.findall(r"([~/][^\s'\"]+\.(?:docx|md|txt)|\.?/[^\s'\"]+\.(?:docx|md|txt))", cleaned_task, re.I)
        if ref_matches:
            dfr_inputs["template"] = ref_matches[0].rstrip(".,;)")
        for cm in cnt_matches:
            c_clean = cm.rstrip(".,;)")
            if c_clean != dfr_inputs.get("template"):
                dfr_inputs["content"] = c_clean
                break
        m_out = re.search(r"--out\s+([^\s'\"]+)", cleaned_task, re.I)
        if m_out:
            dfr_inputs["out"] = m_out.group(1)
        if "--yes" in cleaned_task.lower():
            dfr_inputs["yes"] = True
        if "template" in dfr_inputs and "content" in dfr_inputs:
            return recipe.resolve_inputs(dfr_inputs)

    if recipe.name == "classroom-download":
        cleaned_task = (task or "").strip()
        low_c = _fuzzy_normalize_recipe_text(cleaned_task.lower())
        cls_inputs: dict[str, Any] = {}
        if url:
            cls_inputs["url"] = url
        if re.search(
            r"\b(?:list|show|what\s+are)\s+(?:my\s+)?(?:google\s+)?(?:classroom\s+)?(?:classes|classrooms?|courses)\b",
            low_c,
        ):
            cls_inputs["class_name"] = "__list__"
            return recipe.resolve_inputs(cls_inputs)
        m_lim = re.search(r"\b(?:cap|max|limit)\s+(\d+)\b", low_c)
        if m_lim:
            cls_inputs["max_files"] = int(m_lim.group(1))
        task_no_lim = re.sub(r"\b(?:cap|max|limit)\s+\d+\b", "", cleaned_task, flags=re.I).strip()
        m_top = re.search(r"\b(?:from|in|under)\s+(?:the\s+)?[\"']?([^\"'\n]+?)[\"']?\s+topic\b", task_no_lim, re.I)
        task_for_cls = task_no_lim
        if m_top:
            cls_inputs["topic"] = m_top.group(1).strip()
            task_for_cls = (task_no_lim[: m_top.start()] + " " + task_no_lim[m_top.end() :]).strip()
        m_cls = re.search(
            r"\b(?:from|in)\s+(?:my\s+)?(?:classroom\s+)?[\"']?([^\"'\n]+?)[\"']?(?:\s+--|\s+topic|\s*$)",
            task_for_cls,
            re.I,
        )
        if m_cls:
            cand_c = re.sub(r"^(?:the|my)\s+", "", m_cls.group(1).strip(), flags=re.I)
            cand_c = re.sub(r"\s+(?:topic|classroom|class|course)$", "", cand_c, flags=re.I).strip()
            if cand_c:
                cls_inputs["class_name"] = cand_c
        if "pdf" in low_c:
            cls_inputs["kinds"] = "pdf"
        elif "slides" in low_c:
            cls_inputs["kinds"] = "slides"
        if cls_inputs.get("class_name"):
            return recipe.resolve_inputs(cls_inputs)

    if recipe.name == "gmail-search":
        gm_inputs: dict[str, Any] = {"question": (task or "").strip()}
        if url:
            gm_inputs["url"] = url
        return recipe.resolve_inputs(gm_inputs)

    if recipe.name == "youtube-upload":
        t_low = (task or "").lower()
        yt_extracted: dict[str, Any] = {}
        m_path = re.search(r"([~/][^\s'\"]+)", task or "")
        if m_path:
            yt_extracted["folder"] = m_path.group(1).rstrip(".,;)")
        if "public" in t_low:
            yt_extracted["visibility"] = "public"
        elif "unlisted" in t_low:
            yt_extracted["visibility"] = "unlisted"
        else:
            yt_extracted["visibility"] = "private"
        if "not made for kids" in t_low or "--made-for-kids no" in t_low:
            yt_extracted["made_for_kids"] = "no"
        elif "yes, made for kids" in t_low or "--made-for-kids yes" in t_low:
            yt_extracted["made_for_kids"] = "yes"
        else:
            yt_extracted["made_for_kids"] = None
        m_lim = re.search(r"\blimit\s+(\d+)\b", t_low)
        if m_lim:
            yt_extracted["limit"] = int(m_lim.group(1))
        if "preview" in t_low or "dry-run" in t_low or "dry run" in t_low or "--dry-run" in t_low:
            yt_extracted["dry_run"] = True
        if yt_extracted.get("folder"):
            return recipe.resolve_inputs(yt_extracted)

    schema = build_input_extraction_schema(recipe)
    inputs_desc = "\n".join(
        f"- {inp.name} ({inp.type}, default={inp.default!r}): {inp.description}"
        for inp in recipe.inputs
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Extract the recipe input values from the task text. "
                "Return strict JSON matching the schema; use null when not specified."
            ),
        },
        {
            "role": "user",
            "content": f"Recipe: {recipe.name}\nInputs:\n{inputs_desc}\n\nTask: {task}\nExplicit URL: {url or 'none'}",
        },
    ]

    extracted: dict[str, Any] = {}
    try:
        raw = await asyncio.to_thread(provider.chat_json, messages, schema, 0.0)
        cleaned = _strip_markdown_fences(raw or "")
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            parsed = _parse_dict_tolerantly(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                extracted = parsed
    except Exception as exc:
        if recipe.name == "google-form":
            extracted = {}
        elif "timed out" in str(exc).lower() or "ollama" in type(exc).__name__.lower():
            raise
        else:
            extracted = {}

    # Deterministic fallbacks for URL and Google Form quantities/types when LLM omits them or times out
    input_names = {i.name for i in recipe.inputs}
    if url and ("url" in input_names or recipe.name == "google-form") and not extracted.get("url"):
        extracted["url"] = url
        if recipe.name == "google-form":
            extracted["forms_url"] = url
    elif ("url" in input_names or recipe.name == "google-form") and not extracted.get("url"):
        m = _URL_IN_TASK_RE.search(task or "")
        if m:
            found_u = m.group(0).rstrip(".,;)")
            extracted["url"] = found_u
            if recipe.name == "google-form":
                extracted["forms_url"] = found_u

    if "questions" in input_names and not extracted.get("questions"):
        m_num = re.search(r"\b(\d{1,2})\s+(?:questions?|mcqs?|short\s+answer|checkbox(?:es)?|dropdowns?|items?)\b", task or "", re.I)
        if m_num:
            extracted["questions"] = int(m_num.group(1))

    if "type" in input_names and not extracted.get("type"):
        t_low = (task or "").lower()
        if "short answer" in t_low or "short-answer" in t_low:
            extracted["type"] = "short_answer"
        elif "paragraph" in t_low or "long answer" in t_low:
            extracted["type"] = "paragraph"
        elif "checkbox" in t_low:
            extracted["type"] = "checkboxes"
        elif "dropdown" in t_low:
            extracted["type"] = "dropdown"
        elif "mcq" in t_low or "multiple choice" in t_low:
            extracted["type"] = "mcq"

    if recipe.name == "google-form":
        clean_nl = strip_leading_spark_command(task)
        clean_nl_no_title = re.sub(
            r'[,;]?\s*(?:\btitled?\b|--title)\s+["\']?[^"\'\n]+?["\']?(?=$|\s+with\s+|\s+--)',
            "",
            clean_nl,
            flags=re.I,
        ).strip()
        m_on = re.search(r"\b(?:on|about|for)\s+([^,.;]+)", clean_nl_no_title, re.I)
        subj_phrase = ""
        if m_on:
            subj_phrase = re.sub(
                r"\s+(?:with\s+(?:\d+\s+(?:questions?|mcqs?|items?)|correct\s+answers?|answer\s+key|emails?)|and\s+collect\s+email).*$",
                "",
                m_on.group(1).strip(),
                flags=re.I,
            ).strip()

        m_title_explicit = re.search(
            r'(?:\btitled?\b|--title)\s+["\']?([^"\'\n]+?)["\']?(?:$|\s+with\s+|\s+--)',
            clean_nl,
            re.I,
        )
        if m_title_explicit:
            explicit_title = m_title_explicit.group(1).strip()
            extracted["form_title"] = explicit_title
            extracted["topic"] = subj_phrase or explicit_title
        else:
            m_q = re.search(r'["\']([^"\']+)["\']', clean_nl)
            if m_q and (not extracted.get("topic") or "quiz" in m_q.group(1).lower()):
                extracted["topic"] = m_q.group(1).strip()
            elif not extracted.get("topic") or re.search(r"\b\d+\s+questions?\b", str(extracted.get("topic") or ""), re.I):
                extracted["topic"] = subj_phrase or clean_nl or "Generated Form"

    if "topic" in input_names and not extracted.get("topic"):
        extracted["topic"] = strip_leading_spark_command(task)

    t_low_gen = (task or "").lower()
    if "quiz" in input_names:
        extracted["quiz"] = _infer_form_quiz_from_nl(task, topic_hint=str(extracted.get("topic") or ""))
    if "email" in input_names and (
        "collect email" in t_low_gen or "email collection" in t_low_gen or "with emails" in t_low_gen or "--email" in t_low_gen
    ):
        extracted["email"] = True

    if recipe.name == "youtube-upload":
        t_low = (task or "").lower()
        # Deterministic folder path extraction
        if not extracted.get("folder"):
            m_path = re.search(r"([~/][^\s'\"]+)", task or "")
            if m_path:
                extracted["folder"] = m_path.group(1).rstrip(".,;)")
        # Default visibility is strictly private unless user explicitly named unlisted/public
        if "public" in t_low:
            extracted["visibility"] = "public"
        elif "unlisted" in t_low:
            extracted["visibility"] = "unlisted"
        else:
            extracted["visibility"] = "private"
        # NEVER let 3B LLM guess made_for_kids! Only keep if explicitly stated in task
        if "not made for kids" in t_low or "--made-for-kids no" in t_low:
            extracted["made_for_kids"] = "no"
        elif "yes, made for kids" in t_low or "--made-for-kids yes" in t_low:
            extracted["made_for_kids"] = "yes"
        else:
            extracted["made_for_kids"] = None
        if not extracted.get("limit"):
            m_lim = re.search(r"\blimit\s+(\d+)\b", t_low)
            if m_lim:
                extracted["limit"] = int(m_lim.group(1))
        if "preview" in t_low or "dry-run" in t_low or "dry run" in t_low or "--dry-run" in t_low:
            extracted["dry_run"] = True

    return recipe.resolve_inputs(extracted)
