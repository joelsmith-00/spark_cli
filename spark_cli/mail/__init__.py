"""Read-only Gmail search, explanation, action extraction, attachment download, and terminal reply drafting (Stage 8G-1)."""

from spark_cli.mail.reader import (
    GMAIL_URL,
    GmailMessageSummary,
    GmailSearchRecipe,
    assert_gmail_read_only,
    collapse_quoted_and_signatures,
    download_mail_attachments,
    draft_reply_terminal,
    extract_mail_actions,
    open_and_explain_mail,
    resolve_mail_attachments_dest,
    search_gmail,
    translate_nl_to_gmail_query,
)

__all__ = [
    "GMAIL_URL",
    "GmailMessageSummary",
    "GmailSearchRecipe",
    "assert_gmail_read_only",
    "collapse_quoted_and_signatures",
    "download_mail_attachments",
    "draft_reply_terminal",
    "extract_mail_actions",
    "open_and_explain_mail",
    "resolve_mail_attachments_dest",
    "search_gmail",
    "translate_nl_to_gmail_query",
]
