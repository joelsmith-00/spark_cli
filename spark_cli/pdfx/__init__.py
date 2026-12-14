"""PDF analysis, form filling (AcroForm & flat forms), and layout cloning (Stage 15)."""

from spark_cli.pdfx.analyze import (
    CheckboxInfo,
    FormFieldInfo,
    ImageInfo,
    PageAnalysis,
    PdfAnalysis,
    RectRegionInfo,
    ScannedPdfError,
    TextBlockInfo,
    TextSpanInfo,
    analyze_pdf,
)

__all__ = [
    "CheckboxInfo",
    "FormFieldInfo",
    "ImageInfo",
    "PageAnalysis",
    "PdfAnalysis",
    "RectRegionInfo",
    "ScannedPdfError",
    "TextBlockInfo",
    "TextSpanInfo",
    "analyze_pdf",
]
