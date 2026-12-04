"""Executive report: a self-contained HTML page, converted to PDF with WeasyPrint."""

from __future__ import annotations

import base64
import logging

import jinja2

log = logging.getLogger(__name__)


class ReportError(RuntimeError):
    """PDF generation is unavailable; the message is shown to the user."""


def render(env: jinja2.Environment, context: dict) -> str:
    """Render the report template; the process map SVG is embedded as a data URI so it works offline."""
    svg_uri = "data:image/svg+xml;base64," + base64.b64encode(context["map_svg"].encode("utf-8")).decode("ascii")
    return env.get_template("report.html").render(**context, map_uri=svg_uri)


def to_pdf(html: str) -> bytes:
    try:
        from weasyprint import HTML  # needs pango/cairo system libraries (installed in the Dockerfile)
    except OSError as exc:
        log.warning("WeasyPrint unavailable: %s", exc)
        raise ReportError("PDF export isn't available on this server. Please download the HTML report instead.") from exc
    return HTML(string=html).write_pdf()
