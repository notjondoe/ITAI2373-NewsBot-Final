"""Export utilities for CSV/JSON outputs and PDF intelligence reports."""

from pathlib import Path
import pandas as pd
from fpdf import FPDF


class ReportExporter:
    """Exports NewsBot 2.0 analysis tables and executive summaries."""

    @staticmethod
    def export_dataframe(df: pd.DataFrame, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".json":
            df.to_json(path, orient="records", indent=2)
        else:
            df.to_csv(path, index=False)
        return path

    @staticmethod
    def export_text_to_pdf(title: str, body_text: str, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)
        pdf.set_font("Helvetica", "", 11)
        safe_text = body_text.encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 6, safe_text)
        pdf.output(str(path))
        return path
