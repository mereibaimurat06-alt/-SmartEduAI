from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from flask import send_file
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate


def spreadsheet(rows, filename, percent_columns=()):
    buffer = BytesIO()
    workbook = Workbook()
    sheet = workbook.active
    for row in rows:
        sheet.append(row)
        for cell in sheet[sheet.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"
            if sheet.max_row > 1 and cell.column in percent_columns:
                cell.number_format = "0.0%"
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="2457A7")
    for col in sheet.columns:
        sheet.column_dimensions[col[0].column_letter].width = 26
    sheet.freeze_panes = "A2"
    workbook.save(buffer)
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name=filename)


def pdf(title, lines, filename):
    font_paths = [Path("C:/Windows/Fonts/arial.ttf"),
                  Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    font_path = next((path for path in font_paths if path.exists()), None)
    if font_path is None:
        from flask import abort
        abort(503)
    pdfmetrics.registerFont(TTFont("SmartEdu", str(font_path)))
    styles = getSampleStyleSheet()
    styles["Title"].fontName = "SmartEdu"
    styles["BodyText"].fontName = "SmartEdu"
    buffer = BytesIO()
    document = SimpleDocTemplate(buffer)
    document.build([Paragraph(escape(title), styles["Title"])] +
                   [Paragraph(escape(str(line)), styles["BodyText"]) for line in lines])
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name=filename)