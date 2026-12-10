
from pathlib import Path
import markdown
from bs4 import BeautifulSoup

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, Image, PageBreak
)

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "06_Reports"
VISUAL_DIR = BASE_DIR / "05_Visualization"
POWERBI_DIR = BASE_DIR / "04_PowerBI"

INPUT_FILE = REPORT_DIR / "Customer_Churn_Analysis_Report.md"
OUTPUT_FILE = REPORT_DIR / "Customer_Churn_Analysis_Report.pdf"

doc = SimpleDocTemplate(
    str(OUTPUT_FILE),
    pagesize=A4,
    rightMargin=40,
    leftMargin=40,
    topMargin=40,
    bottomMargin=40
)

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="MainTitle",
    parent=styles["Title"],
    fontSize=21,
    alignment=TA_CENTER,
    textColor=colors.HexColor("#49358C"),
    spaceAfter=20
))

story = []

# Title
story.append(Paragraph("CUSTOMER CHURN ANALYSIS", styles["MainTitle"]))
story.append(Spacer(1, 15))

# Read report
content = INPUT_FILE.read_text(encoding="utf-8")
html = markdown.markdown(content, extensions=["tables"])
soup = BeautifulSoup(html, "html.parser")

# Add report text and tables
for element in soup.children:
    if element.name == "h1":
        story.append(Paragraph(element.get_text(), styles["Heading1"]))
    elif element.name == "h2":
        story.append(Paragraph(element.get_text(), styles["Heading2"]))
    elif element.name == "h3":
        story.append(Paragraph(element.get_text(), styles["Heading3"]))
    elif element.name == "p":
        story.append(Paragraph(element.get_text(), styles["BodyText"]))
        story.append(Spacer(1, 8))
    elif element.name in ["ul", "ol"]:
        for i, li in enumerate(element.find_all("li", recursive=False), 1):
            prefix = "• " if element.name == "ul" else f"{i}. "
            story.append(Paragraph(prefix + li.get_text(), styles["BodyText"]))
    elif element.name == "table":
        data = []
        for tr in element.find_all("tr"):
            data.append([
                Paragraph(cell.get_text(), styles["BodyText"])
                for cell in tr.find_all(["th", "td"])
            ])
        if data:
            table = Table(data, repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#49358C")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(table)
            story.append(Spacer(1, 12))

# Visualization section
story.append(PageBreak())
story.append(Paragraph("PROJECT VISUALIZATIONS", styles["Heading1"]))

images = [
    ("01_overall_churn.png", "Overall Customer Churn"),
    ("02_contract_churn.png", "Churn by Contract Type"),
    ("03_internet_churn.png", "Churn by Internet Service"),
    ("04_payment_churn.png", "Churn by Payment Method"),
    ("05_monthly_charges.png", "Churn by Monthly Charges"),
    ("06_customer_tenure.png", "Churn by Customer Tenure"),
    ("07_confusion_matrix.png", "Machine Learning Confusion Matrix"),
    ("08_feature_importance.png", "Feature Importance Analysis"),
]

for filename, title in images:
    image_path = VISUAL_DIR / filename
    if image_path.exists():
        story.append(Paragraph(title, styles["Heading2"]))
        img = Image(str(image_path))
        img._restrictSize(6.8 * inch, 3.8 * inch)
        story.append(img)
        story.append(Spacer(1, 15))
    else:
        print(f"Warning: Missing image: {filename}")

# Power BI dashboard
dashboard_path = POWERBI_DIR / "Customer_Churn_Dashboard.png"

if dashboard_path.exists():
    story.append(PageBreak())
    story.append(Paragraph("POWER BI INTERACTIVE DASHBOARD", styles["Heading1"]))
    dashboard = Image(str(dashboard_path))
    dashboard._restrictSize(7 * inch, 4.5 * inch)
    story.append(dashboard)
else:
    print("Warning: Power BI dashboard screenshot not found.")

doc.build(story)

print("\nFINAL PDF REPORT CREATED SUCCESSFULLY!")
print(f"Location: {OUTPUT_FILE}")
