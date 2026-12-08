import os
import shutil
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

# Create backup of current PPT
if os.path.exists("ppt final crime hotspot.pptx") and not os.path.exists("ppt final crime hotspot_original_backup.pptx"):
    shutil.copy("ppt final crime hotspot.pptx", "ppt final crime hotspot_original_backup.pptx")
    print("Created backup: ppt final crime hotspot_original_backup.pptx")

prs = pptx.Presentation("ppt final crime hotspot.pptx")

# Color palette matching professional academic theme
COLOR_TITLE = RGBColor(21, 67, 96)       # #154360 Dark Navy
COLOR_HEAD = RGBColor(27, 38, 49)        # #1B2631 Dark Charcoal / Slate
COLOR_BODY = RGBColor(44, 62, 80)        # #2C3E50 Slate Grey / Navy
COLOR_ACCENT = RGBColor(36, 113, 163)    # #2471A3 Accent Blue

def format_slide_content(slide, title_text, items, start_top=1.45, box_height=5.40):
    """
    Formats a slide with:
    - Title at top (22-24pt bold)
    - Full height content box spanning top to bottom (1.45 to 6.85 inches)
    - Items formatted with lead-in bold titles (13.5-14pt) and body text (12.5-13pt)
    - Spacing adjusted so slide is comfortably and properly covered from top to bottom
    """
    # 1. Update Title
    title_shape = None
    for shape in slide.shapes:
        if shape.has_text_frame and shape.name.startswith("Title"):
            title_shape = shape
            break
            
    if title_shape and title_shape.has_text_frame:
        title_shape.left = Inches(0.92)
        title_shape.top = Inches(0.40)
        title_shape.width = Inches(11.20)
        title_shape.height = Inches(0.85)
        tf = title_shape.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = title_text
        p.font.name = "Calibri"
        p.font.size = Pt(23)
        p.font.bold = True
        p.font.color.rgb = COLOR_TITLE

    # 2. Find or create content text box
    content_shape = None
    for shape in slide.shapes:
        if shape.has_text_frame and ("Content" in shape.name or shape.name.startswith("Text")):
            content_shape = shape
            break
            
    if not content_shape:
        content_shape = slide.shapes.add_textbox(Inches(0.92), Inches(start_top), Inches(11.50), Inches(box_height))
    else:
        content_shape.left = Inches(0.92)
        content_shape.top = Inches(start_top)
        content_shape.width = Inches(11.50)
        content_shape.height = Inches(box_height)

    tf = content_shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    tf.clear()

    # Calculate optimal spacing based on number of items
    num_items = len(items)
    if num_items <= 4:
        space_after = Pt(10)
        line_spacing = 1.25
        title_size = Pt(14)
        body_size = Pt(13)
    elif num_items <= 5:
        space_after = Pt(8)
        line_spacing = 1.20
        title_size = Pt(13.5)
        body_size = Pt(12.5)
    else:
        space_after = Pt(6)
        line_spacing = 1.15
        title_size = Pt(13)
        body_size = Pt(12)

    for idx, item in enumerate(items):
        p = tf.add_paragraph() if idx > 0 else tf.paragraphs[0]
        p.line_spacing = line_spacing
        p.space_after = space_after
        p.font.name = "Calibri"

        lead_title = item.get("title", "")
        body_text = item.get("body", "")
        level = item.get("level", 0)

        if lead_title:
            run_title = p.add_run()
            run_title.text = lead_title + (" " if body_text else "")
            run_title.font.bold = True
            run_title.font.size = title_size
            run_title.font.color.rgb = COLOR_HEAD if level == 0 else COLOR_ACCENT

        if body_text:
            run_body = p.add_run()
            run_body.text = body_text
            run_body.font.bold = False
            run_body.font.size = body_size
            run_body.font.color.rgb = COLOR_BODY

print("Helper functions defined.")
