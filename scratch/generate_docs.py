"""
Script to generate the KSCST SPP 50th Series Proposal and Forms for DST-CPRO.
Outputs:
1. 03_KSCST_SPP_50S_Proposal_Format_2026-27.docx (and DST_CPRO_KSCST_Project_Proposal.docx)
2. DECLARATION_DST_CPRO.docx
3. ENDORSEMENT_DST_CPRO.docx
"""

import os
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

PROJECT_ROOT = Path("/Users/riteshkulkarni/Desktop/xyz")
ARCH_IMG_PATH = PROJECT_ROOT / "reports" / "figures" / "Figure1_Architecture.png"

def set_cell_background(cell, hex_color):
    """Set background color of a table cell."""
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Set padding for a cell in twips."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def add_header_block(doc, title, subtitle=None):
    """Add institution/KSCST styled header."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("KARNATAKA STATE COUNCIL FOR SCIENCE AND TECHNOLOGY\n")
    r1.bold = True
    r1.font.size = Pt(13)
    r1.font.color.rgb = RGBColor(0, 51, 102) # Navy Blue
    
    r2 = p.add_run("Indian Institute of Science Campus, Bengaluru – 560 012\n")
    r2.font.size = Pt(10)
    r2.font.color.rgb = RGBColor(80, 80, 80)
    
    r3 = p.add_run("Telephone: 080 – 23341652, 23348849 || Email: spp@kscst.org.in || Website: www.kscst.org.in/spp.html\n\n")
    r3.font.size = Pt(9)
    r3.font.color.rgb = RGBColor(100, 100, 100)
    
    r4 = p.add_run(f"{title}\n")
    r4.bold = True
    r4.font.size = Pt(12)
    r4.font.color.rgb = RGBColor(153, 0, 0) # Deep Maroon
    
    if subtitle:
        r5 = p.add_run(f"{subtitle}\n")
        r5.bold = True
        r5.font.size = Pt(10)
        r5.font.color.rgb = RGBColor(50, 50, 50)
    
    p.paragraph_format.space_after = Pt(12)

def add_section_title(doc, text):
    """Add a bold section banner."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0, 51, 102)
    return p

def add_field(doc, label, value, bold_label=True):
    """Add a formatted Label: Value paragraph."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    r_lbl = p.add_run(label + (" " if label.endswith(":") else ": "))
    r_lbl.bold = bold_label
    r_lbl.font.color.rgb = RGBColor(30, 30, 30)
    r_val = p.add_run(value)
    r_val.font.color.rgb = RGBColor(20, 20, 20)
    return p

def format_table_header(row, col_widths, headers, bg_color="E6EEF8"):
    for idx, header in enumerate(headers):
        cell = row.cells[idx]
        cell.width = col_widths[idx]
        cell.text = header
        set_cell_background(cell, bg_color)
        set_cell_margins(cell, top=120, bottom=120, left=140, right=140)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.bold = True
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0, 51, 102)

def format_row(row, col_widths, values, align_center=None, bg_color=None):
    if align_center is None:
        align_center = [False] * len(values)
    for idx, val in enumerate(values):
        cell = row.cells[idx]
        cell.width = col_widths[idx]
        cell.text = str(val)
        if bg_color:
            set_cell_background(cell, bg_color)
        set_cell_margins(cell, top=100, bottom=100, left=120, right=120)
        p = cell.paragraphs[0]
        if align_center[idx]:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.size = Pt(9.5)


def build_proposal_document():
    doc = docx.Document()
    
    # Page setup
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)
    
    # Style defaults
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(10.5)
    font.color.rgb = RGBColor(30, 30, 30)
    
    # Main Header
    add_header_block(
        doc,
        "FORMAT FOR STUDENT PROJECT PROPOSAL FOR THE\n50th SERIES OF STUDENT PROJECT PROGRAMME 2026 – 2027",
        "(Celebrating the Golden Jubilee of KSCST’s flagship Student Project Programme)\nCALL FOR PROJECT PROPOSALS: B.E. / B.TECH. FINAL-YEAR"
    )
    
    # ---------------------------------------------------------
    # PART - A
    # ---------------------------------------------------------
    add_section_title(doc, "PART–A: GENERAL INFORMATION")
    p_note = doc.add_paragraph()
    r = p_note.add_run("(All details furnished below are in accordance with the official records of the institution)")
    r.italic = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(100, 100, 100)
    p_note.paragraph_format.space_after = Pt(8)
    
    add_field(doc, "1. Project Title", "DST-CPRO: A DYNAMIC CRIME HOTSPOT PREDICTION AND PATROL OPTIMIZATION SYSTEM USING MACHINE LEARNING")
    add_field(doc, "2. Keywords (5–8)", "Crime Hotspot Prediction, Spatial-Temporal Modeling, Patrol Route Optimization, XGBoost Classifier, DBSCAN Clustering, NetworkX A* Algorithm, Domain Transfer, Public Safety Intelligence")
    
    add_field(doc, "3. Broad Theme", "INFORMATION AND COMMUNICATION TECHNOLOGY (ICT) & ARTIFICIAL INTELLIGENCE")
    add_field(doc, "   Theme No.", "Theme 11: Information & Communication Technology / Smart Cities / AI & Robotics")
    add_field(doc, "   Sub-theme / Focus Area", "Artificial Intelligence & Machine Learning for Public Safety, Smart Urban Surveillance, and Multi-Objective Police Fleet Optimization")
    
    add_section_title(doc, "4. Institution Details")
    add_field(doc, "   Name of Institution", "NEW HORIZON COLLEGE OF ENGINEERING")
    add_field(doc, "   Course Name", "BACHELOR OF ENGINEERING (B.E.)")
    add_field(doc, "   Department Name", "DEPARTMENT OF ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING")
    add_field(doc, "   Affiliated University", "VISVESVARAYA TECHNOLOGICAL UNIVERSITY (VTU), BELAGAVI")
    add_field(doc, "5. District of Your Institution", "BENGALURU URBAN")
    add_field(doc, "6. Complete Postal Address", "Bellandur Main Road, Near Marathahalli, Outer Ring Road, Kadubisanahalli, Bengaluru, Karnataka – 560103")
    
    add_section_title(doc, "7. Project Guide Details")
    add_field(doc, "   Project Guide Name", "Mrs. Thanu Deepu George")
    add_field(doc, "   Project Guide Designation", "Senior Assistant Professor")
    add_field(doc, "   Project Guide Department", "Department of Artificial Intelligence and Machine Learning")
    add_field(doc, "   Project Guide Email ID", "thanukurian@gmail.com")
    add_field(doc, "   Project Guide Mobile Number", "+91 7259633377")
    add_field(doc, "   Project Co-Guide Details", "Not Applicable (Single Guide Project)")
    
    add_section_title(doc, "8. Student Team Details")
    p_team_note = doc.add_paragraph()
    r = p_team_note.add_run("Photographs and USN to be verified as per official institutional records.")
    r.italic = True
    r.font.size = Pt(9)
    p_team_note.paragraph_format.space_after = Pt(6)
    
    # Team Table
    team_table = doc.add_table(rows=5, cols=6)
    team_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    team_table.style = 'Table Grid'
    
    col_widths = [Inches(0.5), Inches(1.8), Inches(1.2), Inches(1.2), Inches(1.0), Inches(1.5)]
    headers = ["Sl.", "Name of the Student\n(BLOCK LETTERS)", "USN / Reg. No.", "Degree & Branch & Semester", "Category", "Contact Details\n(Mobile & Email)"]
    format_table_header(team_table.rows[0], col_widths, headers)
    
    students = [
        ("1", "RITESH V KULKARNI", "1NH23AI131", "B.E. in AIML\n7th Semester", "General / OBC", "Mob: 7975898509\nriteshkulkarni340@gmail.com"),
        ("2", "RAHUL PRASAD H.R", "1NH23AI127", "B.E. in AIML\n7th Semester", "General / OBC", "Mob: 7019292036\nrahulprasadac@gmail.com"),
        ("3", "SAFIYAN AHMED", "1NH23AI136", "B.E. in AIML\n7th Semester", "General / OBC", "Mob: 9945336552\nsafiyanahmed9945@gmail.com"),
        ("4", "K DUSHYANTH SHREE L RAJ", "1NH23AI069", "B.E. in AIML\n7th Semester", "General / OBC", "Mob: 9986813626\nkdushyanthshreelraj123@gmail.com")
    ]
    
    for idx, s in enumerate(students):
        row = team_table.rows[idx + 1]
        format_row(row, col_widths, [s[0], s[1], s[2], s[3], s[4], s[5]], align_center=[True, False, True, True, True, False])
    
    doc.add_paragraph().paragraph_format.space_after = Pt(6)
    
    add_section_title(doc, "9. SPP Coordinator Details")
    add_field(doc, "   SPP Coordinator Name", "Prof. / Dr. [To be filled by College SPP Coordinator]")
    add_field(doc, "   SPP Coordinator Designation", "Institutional SPP Coordinator")
    add_field(doc, "   SPP Coordinator Email", "[Institutional Email ID]")
    add_field(doc, "   SPP Coordinator Mobile Number", "[Contact Mobile Number]")
    
    # ---------------------------------------------------------
    # PART - B
    # ---------------------------------------------------------
    doc.add_page_break()
    add_section_title(doc, "PART - B: PROJECT DESCRIPTION")
    
    # 1. Background and Need
    add_section_title(doc, "1. Background and Need of the Project (Maximum 300 words)")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "Urban law enforcement agencies face severe challenges in proactive police deployment due to rapid demographic growth "
        "and evolving criminal behavioral dynamics. Traditional policing predominantly operates in a reactive paradigm, dispatching "
        "patrol vehicles only after distress calls are logged. Conventional proactive patrolling relies on static beat boundaries and "
        "historical pin-mapping, which fail to accommodate non-linear spatial-temporal crime fluctuations across different hours of "
        "the day, days of the week, and seasonal intervals.\n\n"
        "Furthermore, modern Indian metropolitan centers like Bengaluru face an acute data infrastructure disparity: while mature "
        "global repositories (such as the Chicago Police Department open portal) provide longitudinal records spanning decades, "
        "local metropolitan agencies possess emerging spatial datasets with limited historical depth. This data scarcity severely "
        "impedes training high-capacity machine learning classifiers without introducing spatial overfitting.\n\n"
        "DST-CPRO (Dynamic Crime Hotspot Prediction and Patrol Optimization System) directly resolves this need by introducing a two-tier "
        "decision intelligence architecture: (1) a location-agnostic predictive engine employing causal temporal relative density "
        "transfer to forecast micro-hotspot risk categories without geographic coordinate leakage, and (2) a multi-objective graph "
        "routing engine based on NetworkX A* heuristic search to synthesize latency-minimized patrol schedules. Beneficiaries include "
        "the Bengaluru City Police Department, municipal public safety authorities, emergency dispatchers, and urban citizens who "
        "benefit from heightened proactive deterrence and significantly truncated response times."
    )
    
    # 2. Review of Existing Work
    add_section_title(doc, "2. Review of Existing Work and Research Gaps")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "• Existing Technologies & GIS Solutions: Municipal crime mapping typically utilizes Geographic Information Systems (GIS) "
        "employing Kernel Density Estimation (KDE) and heatmaps. While KDE visually highlights past crime clusters, it is purely descriptive, "
        "inherently static, and completely lacks predictive foresight for forward-looking risk intervals.\n"
        "• Commercial & Point-Process Predictive Systems: Commercial platforms such as PredPol utilize self-exciting point-process "
        "models (Epidemic Type Aftershock Sequence - ETAS) inspired by seismology. However, these systems treat crimes as homogenous events, "
        "ignore critical temporal cycles (diurnal circadian shifts, weekend flags), suffer from severe spatial bias toward over-policed neighborhoods, "
        "and do not synthesize vehicular patrol routes.\n"
        "• Patrol Routing Literature: Conventional routing frameworks formulate dispatch as standard Travelling Salesperson Problems (TSP) "
        "or vehicle routing problems (VRP) prioritizing strictly Euclidean or road-network travel distances. They fail to dynamically weight the "
        "varying severity of imminent crime types (e.g., violent assault vs. petty theft) and lack real-time coupling with machine learning risk classifiers.\n\n"
        "Critical Shortcomings and Research Gaps Identified:\n"
        "1. Lookahead Target Leakage in Literature: Existing predictive models frequently formulate feature sets using overlapping time windows "
        "or symmetric sliding windows, leaking future crime occurrences into training matrices and producing inflated, unreplicable accuracies.\n"
        "2. Cross-City Domain Transfer Deficit: ML models trained on absolute spatial coordinates (latitude and longitude) cannot transfer across "
        "cities. No established framework exists to normalize causal relative density for robust domain transfer from data-rich cities (Chicago) "
        "to data-scarce emerging cities (Bengaluru).\n"
        "3. Decoupled Intelligence: Prediction and operational dispatch remain entirely disjoint in existing software; law enforcement officers "
        "must manually interpret static heatmaps to plan patrol trajectories."
    )
    
    # 3. Problem Statement
    add_section_title(doc, "3. Problem Statement")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "Modern metropolitan police departments lack an integrated, causal decision-support system capable of accurately predicting "
        "spatio-temporal crime risks across dynamic time horizons and automatically generating optimized, multi-objective patrol routes. "
        "Existing solutions suffer from lookahead target leakage, fail to transfer predictive knowledge across urban domains with disparate "
        "data maturity, and decouple machine learning inferences from physical road network traversal constraints.\n\n"
        "DST-CPRO formulates and implements a rigorous, leak-free machine learning pipeline that normalizes spatio-temporal relative crime "
        "densities across urban jurisdictions, detects micro-clusters via DBSCAN, and executes scalarized multi-objective A* patrol optimization "
        "to balance crime severity, historical risk, and vehicle response latency."
    )
    
    # 4. Objectives
    add_section_title(doc, "4. Objectives of the Proposed Work")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "The project is structured around five measurable, engineering-driven objectives:\n"
        "1. To Design a Causal Spatio-Temporal Feature Pipeline: Engineer strictly trailing temporal density features (7-day, 14-day, and 30-day "
        "relative incident densities using Haversine BallTree indexing) combined with cyclic diurnal trigonometric encodings (hour sine/cosine) "
        "to rigorously eliminate lookahead target leakage.\n"
        "2. To Train & Validate Cross-City Machine Learning Classifiers: Develop regularized XGBoost and Random Forest architectures trained on "
        "Chicago longitudinal data and transferred to Bengaluru synthetic spatial profiles, establishing 4-tier quantile risk classification "
        "(Low, Medium, High, Critical) with robust Time-Series Cross-Validation (TSCV).\n"
        "3. To Formulate Spatial Hotspot Detection via DBSCAN: Implement Density-Based Spatial Clustering of Applications with Noise (DBSCAN) "
        "in localized kilometre-projected Cartesian coordinates (eps = 0.25 km to 1.0 km) to delineate walkable, high-density crime micro-zones.\n"
        "4. To Implement Multi-Objective A* Patrol Routing: Construct a synthetic road grid graph in NetworkX and execute scalarized heuristic "
        "search optimizing the objective Score(i,j) = λ · P_j - (1 - λ) · T_ij, where target priority P_j harmonizes risk score, crime severity, "
        "and volume density.\n"
        "5. To Deploy an Interactive Full-Stack Intelligence Dashboard: Integrate the pipeline into a production-grade FastAPI REST backend "
        "and a reactive React 19 / Leaflet GIS frontend providing real-time (<20 ms) simulation, route visualization, and dispatch actioning."
    )
    
    # 5. Innovation / Novelty
    add_section_title(doc, "5. Innovation / Novelty of the Project")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "• Causal, Leakage-Free Density Formulation: Unlike conventional literature that mixes historical and forward occurrences, DST-CPRO "
        "defines the prediction target as the following 30-day localized density share, while all input features represent strictly trailing "
        "windows (7d, 14d, 30d). This provides mathematically verifiable temporal separation.\n"
        "• Coordinate-Agnostic Cross-City Transfer: By excluding raw latitude and longitude from feature matrices and instead encoding "
        "city-scale normalized relative densities, DST-CPRO enables domain transfer from data-mature cities (Chicago) to emerging smart cities "
        "(Bengaluru) without geographic overfitting.\n"
        "• Multi-Objective Scalarized Routing Engine: Conventional dispatch models consider only shortest path distance. DST-CPRO mathematically "
        "balances travel time penalties against target priority scores, yielding a demonstrated 46.9% increase in aggregate priority serviced "
        "(from 245.0 to 360.0) with an acceptable, controlled routing distance.\n"
        "• Production-Grade Palantir-Style Intelligence Interface: Full-stack implementation featuring dark-mode Leaflet GIS, dynamic ranking "
        "of high-risk beats, animated patrol paths, and comprehensive cross-city validation analytics in a unified dashboard."
    )
    
    # 6. Proposed Methodology & Architecture
    add_section_title(doc, "6. Proposed Methodology and System Architecture")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "The DST-CPRO system methodology comprises five synchronized stages:\n"
        "Stage 1: Data Ingestion and Canonical Harmonization: Open-source Chicago crime incident records (2025–2026) and Bengaluru spatial "
        "incident profiles are ingested. Incident types are mapped to a unified canonical crime taxonomy (Theft, Burglary, Assault, Robbery, "
        "Vehicle Theft, Deceptive Practice/Fraud).\n"
        "Stage 2: Feature Engineering & Causal Density Profiling: Raw timestamps are decomposed into hour_sin, hour_cos, day_of_week, month, "
        "and weekend indicators. Using a Haversine BallTree on 0.5 km neighborhood radii, causal trailing incident counts are computed over 7, 14, "
        "and 30 days and normalized by total city incident volume. Future 30-day density is converted to a 4-tier target via empirical quartiles (q25, q50, q75).\n"
        "Stage 3: Spatial Hotspot Clustering: High-risk coordinates are projected onto a local Cartesian kilometre plane and clustered using DBSCAN "
        "(eps = 0.25–1.0 km, min_samples = 8–15), identifying core centroid coordinates, bounding radii, and dominant crime types.\n"
        "Stage 4: Machine Learning Inference: Gradient-boosted decision trees (XGBoost Classifier, n_estimators=200, max_depth=6, learning_rate=0.08, "
        "regularization lambda=1.5) predict risk class distributions, scaled to a continuous 0–100 risk score index.\n"
        "Stage 5: Multi-Objective Patrol Route Optimization: A road network graph G = (V, E) is instantiated. For each station-hotspot pair, "
        "priority score P_i = α · R_i + β · S_i + γ · V_i is computed (α=0.5, β=0.3, γ=0.2). A* heuristic search finds paths maximizing "
        "Score(i,j) = λ · P_norm - (1 - λ) · T_norm (λ=0.7–0.9), routing patrol units to optimal sectors.\n"
        "Stage 6: Decision Support Serving: Served via FastAPI asynchronous lifespan architecture (<15 ms latency) to a React 19 Leaflet GIS dashboard."
    )
    
    # Insert System Architecture Diagram
    if ARCH_IMG_PATH.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(8)
        p_img.paragraph_format.space_after = Pt(4)
        run_img = p_img.add_run()
        run_img.add_picture(str(ARCH_IMG_PATH), width=Inches(5.8))
        
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(12)
        r_cap = p_cap.add_run("Figure 1: DST-CPRO End-to-End System Architecture Pipeline\n(Data Harmonization, Causal Feature Extraction, XGBoost Classification, DBSCAN Hotspotting, and A* Multi-Objective Routing)")
        r_cap.font.size = Pt(9.5)
        r_cap.bold = True
        r_cap.font.color.rgb = RGBColor(0, 51, 102)
    
    p_hw = doc.add_paragraph()
    p_hw.add_run("Hardware & Software Stack Utilized:\n").bold = True
    p_hw.add_run(
        "• Software Stack: Python 3.13, FastAPI 0.115, Uvicorn, Scikit-learn 1.5, XGBoost 2.1, NetworkX 3.4, Pandas, NumPy, Joblib, "
        "React 19, TypeScript, Vite 8, Tailwind CSS 4, Leaflet & React-Leaflet, Recharts.\n"
        "• Hardware Environment: Standard AI/ML laboratory workstation (Intel Core i7/i9 or Apple Silicon M-series, 16 GB RAM, 512 GB SSD)."
    )
    p_hw.paragraph_format.space_after = Pt(8)
    
    # 7. Expected Deliverables
    add_section_title(doc, "7. Expected Deliverables")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "1. Full-Stack Web Application: Production-ready FastAPI REST backend and React 19 interactive GIS intelligence dashboard.\n"
        "2. Pre-trained Machine Learning Artifacts: Calibrated XGBoost & Random Forest model weights and preprocessing pipelines serialized as Joblib artifacts.\n"
        "3. Graph Routing Engine: Modular NetworkX A* routing module with configurable multi-objective trade-off weights (lambda, alpha, beta, gamma).\n"
        "4. Empirical Research Evaluation Suite: Comprehensive validation reports, cross-validation ROC curves, and ablation analysis scripts.\n"
        "5. Complete Project Documentation: Comprehensive KSCST technical report, system user guide, API documentation, and public Git repository."
    )
    
    # 8. Expected Outcomes and Impact
    add_section_title(doc, "8. Expected Outcomes and Impact")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "• Technical Impact: Demonstrates that causal relative density features enable successful cross-city crime domain transfer without "
        "location coordinate overfitting, achieving >85% weighted classification accuracy and robust time-series generalization.\n"
        "• Social Impact: Equips municipal law enforcement with proactive crime deterrence capabilities, creating safer urban neighborhoods, "
        "improving women's safety in vulnerable nighttime transit corridors, and fostering public trust.\n"
        "• Economic Impact: Drastically optimizes police fleet logistics, eliminating unguided patrol mileage, lowering vehicle fuel consumption, "
        "and reducing operational wear-and-tear on government emergency vehicles.\n"
        "• Academic & Research Impact: Serves as an open reference implementation for reproducible smart-policing research, demonstrating leak-free "
        "temporal evaluation and multi-objective graph dispatch.\n"
        "• Potential Users: Karnataka State Police, Bengaluru City Police Command & Control Centers, Smart City municipal surveillance cells, "
        "and private security fleet operations."
    )
    
    # 9. Relevance
    add_section_title(doc, "9. Relevance to National & State Priorities")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "The project aligns directly with the following developmental sectors:\n"
        "☑ SDGs (Sustainable Development Goals): Goal 11 (Sustainable Cities and Communities) & Goal 16 (Peace, Justice and Strong Institutions)\n"
        "☑ Karnataka Priority Sector: Modernization of State Police Forces and Smart Urban Public Safety\n"
        "☑ Smart Cities Mission: Bengaluru Smart City Safe Corridor & Intelligent Fleet Management\n"
        "☑ Digital India: AI-driven e-Governance, automated emergency dispatch, and scientific data analytics in public administration\n"
        "☑ Women Empowerment: Targeted proactive surveillance in high-vulnerability transit and commercial hubs during late-night hours"
    )
    
    # 10. Work Plan Table
    add_section_title(doc, "10. Work Plan (5 Months Timeline)")
    
    plan_table = doc.add_table(rows=7, cols=6)
    plan_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    plan_table.style = 'Table Grid'
    
    col_w = [Inches(2.5), Inches(0.8), Inches(0.8), Inches(0.8), Inches(0.8), Inches(0.8)]
    plan_headers = ["Project Activity / Milestone", "Month 1", "Month 2", "Month 3", "Month 4", "Month 5"]
    format_table_header(plan_table.rows[0], col_w, plan_headers)
    
    plan_data = [
        ("Literature Review, Problem Formulation & Data Acquisition", "✓", "", "", "", ""),
        ("Spatio-Temporal Feature Pipeline & Causal BallTree Modeling", "", "✓", "", "", ""),
        ("Model Training (XGBoost/RF), Cross-City Validation & Ablation", "", "", "✓", "", ""),
        ("DBSCAN Hotspotting & NetworkX A* Patrol Route Optimization", "", "", "", "✓", ""),
        ("Full-Stack Dashboard Development (FastAPI + React 19 GIS)", "", "", "", "✓", "✓"),
        ("System Integration, Performance Testing & Final Documentation", "", "", "", "", "✓")
    ]
    
    for idx, row_data in enumerate(plan_data):
        row = plan_table.rows[idx + 1]
        format_row(row, col_w, [row_data[0], row_data[1], row_data[2], row_data[3], row_data[4], row_data[5]], align_center=[False, True, True, True, True, True])
        
    doc.add_paragraph().paragraph_format.space_after = Pt(8)
    
    # 11. Facilities Available
    add_section_title(doc, "11. Facilities Available in the Institution")
    add_field(doc, "1. Laboratory", "Artificial Intelligence & Machine Learning Computing Laboratory, Department of AIML, New Horizon College of Engineering.")
    add_field(doc, "2. Equipment", "High-performance computing workstations equipped with Intel Core i7/i9 processors, 16/32 GB RAM, and dedicated GPU computing resources.")
    add_field(doc, "3. Software", "Python 3.13, Scikit-learn, XGBoost, NetworkX, Node.js, React 19, Leaflet, VS Code, Git, and Linux/macOS development environments.")
    add_field(doc, "4. Instruments", "High-speed 1 Gbps campus LAN/Wi-Fi internet connectivity, institutional GitHub enterprise access, and departmental backup servers.")
    add_field(doc, "5. Workshop / Facilities", "Departmental digital library, institutional research center, and presentation/seminar halls with multimedia capabilities.")
    add_field(doc, "6. Institutional Facilities", "Access to IEEE Xplore, ScienceDirect digital libraries, and faculty research mentorship.")
    
    # 12. Major Requirements
    add_section_title(doc, "12. Major Requirements for the Project")
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "• Computing Hardware: Workstation with multi-core CPU and 16 GB RAM for local model training and GIS rendering.\n"
        "• Open-Source Software Stack: Python ecosystem (NumPy, Pandas, Scikit-learn, XGBoost, NetworkX, FastAPI) and Web stack (React, Vite, Tailwind CSS, Leaflet).\n"
        "• Data Repositories: Chicago Police Department Open Crime Records (City of Chicago Data Portal) and Bengaluru Open GIS road network datasets.\n"
        "• Cloud & Hosting Services: Local development host and cloud deployment (Render/AWS/Vercel) for live web demonstration."
    )
    
    # 13. Budget Estimate (Adhering to KSCST limit <= Rs 10,000)
    add_section_title(doc, "13. Budget Estimate (Estimated Financial Assistance Requested)")
    p_b_note = doc.add_paragraph()
    r = p_b_note.add_run("Note: Strictly conforms to the maximum financial grant limit of ₹10,000/- per project sanctioned under KSCST SPP.")
    r.italic = True
    r.font.size = Pt(9)
    p_b_note.paragraph_format.space_after = Pt(4)
    
    budget_table = doc.add_table(rows=8, cols=2)
    budget_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    budget_table.style = 'Table Grid'
    
    b_col_w = [Inches(4.5), Inches(2.0)]
    format_table_header(budget_table.rows[0], b_col_w, ["Item / Expenditure Head", "Estimated Cost (₹)"])
    
    budget_items = [
        ("Equipment / Hardware Components (Institutional Lab Utilized)", "₹ 0/-"),
        ("Consumables, Stationary & Reference Materials", "₹ 1,500/-"),
        ("Software Subscriptions, Cloud Hosting & API Server Deployment", "₹ 2,500/-"),
        ("Field Survey, Police Beat Stakeholder Feedback & Data Collection", "₹ 1,500/-"),
        ("Model Performance Testing, Cross-City Validation & Benchmarking", "₹ 2,000/-"),
        ("Technical Project Report Printing, Binding & Documentation", "₹ 1,500/-"),
        ("Miscellaneous / Contingency Expenses", "₹ 1,000/-"),
    ]
    
    for idx, item in enumerate(budget_items):
        row = budget_table.rows[idx + 1]
        format_row(row, b_col_w, [item[0], item[1]], align_center=[False, True])
        
    # Total row
    total_row = budget_table.add_row()
    format_row(total_row, b_col_w, ["TOTAL ESTIMATED FINANCIAL ASSISTANCE REQUESTED", "₹ 10,000/-"], align_center=[False, True], bg_color="E6EEF8")
    for r in total_row.cells[0].paragraphs[0].runs: r.bold = True
    for r in total_row.cells[1].paragraphs[0].runs: r.bold = True
    
    doc.add_paragraph().paragraph_format.space_after = Pt(8)
    
    # 14. References (IEEE Format)
    add_section_title(doc, "14. References (IEEE Format)")
    references = [
        "[1] M. A. Tayebi, U. Glässer, and P. L. Brantingham, \"Learning where to patrol: A data-driven approach to crime prediction and patrol dispatching,\" IEEE Transactions on Knowledge and Data Engineering, vol. 27, no. 10, pp. 2788–2801, Oct. 2015.",
        "[2] P. J. Brantingham, M. Valasik, and G. O. Mohler, \"Does predictive policing lead to biased arrests? Results from a randomized controlled trial,\" Statistics and Public Policy, vol. 5, no. 1, pp. 1–6, 2018.",
        "[3] G. Mohler, M. B. Short, P. J. Brantingham, M. R. Schoenberg, and G. E. Tita, \"Self-exciting point process modeling of crime,\" Journal of the American Statistical Association, vol. 106, no. 493, pp. 100–108, 2011.",
        "[4] T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in Proc. 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16), San Francisco, CA, 2016, pp. 785–794.",
        "[5] M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, \"A density-based algorithm for discovering clusters in large spatial databases with noise,\" in Proc. 2nd International Conference on Knowledge Discovery and Data Mining (KDD '96), 1996, pp. 226–231.",
        "[6] E. W. Dijkstra, \"A note on two problems in connexion with graphs,\" Numerische Mathematik, vol. 1, no. 1, pp. 269–271, 1959.",
        "[7] P. E. Hart, N. J. Nilsson, and B. Raphael, \"A formal basis for the heuristic determination of minimum cost paths,\" IEEE Transactions on Systems Science and Cybernetics, vol. 4, no. 2, pp. 100–107, Jul. 1968.",
        "[8] City of Chicago Data Portal, \"Crimes - 2001 to Present,\" City of Chicago, [Online]. Available: https://data.cityofchicago.org. Accessed: 2026."
    ]
    for ref in references:
        p_ref = doc.add_paragraph()
        p_ref.paragraph_format.line_spacing = 1.15
        p_ref.paragraph_format.space_after = Pt(4)
        p_ref.paragraph_format.left_indent = Inches(0.3)
        r = p_ref.add_run(ref)
        r.font.size = Pt(9.5)
        
    # 15. Processing Fee Payment Details Table
    add_section_title(doc, "15. Processing Fee Payment Details (₹1,180/- Inclusive of 18% GST)")
    p_fee_note = doc.add_paragraph()
    r = p_fee_note.add_run("Payment must be made through UPI / NEFT to KSCST account prior to Google Form submission.")
    r.italic = True
    r.font.size = Pt(9)
    p_fee_note.paragraph_format.space_after = Pt(4)
    
    fee_table = doc.add_table(rows=7, cols=2)
    fee_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    fee_table.style = 'Table Grid'
    
    f_col_w = [Inches(3.2), Inches(3.3)]
    format_table_header(fee_table.rows[0], f_col_w, ["Parameter Head", "Transaction Particulars"])
    
    fee_items = [
        ("Mode of Payment", "☑ UPI    ☐ NEFT"),
        ("Transaction / UTR / Reference No. (12 Digits)", "[To be entered from payment receipt]"),
        ("Date & Time of Payment", "____ / ____ / 2026  at  ____:____"),
        ("Amount Paid", "₹ 1,180/- (Rupees One Thousand One Hundred Eighty Only)"),
        ("Name of Account Holder / Sender", "Ritesh V Kulkarni"),
        ("UPI ID / Sender Bank Name", "[UPI ID used for payment]")
    ]
    for idx, item in enumerate(fee_items):
        row = fee_table.rows[idx + 1]
        format_row(row, f_col_w, [item[0], item[1]], align_center=[False, False])
        
    doc.add_paragraph().paragraph_format.space_after = Pt(8)
    
    # 16. Student Team Signatures Table
    add_section_title(doc, "16. Student Team Undertaking & Signatures")
    sig_table = doc.add_table(rows=5, cols=5)
    sig_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_table.style = 'Table Grid'
    
    s_col_w = [Inches(0.5), Inches(2.2), Inches(1.3), Inches(1.3), Inches(1.2)]
    format_table_header(sig_table.rows[0], s_col_w, ["Sl.", "Name of the Student", "USN / Reg. No.", "Signature", "Date"])
    
    for idx, s in enumerate(students):
        row = sig_table.rows[idx + 1]
        clean_name = s[1].replace("\n", " ")
        format_row(row, s_col_w, [s[0], clean_name, s[2], "", "____/____/2026"], align_center=[True, False, True, True, True])
        
    doc.add_paragraph().paragraph_format.space_after = Pt(16)
    
    # Endorsement Signatures Block inside main proposal
    sig_block = doc.add_table(rows=2, cols=3)
    sig_block.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_block.style = 'Table Grid'
    sb_w = [Inches(2.2), Inches(2.2), Inches(2.2)]
    
    row0 = sig_block.rows[0]
    row0.cells[0].text = "\n\n\n________________________\nSignature of Project Guide\n(Mrs. Thanu Deepu George)\nSenior Assistant Professor, AIML\nContact: +91 7259633377"
    row0.cells[1].text = "\n\n\n________________________\nSignature of SPP Coordinator\n(With Seal)\nNew Horizon College of Engg."
    row0.cells[2].text = "\n\n\n________________________\nSignature of HoD, AIML\n(With Department Seal)\nDept. of AIML, NHCE"
    
    for c in row0.cells:
        set_cell_background(c, "F9FBFD")
        set_cell_margins(c, 100, 100, 100, 100)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in c.paragraphs[0].runs: r.font.size = Pt(8.5)
        
    row1 = sig_block.rows[1]
    # Merge all 3 cells in row1 for Principal signature
    a = row1.cells[0]
    b = row1.cells[1]
    c = row1.cells[2]
    a.merge(b)
    a.merge(c)
    a.text = "\n\n\n____________________________________________________\nSignature of Principal / Head of Institution with Official Seal\nNEW HORIZON COLLEGE OF ENGINEERING, BENGALURU\n"
    set_cell_background(a, "F0F4F8")
    set_cell_margins(a, 100, 100, 100, 100)
    a.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in a.paragraphs[0].runs: r.font.size = Pt(9.0)
    
    # Save main proposal in place of the original format AND with a clean filename
    out_path_1 = PROJECT_ROOT / "03_KSCST_SPP_50S_Proposal_Format_2026-27.docx"
    out_path_2 = PROJECT_ROOT / "DST_CPRO_KSCST_Project_Proposal.docx"
    doc.save(str(out_path_1))
    doc.save(str(out_path_2))
    print(f"Proposal successfully generated and saved to:\n  - {out_path_1}\n  - {out_path_2}")


def build_declaration_document():
    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)
        
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(10.5)
    font.color.rgb = RGBColor(30, 30, 30)
    
    add_header_block(
        doc,
        "DECLARATION BY THE PROJECT TEAM",
        "(To be signed by all student members, scanned, and uploaded with the project proposal)"
    )
    
    add_section_title(doc, "Project & Institutional Details")
    add_field(doc, "Title of the Project", "DST-CPRO: A DYNAMIC CRIME HOTSPOT PREDICTION AND PATROL OPTIMIZATION SYSTEM USING MACHINE LEARNING")
    add_field(doc, "Broad Theme", "Theme 11: Information & Communication Technology (ICT) & Artificial Intelligence")
    add_field(doc, "Sub-theme / Focus Area", "AI & Machine Learning for Public Safety, Smart Cities, and Police Patrol Optimization")
    add_field(doc, "Department", "Department of Artificial Intelligence and Machine Learning")
    add_field(doc, "Semester & Degree", "7th Semester, Bachelor of Engineering (B.E.)")
    add_field(doc, "Institution", "New Horizon College of Engineering, Kadubisanahalli, Bengaluru – 560103")
    
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "We, the undersigned members of the above project team, hereby declare that the information furnished in this project proposal "
        "is true, complete, and correct to the best of our knowledge and belief.\n\n"
        "We further declare that:\n"
        "1. The proposed project is our original work and has not been copied, purchased, or submitted previously to any agency or institution "
        "for financial assistance or academic evaluation.\n"
        "2. We shall execute the project under the guidance of our Project Guide using the facilities available at our institution and maintain "
        "the highest standards of academic integrity and professional ethics. We shall abide by the financial and project policies of our institution "
        "throughout the execution and completion of the project.\n"
        "3. We shall not indulge in plagiarism, fabrication, falsification, manipulation, or misrepresentation of data or results or other "
        "project-related information, or inappropriate use of AI tools. Any use of AI tools for limited assistance, such as language formatting, "
        "is verified by ourselves and our guide, and we remain fully responsible for the originality and technical authenticity of the work.\n"
        "4. We understand that the processing fee of ₹1,180/- (₹1,000/- + 18% GST) has been paid prior to submission through the prescribed Google Form. "
        "We certify that the payment details furnished are authentic, verifiable, non-transferable, and non-refundable.\n"
        "5. We agree to participate in all prescribed stages of the Student Project Programme, including the Mid-term Evaluation, submission of the Synopsis "
        "and Final Project Report, and the Annual State-Level Seminar and Exhibition, if selected.\n"
        "6. We authorize KSCST to use, publish, archive, and disseminate non-confidential project titles, abstracts, and photographs for academic, "
        "educational, and scientific reporting purposes."
    )
    
    add_section_title(doc, "Student Team Signatures")
    sig_table = doc.add_table(rows=5, cols=5)
    sig_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_table.style = 'Table Grid'
    s_col_w = [Inches(0.5), Inches(2.3), Inches(1.3), Inches(1.3), Inches(1.1)]
    format_table_header(sig_table.rows[0], s_col_w, ["Sl.", "Name of the Student", "USN / Reg. No.", "Signature", "Date"])
    
    students = [
        ("1", "RITESH V KULKARNI", "1NH23AI131"),
        ("2", "RAHUL PRASAD H.R", "1NH23AI127"),
        ("3", "SAFIYAN AHMED", "1NH23AI136"),
        ("4", "K DUSHYANTH SHREE L RAJ", "1NH23AI069")
    ]
    for idx, s in enumerate(students):
        row = sig_table.rows[idx + 1]
        format_row(row, s_col_w, [s[0], s[1], s[2], "", "____/____/2026"], align_center=[True, False, True, True, True])
        
    doc.add_paragraph().paragraph_format.space_after = Pt(14)
    
    # Guide & SPP Coordinator signatures
    bottom_table = doc.add_table(rows=1, cols=2)
    bottom_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    bottom_table.style = 'Table Grid'
    b_w = [Inches(3.2), Inches(3.3)]
    
    c1 = bottom_table.rows[0].cells[0]
    c1.text = "\n\n\n___________________________________\nSignature of the Project Guide\nName: Mrs. Thanu Deepu George\nDesignation: Senior Assistant Professor\nDept. of AIML, NHCE\nMobile: +91 7259633377\nEmail: thanukurian@gmail.com"
    set_cell_background(c1, "F9FBFD")
    set_cell_margins(c1, 100, 100, 100, 100)
    for r in c1.paragraphs[0].runs: r.font.size = Pt(9.0)
    
    c2 = bottom_table.rows[0].cells[1]
    c2.text = "\n\n\n___________________________________\nSignature of the SPP Coordinator\nName: [To be filled by SPP Coordinator]\nDesignation: Institutional SPP Coordinator\nNew Horizon College of Engineering\nOfficial Seal of Institution"
    set_cell_background(c2, "F9FBFD")
    set_cell_margins(c2, 100, 100, 100, 100)
    for r in c2.paragraphs[0].runs: r.font.size = Pt(9.0)
    
    out_path = PROJECT_ROOT / "DECLARATION_DST_CPRO.docx"
    doc.save(str(out_path))
    print(f"Declaration successfully generated and saved to:\n  - {out_path}")


def build_endorsement_document():
    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)
        
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(10.5)
    font.color.rgb = RGBColor(30, 30, 30)
    
    # Institution Letterhead Banner
    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p_inst.add_run("NEW HORIZON COLLEGE OF ENGINEERING\n")
    r1.bold = True
    r1.font.size = Pt(14)
    r1.font.color.rgb = RGBColor(0, 51, 102)
    r2 = p_inst.add_run("Autonomous College Permanently Affiliated to VTU, Approved by AICTE & UGC, Accredited by NAAC with 'A' Grade\n")
    r2.font.size = Pt(9)
    r2.font.color.rgb = RGBColor(70, 70, 70)
    r3 = p_inst.add_run("Bellandur Main Road, Near Marathahalli, Kadubisanahalli, Bengaluru – 560103, Karnataka, India\n")
    r3.font.size = Pt(8.5)
    r3.font.color.rgb = RGBColor(90, 90, 90)
    r4 = p_inst.add_run("DEPARTMENT OF ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING\n")
    r4.bold = True
    r4.font.size = Pt(11)
    r4.font.color.rgb = RGBColor(153, 0, 0)
    
    # Divider line
    p_div = doc.add_paragraph()
    p_div.paragraph_format.space_before = Pt(2)
    p_div.paragraph_format.space_after = Pt(10)
    r_div = p_div.add_run("―" * 58)
    r_div.font.color.rgb = RGBColor(180, 180, 180)
    
    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(10)
    r_t = p_title.add_run("ENDORSEMENT FROM THE INSTITUTION\n(50th Series of Student Project Programme 2026 – 2027)")
    r_t.bold = True
    r_t.font.size = Pt(12)
    r_t.font.color.rgb = RGBColor(0, 51, 102)
    
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "This is to certify that:\n"
        "1. Mr. Ritesh V Kulkarni (USN: 1NH23AI131)\n"
        "2. Mr. Rahul Prasad H.R (USN: 1NH23AI127)\n"
        "3. Mr. Safiyan Ahmed (USN: 1NH23AI136)\n"
        "4. Mr. K Dushyanth Shree L Raj (USN: 1NH23AI069)\n\n"
        "are bonafide 7th-semester students of the Department of Artificial Intelligence and Machine Learning, pursuing Bachelor of Engineering (B.E.) "
        "at New Horizon College of Engineering, Bengaluru.\n\n"
        "The institution has scrutinized and approved the project proposal titled:\n"
    )
    
    p_proj = doc.add_paragraph()
    p_proj.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_proj.paragraph_format.space_before = Pt(4)
    p_proj.paragraph_format.space_after = Pt(8)
    r_pr = p_proj.add_run("\"DST-CPRO: A DYNAMIC CRIME HOTSPOT PREDICTION AND PATROL OPTIMIZATION SYSTEM USING MACHINE LEARNING\"")
    r_pr.bold = True
    r_pr.font.size = Pt(11)
    r_pr.font.color.rgb = RGBColor(0, 51, 102)
    
    p_undertake = doc.add_paragraph()
    p_undertake.paragraph_format.line_spacing = 1.15
    p_undertake.paragraph_format.space_after = Pt(10)
    p_undertake.add_run(
        "for submission to the Karnataka State Council for Science and Technology (KSCST) under the 50th Series Student Project Programme (SPP): 2026 – 2027.\n\n"
        "We hereby certify and undertake that:\n"
        "1. The project proposal has been reviewed by the Department and recommended for submission under the appropriate SPP broad theme (Theme 11: ICT & AI).\n"
        "2. The institution shall provide the necessary computing laboratory facilities, software tools, equipment, high-speed network access, and faculty mentorship required for the successful completion of the project.\n"
        "3. The Project Guide (Mrs. Thanu Deepu George, Senior Assistant Professor, AIML) shall continuously supervise the technical execution of the project and ensure its timely completion in accordance with the approved objectives.\n"
        "4. The institution shall facilitate the participation of the student team in the Mid-term Evaluation, submission of the Synopsis and Final Project Report, and the Annual State-Level Seminar and Exhibition, if selected.\n"
        "5. If the project receives financial assistance from KSCST, the institution shall ensure that the grant is utilized exclusively for the approved project objectives and will submit the certified Utilisation Certificate (UC) and Statement of Expenditure (SOE) upon completion.\n"
        "6. The institution certifies that the information furnished in this proposal is authentic and correct to the best of its knowledge."
    )
    
    # Signature Grid
    sig_grid = doc.add_table(rows=2, cols=3)
    sig_grid.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_grid.style = 'Table Grid'
    g_w = [Inches(2.2), Inches(2.2), Inches(2.2)]
    
    r0 = sig_grid.rows[0]
    r0.cells[0].text = "\n\n\n________________________\nSignature of Project Guide\nMrs. Thanu Deepu George\nSr. Assistant Professor, AIML\nMobile: +91 7259633377\nEmail: thanukurian@gmail.com"
    r0.cells[1].text = "\n\n\n________________________\nSignature of SPP Coordinator\n[With Official Seal]\nNew Horizon College of Engg."
    r0.cells[2].text = "\n\n\n________________________\nSignature of Head of Department\nDr. / Prof. [HoD Name]\nHead, Dept. of AIML, NHCE\n[With Department Seal]"
    
    for c in r0.cells:
        set_cell_background(c, "F9FBFD")
        set_cell_margins(c, 100, 100, 100, 100)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in c.paragraphs[0].runs: r.font.size = Pt(8.5)
        
    r1 = sig_grid.rows[1]
    a = r1.cells[0]
    b = r1.cells[1]
    c = r1.cells[2]
    a.merge(b)
    a.merge(c)
    a.text = "\n\n\n____________________________________________________\nSignature of the Principal / Head of Institution with Official College Seal\nDr. Manjunatha\nPrincipal, New Horizon College of Engineering\nOuter Ring Road, Kadubisanahalli, Bengaluru – 560103\nOfficial College Seal\n"
    set_cell_background(a, "F0F4F8")
    set_cell_margins(a, 100, 100, 100, 100)
    a.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in a.paragraphs[0].runs: r.font.size = Pt(9.0)
    
    out_path = PROJECT_ROOT / "ENDORSEMENT_DST_CPRO.docx"
    doc.save(str(out_path))
    print(f"Endorsement successfully generated and saved to:\n  - {out_path}")

if __name__ == "__main__":
    print("Generating KSCST SPP Documents...")
    build_proposal_document()
    build_declaration_document()
    build_endorsement_document()
    print("All documents generated successfully!")
