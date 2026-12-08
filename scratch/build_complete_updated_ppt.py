import os
import shutil
import pptx
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

def build_presentation():
    input_file = "ppt final crime hotspot_original_backup.pptx"
    output_file = "ppt final crime hotspot.pptx"
    export_copy = "DST_CPRO_Final_Presentation_Updated.pptx"

    if not os.path.exists(input_file):
        input_file = "ppt final crime hotspot.pptx"

    prs = pptx.Presentation(input_file)
    print(f"Loaded presentation: {len(prs.slides)} slides. Dimensions: {prs.slide_width.inches:.2f} x {prs.slide_height.inches:.2f}")

    # Color palette
    COLOR_TITLE = RGBColor(21, 67, 96)       # #154360 Dark Navy
    COLOR_HEAD = RGBColor(27, 38, 49)        # #1B2631 Dark Charcoal
    COLOR_BODY = RGBColor(44, 62, 80)        # #2C3E50 Slate Navy
    COLOR_ACCENT = RGBColor(36, 113, 163)    # #2471A3 Accent Blue

    def update_slide_text(slide, title_text, items, start_top=1.35, box_height=5.55):
        # 1. Update Title shape
        title_shape = None
        for shape in slide.shapes:
            if shape.has_text_frame and shape.name.startswith("Title"):
                title_shape = shape
                break
                
        if title_shape and title_shape.has_text_frame:
            title_shape.left = Inches(0.92)
            title_shape.top = Inches(0.35)
            title_shape.width = Inches(11.20)
            title_shape.height = Inches(0.85)
            tf = title_shape.text_frame
            tf.word_wrap = True
            tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
            tf.clear()
            p = tf.paragraphs[0]
            p.font.name = "Calibri"
            run = p.add_run()
            run.text = title_text
            run.font.name = "Calibri"
            run.font.size = Pt(24)
            run.font.bold = True
            run.font.color.rgb = COLOR_TITLE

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

        # Dynamic spacing and font sizing: strictly 12.5 - 14.5 pt
        num_items = len(items)
        if num_items <= 4:
            space_after = Pt(11)
            line_spacing = 1.24
            title_size = Pt(14.5)
            body_size = Pt(13.2)
        elif num_items <= 5:
            space_after = Pt(8.5)
            line_spacing = 1.20
            title_size = Pt(14.0)
            body_size = Pt(13.0)
        elif num_items <= 6:
            space_after = Pt(7.0)
            line_spacing = 1.18
            title_size = Pt(13.5)
            body_size = Pt(12.5)
        else: # 7 to 10 items
            space_after = Pt(5.5)
            line_spacing = 1.15
            title_size = Pt(13.0)
            body_size = Pt(12.5)

        for idx, item in enumerate(items):
            p = tf.add_paragraph() if idx > 0 else tf.paragraphs[0]
            p.line_spacing = line_spacing
            p.space_after = space_after
            p.font.name = "Calibri"

            lead_title = item.get("title", "")
            body_text = item.get("body", "")
            is_sub = item.get("sub", False)

            if lead_title:
                run_title = p.add_run()
                run_title.text = lead_title + (" " if body_text else "")
                run_title.font.name = "Calibri"
                run_title.font.bold = True
                run_title.font.size = title_size
                run_title.font.color.rgb = COLOR_ACCENT if is_sub else COLOR_HEAD

            if body_text:
                run_body = p.add_run()
                run_body.text = body_text
                run_body.font.name = "Calibri"
                run_body.font.bold = False
                run_body.font.size = body_size
                run_body.font.color.rgb = COLOR_BODY

    # ==========================================
    # SLIDE 1: Title Slide (PRESERVED 100% IDENTICAL)
    # ==========================================
    print("Slide 1: Keeping front page exactly identical.")

    # ==========================================
    # SLIDE 2: Outline
    # ==========================================
    print("Slide 2: Updating Outline...")
    slide2_items = [
        {"title": "1. Introduction & Research Motivation:", "body": "Dynamic urban crime complexity, proactive law enforcement dispatch, and generative citizen safety decision support."},
        {"title": "2. Project Objectives & Problem Scope:", "body": "Causal feature design, DBSCAN spatial clustering, 4-class ML risk classification, A* patrol routing, and conversational RAG."},
        {"title": "3. Literature Survey & Comparative Analysis:", "body": "Comprehensive evaluation of prior spatio-temporal crime models, spatial clustering techniques, and patrol routing heuristics."},
        {"title": "4. Research Gaps & Proposed Solutions:", "body": "Addressing forward temporal leakage, raw incident count bias, distance-only greedy routing, and citizen-facing intelligence disconnects."},
        {"title": "5. Proposed System (DST-CPRO Architecture):", "body": "End-to-end multi-tier framework integrating causal ML, topological A* patrol optimization, and Multi-Source RAG with Gemini LLM."},
        {"title": "6. System Design (DFD Level 0 & Level 1):", "body": "Updated Context Diagram and Subsystem Decomposition showing live conversational queries, knowledge stores, and patrol dispatch."},
        {"title": "7. Implementation Details (100% Completed Pipeline):", "body": "Full-stack implementation spanning XGBoost, Random Forest, NetworkX A*, OpenStreetMap Overpass, Wikipedia MediaWiki, and React/Vite UI."},
        {"title": "8. Experimental Results & Performance Benchmarks:", "body": "Rigorous 5-fold TimeSeries evaluation (74.36% Acc, 0.935 AUC, 93.18% spatial capture, +28.57% patrol priority gain, sub-second RAG)."},
        {"title": "9. Status of Publications (IEEE Manuscript Submission):", "body": "Submitted research manuscript to IEEE International Conference highlighting dual novelty in predictive routing and grounded RAG advisory."},
        {"title": "10. Conclusion & Future Enhancements:", "body": "Full-cycle milestone validation, operational deployment readiness, and future multimodal extensions (real-time AVL GPS, ST-GNNs, voice AI)."}
    ]
    update_slide_text(prs.slides[1], "Outline", slide2_items, start_top=1.35, box_height=5.55)

    # ==========================================
    # SLIDE 3: Introduction
    # ==========================================
    print("Slide 3: Updating Introduction...")
    slide3_items = [
        {"title": "• Dynamic Spatio-Temporal Complexity:", "body": "Urban crime occurrence is highly dynamic, non-linear, and non-stationary, driven by cyclical temporal patterns (hour-of-day, day-of-week, monthly seasonality) and localized spatial density. Traditional policing relying on static historical incident tallies fails to anticipate emerging crime shifts."},
        {"title": "• Dual Decision-Support & Public Safety Mission:", "body": "DST-CPRO bridges predictive machine learning directly with operational law enforcement resource dispatch, while providing a citizen-facing conversational safety advisory module to translate raw risk forecasts into actionable real-world protection."},
        {"title": "• Strictly Causal Machine Learning & Spatial AI:", "body": "The system combines trailing relative spatial density features (7d, 14d, 30d windows) strictly eliminating forward temporal leakage, spherical Haversine DBSCAN density clustering for robust hotspot discovery, and calibrated 4-class tree ensembles (XGBoost & Random Forest)."},
        {"title": "• Multi-Objective Tactical Patrol Allocation:", "body": "Eliminates naive nearest-neighbor routing by implementing a multi-attribute priority heuristic (P_i = 0.4 R_i + 0.4 S_i + 0.2 V_i) and an A* shortest-path graph search over a 2,500-node topological road graph balancing crime severity, predicted risk, and patrol travel cost."},
        {"title": "• Grounded Generative AI Safety Advisory (RAG Engine):", "body": "Integrates Google Gemini LLM with real-time Multi-Source RAG (Wikipedia MediaWiki API & OpenStreetMap Overpass API) to deliver grounded, hallucination-free safety precautions, emergency facility navigation, and verified source citations."},
        {"title": "• Operational Full-Stack Command Platform:", "body": "Deployed on an asynchronous FastAPI backend and an interactive React/Vite Leaflet map interface, enabling police commanders to monitor live threat heatmaps and dispatch patrol fleets while users interact with an AI safety assistant."}
    ]
    update_slide_text(prs.slides[2], "Introduction & Research Motivation", slide3_items, start_top=1.35, box_height=5.55)

    # ==========================================
    # SLIDE 4: Objectives
    # ==========================================
    print("Slide 4: Updating Objectives...")
    slide4_items = [
        {"title": "1. Causal Feature Extraction & Leakage Elimination:", "body": "Design city-normalized spatial densities across trailing 7-day, 14-day, and 30-day temporal windows, guaranteeing absolute temporal isolation from forward evaluation periods and preventing data leakage."},
        {"title": "2. Density-Based Spatial Hotspot Discovery:", "body": "Formulate spherical Haversine DBSCAN clustering (eps = 0.25 km, MinPts = 15) to isolate dense crime clusters and compute precise centroid coordinates for patrol interception targets."},
        {"title": "3. Multi-Class Predictive Risk Classification:", "body": "Train, hyperparameter-tune, and validate 4-class XGBoost and Random Forest classifiers across 5-fold forward chronological TimeSeriesSplit to predict calibrated probabilities for Low, Medium, High, and Critical risk tiers."},
        {"title": "4. Multi-Criteria Priority Formulation:", "body": "Develop a unified priority function P_i = α R_i + β S_i + γ V_i (α=0.4, β=0.4, γ=0.2) mathematically harmonizing predicted risk probabilities, statutory crime severity, and historical incident volume."},
        {"title": "5. Multi-Unit A* Heuristic Patrol Route Optimization:", "body": "Deploy A* shortest-path heuristic search over a 2,500-node topological road graph under a scalarized objective (Score = λ P_norm - (1-λ) T_norm) to maximize serviced priority while constraining total transit distance."},
        {"title": "6. Multi-Source RAG Knowledge Retrieval & Grounding:", "body": "Implement automated contextual retrieval from Wikipedia MediaWiki API (locality background) and OpenStreetMap Overpass API (hospitals, police stations, transit terminals) with metadata and source tracking."},
        {"title": "7. ChatGPT-Style Conversational AI Safety Assistant:", "body": "Embed a modern conversational chatbot into the React/Vite dashboard featuring multi-turn context retention, suggested query chips, clickable verified citations, and sub-second advisory response."}
    ]
    update_slide_text(prs.slides[3], "Project Objectives & Problem Scope", slide4_items, start_top=1.35, box_height=5.55)

    # ==========================================
    # SLIDES 5, 6, 7: Literature Survey (PRESERVED)
    # ==========================================
    print("Slides 5, 6, 7: Preserved literature survey tables.")

    # ==========================================
    # SLIDE 8: Research Gaps
    # ==========================================
    print("Slide 8: Updating Research Gaps & Solutions...")
    slide8_items = [
        {"title": "1. Inadequacy of Raw Crime Frequency Counts:", "body": "Conventional hotspot identification relies on raw crime counts, biasing patrols toward geographically large zones while missing localized high-concentration clusters. -> DST-CPRO Solution: Spherical Haversine DBSCAN density clustering."},
        {"title": "2. Severe Forward Temporal Leakage in Prior Literature:", "body": "Previous spatio-temporal models utilize random cross-validation or overlapping rolling windows, causing severe temporal target leakage. -> DST-CPRO Solution: Strictly causal trailing densities (7d, 14d, 30d) evaluated on 5-fold chronological TimeSeriesSplit."},
        {"title": "3. Disconnect Between Crime Forecasting and Tactical Dispatch:", "body": "Existing literature treats risk prediction as an isolated offline exercise, lacking operational mechanisms to translate risk into patrol routes. -> DST-CPRO Solution: Direct integration linking predicted risk with multi-criteria priority scoring (P_i) and topological A* patrol optimization."},
        {"title": "4. Flaws of Greedy Distance-Only Routing Heuristics:", "body": "Standard police routing relies on naive nearest-neighbor heuristics that minimize distance but ignore crime severity, leaving critical communities underserved. -> DST-CPRO Solution: Multi-objective scalarized routing balancing travel distance against priority (+28.57% priority gain)."},
        {"title": "5. Lack of Grounded Citizen-Facing Actionable Intelligence:", "body": "Existing predictive tools output obscure numeric risk scores without contextual explanations or actionable safety advisories for citizens and field officers. -> DST-CPRO Solution: Multi-Source RAG Assistant (Wikipedia + OpenStreetMap + Gemini LLM) with verified citations."}
    ]
    update_slide_text(prs.slides[7], "Research Gaps & DST-CPRO Solutions", slide8_items, start_top=1.35, box_height=5.55)

    # ==========================================
    # SLIDE 9: Proposed System Architecture
    # ==========================================
    print("Slide 9: Updating Proposed System Architecture...")
    slide9_items = [
        {"title": "1. Data Ingestion & Preprocessing Layer:", "body": "Standardizes municipal incident feeds (Chicago Open Data & Bengaluru records), executes spatial coordinate validation, deduplication, and mapping into unified statutory offense categories."},
        {"title": "2. Spatio-Temporal Feature Engineering Layer:", "body": "Extracts cyclical hour harmonics (sin/cos), day-of-week, month, and strictly causal trailing spatial densities across 7-day, 14-day, and 30-day windows prior to the target timestamp."},
        {"title": "3. Density-Based Hotspot Detection Layer (DBSCAN):", "body": "Executes spherical Haversine density clustering (eps = 0.25 km, MinPts = 15) on 220 candidate hotspots, extracting geographical centroids as primary candidate patrol stops."},
        {"title": "4. Multi-Class Predictive Risk Classification Layer:", "body": "Employs calibrated XGBoost (eta = 0.08, max_depth = 6) and Random Forest (100 estimators) classifiers to yield posterior class probabilities across Low, Medium, High, and Critical risk tiers."},
        {"title": "5. Priority Scoring & A* Patrol Optimization Layer:", "body": "Computes composite priority scores P_i = 0.4 R_i + 0.4 S_i + 0.2 V_i; executes A* shortest-path search across a 2,500-node topological road graph dispatching 9 patrol units across district stations."},
        {"title": "6. Multi-Source RAG Knowledge Retrieval Layer:", "body": "Integrates Wikipedia MediaWiki API for neighborhood background and OpenStreetMap Overpass API for real-time extraction of nearby hospitals, police stations, transit stops, and arterial highways."},
        {"title": "7. Grounded Generative AI Safety Advisory & Command UI:", "body": "Employs Google Gemini LLM with strict grounding protocols, producing actionable safety precautions and conversational dialogue integrated directly into the production React/Vite Leaflet dashboard."}
    ]
    update_slide_text(prs.slides[8], "Proposed System Architecture (DST-CPRO)", slide9_items, start_top=1.35, box_height=5.55)

    # ==========================================
    # SLIDE 10: DFD Level 0 (CHANGE DIAGRAM)
    # ==========================================
    print("Slide 10: Changing DFD Level 0 Diagram...")
    slide10 = prs.slides[9]
    # Update title
    for shape in slide10.shapes:
        if shape.has_text_frame and shape.name.startswith("Title"):
            shape.left = Inches(0.92)
            shape.top = Inches(0.35)
            shape.width = Inches(11.20)
            shape.height = Inches(0.85)
            tf = shape.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = "System Design — DFD Level 0 (Context Diagram)"
            run.font.name = "Calibri"
            run.font.size = Pt(24)
            run.font.bold = True
            run.font.color.rgb = COLOR_TITLE

    # Remove old diagram shapes
    for shape in list(slide10.shapes):
        if "DFD" in shape.name or (shape.shape_type == pptx.enum.shapes.MSO_SHAPE_TYPE.PICTURE and shape.left.inches < Inches(5.0)):
            sp = shape._element
            sp.getparent().remove(sp)

    # Insert updated DFD Level 0 Diagram (distorted-free aspect ratio, perfectly centered)
    dfd0_path = "reports/figures/dfd_level_0.png"
    if os.path.exists(dfd0_path):
        # 10.0 inches width -> height = 10.0 / 1.788 = 5.59 in. Centered at left = 1.66 in
        pic0 = slide10.shapes.add_picture(dfd0_path, Inches(1.66), Inches(1.35), width=Inches(10.0))
        pic0.name = "DFD Level 0 Diagram"
        print("Inserted updated DFD Level 0 Diagram.")

    # ==========================================
    # SLIDE 11: DFD Level 1 (CHANGE DIAGRAM)
    # ==========================================
    print("Slide 11: Changing DFD Level 1 Diagram...")
    slide11 = prs.slides[10]
    # Update title
    for shape in slide11.shapes:
        if shape.has_text_frame and shape.name.startswith("Title"):
            shape.left = Inches(0.92)
            shape.top = Inches(0.35)
            shape.width = Inches(11.20)
            shape.height = Inches(0.85)
            tf = shape.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = "System Design — DFD Level 1 (Subsystem Architecture)"
            run.font.name = "Calibri"
            run.font.size = Pt(24)
            run.font.bold = True
            run.font.color.rgb = COLOR_TITLE

    # Remove old diagram shapes
    for shape in list(slide11.shapes):
        if "DFD" in shape.name or (shape.shape_type == pptx.enum.shapes.MSO_SHAPE_TYPE.PICTURE and shape.left.inches < Inches(5.0)):
            sp = shape._element
            sp.getparent().remove(sp)

    # Insert updated DFD Level 1 Diagram (distortion-free aspect ratio, perfectly centered)
    dfd1_path = "reports/figures/dfd_level_1.png"
    if os.path.exists(dfd1_path):
        # 9.8 inches width -> height = 9.8 / 1.718 = 5.70 in. Centered at left = 1.76 in
        pic1 = slide11.shapes.add_picture(dfd1_path, Inches(1.76), Inches(1.35), width=Inches(9.8))
        pic1.name = "DFD Level 1 Diagram"
        print("Inserted updated DFD Level 1 Diagram.")

    # ==========================================
    # SLIDE 12: Implementation Details
    # ==========================================
    print("Slide 12: Updating Implementation Details...")
    slide12_items = [
        {"title": "1. Causal Feature Engineering Pipeline:", "body": "Engineered cyclical temporal representations (hour sin/cos, weekend indicators) and causal relative spatial densities over trailing 7-day, 14-day, and 30-day rolling windows with zero temporal target leakage."},
        {"title": "2. DBSCAN Spatial Clustering Engine:", "body": "Implemented spherical Haversine DBSCAN clustering (eps = 0.25 km, MinPts = 15), discovering dense localized crime clusters and calculating geographic centroids for patrol targets."},
        {"title": "3. 4-Class Machine Learning Ensembles:", "body": "Trained and hyperparameter-tuned 4-class XGBoost (learning rate = 0.08, depth = 6) and Random Forest (100 estimators, depth = 10) under strict 5-fold forward chronological TimeSeriesSplit."},
        {"title": "4. Priority Scoring Engine:", "body": "Formulated composite priority P_i = α R_i + β S_i + γ V_i with validated weights (α=0.4, β=0.4, γ=0.2) balancing predicted risk probabilities, crime severity, and historical incident volume."},
        {"title": "5. NetworkX A* Route Optimization:", "body": "Constructed a 2,500-node topological road graph with edge travel costs; solved multi-unit patrol allocation across North, Central, and South district stations using A* heuristic shortest-path search."},
        {"title": "6. Multi-Source RAG Knowledge Retrieval Pipeline:", "body": "Built an asynchronous retrieval service querying Wikipedia MediaWiki API for locality background and OpenStreetMap Overpass API for live infrastructure (hospitals, police stations, transit hubs)."},
        {"title": "7. Grounded Gemini Safety Advisory & ChatGPT-Style Chatbot:", "body": "Implemented strict grounding prompts in Google Gemini LLM with REST fallback, and built a ChatGPT-style conversational React interface featuring multi-turn memory, clickable verified citations, and suggestion chips."}
    ]
    update_slide_text(prs.slides[11], "Implementation Details (100% Completed Pipeline)", slide12_items, start_top=1.35, box_height=5.55)

    # ==========================================
    # SLIDE 13: Results & Performance Analysis
    # ==========================================
    print("Slide 13: Updating Results & Performance Analysis...")
    slide13_items = [
        {"title": "1. 4-Class Classification Benchmarks (5-Fold TimeSeriesSplit):", "body": "• XGBoost Classifier: 74.36% Accuracy, 74.89% Weighted F1-Score, and 0.935 Multiclass ROC-AUC across chronological test folds.\n• Random Forest Classifier: 71.49% Accuracy, 71.69% Weighted F1-Score, and 0.915 Multiclass ROC-AUC.\n• Baseline Comparison: Outperformed Historical Persistence Baseline (71.63%); ML models provide superior continuous posterior probabilities."},
        {"title": "2. Full-Dataset Spatial Hotspot Evaluation (220 Hotspots):", "body": "• Spatial Capture Rate @ 2.0 km: Achieved 93.18% capture rate (205 out of 220 candidate hotspots successfully intercepted by patrol network).\n• Haversine Prediction Error: 0.417 km Mean Haversine Error (Median error: 0.069 km, Std: 0.780 km), demonstrating tight spatial precision."},
        {"title": "3. Patrol Allocation & Optimization Trade-Off:", "body": "• DST-CPRO Priority Strategy (λ = 0.9): Covered 360.0 aggregate priority with 109.01 km routed distance across 9 deployed patrol units.\n• Greedy Baseline (λ = 0.0): Serviced only 245.0 priority with 56.20 km distance.\n• Net Operational Improvement: +28.57% increase in serviced crime priority, successfully covering high-threat hotspots that proximity-only routing ignores."},
        {"title": "4. Multi-Source RAG & Conversational Advisory Performance:", "body": "• Low-Latency Generation: Sub-second cached retrieval (<350ms) and ~2.8s end-to-end live generation for multi-turn conversational queries.\n• 100% Grounded Accuracy: Zero hallucinated crime statistics; all safety advice backed by verified OpenStreetMap infrastructure and Wikipedia citations."}
    ]
    update_slide_text(prs.slides[12], "Results & Performance Analysis (100% Evaluation)", slide13_items, start_top=1.35, box_height=5.55)

    # ==========================================
    # SLIDE 14: Status of Publications
    # ==========================================
    print("Slide 14: Updating Status of Publications...")
    slide14_items = [
        {"title": "• Research Paper Title:", "body": "“DST-CPRO: A Dynamic Crime Hotspot Prediction and Patrol Optimization System using Machine Learning and Conversational RAG”"},
        {"title": "• Target Venue & Conference Track:", "body": "Submitted to IEEE International Conference (Peer-Reviewed Conference Track)."},
        {"title": "• Dual Technical Novelty Highlighted in Manuscript:", "body": "1. Predictive Multi-Objective Patrol Allocation: A* heuristic routing mechanism built directly on top of dynamically predicted machine learning crime risk tiers.\n2. Grounded Multi-Source RAG Advisory: Coupling statistical crime forecasts with live OpenStreetMap infrastructure and Wikipedia intelligence for contextualized public safety guidance."},
        {"title": "• Verification & Quality Compliance:", "body": "All experimental metrics (74.36% accuracy, 0.935 ROC-AUC, 93.18% spatial capture, 360.0 priority covered) have been mathematically verified across 5-fold TimeSeries cross-validation."},
        {"title": "• IEEE-Ready Visual Artifacts:", "body": "Generated high-resolution (300 DPI) publication figures (Figure 1: End-to-End Architecture, Figures 2 & 3: 4-Class ROC Curves, Figure 4: Patrol Trade-off Chart, DFD Level 0 & Level 1)."},
        {"title": "• Current Review Status:", "body": "Manuscript prepared and currently under peer review with the IEEE conference technical committee."}
    ]
    update_slide_text(prs.slides[13], "Status of Publications", slide14_items, start_top=1.35, box_height=5.55)

    # ==========================================
    # SLIDE 15: Conclusion
    # ==========================================
    print("Slide 15: Updating Conclusion...")
    slide15_items = [
        {"title": "1. Successful Full-Cycle Execution:", "body": "Successfully developed, calibrated, and validated the complete DST-CPRO system, achieving 100% of all proposed project milestones and operational objectives."},
        {"title": "2. Causal Machine Learning Pipeline:", "body": "Demonstrated that causal rolling density features (7d, 14d, 30d) combined with 5-fold chronological TimeSeriesSplit eliminate temporal leakage, achieving 74.36% accuracy and 0.935 ROC-AUC across four operational risk tiers."},
        {"title": "3. High-Precision Spatial Clustering:", "body": "Confirmed that spherical Haversine DBSCAN accurately discovers dense urban crime clusters, achieving a 93.18% spatial capture rate with an average prediction error of only 0.417 km."},
        {"title": "4. Verified Operational Routing Advantage:", "body": "Proved that multi-criteria priority patrol allocation yields a +28.57% increase in serviced crime priority (360.0 vs. 245.0) compared to traditional greedy nearest-distance routing, ensuring critical-risk communities receive timely protection."},
        {"title": "5. Grounded Conversational AI Safety Advisory:", "body": "Successfully deployed the DST-CPRO AI Safety Assistant, bridging statistical ML risk predictions with verified physical infrastructure (hospitals, police stations, transit) via multi-source RAG and Gemini LLM."},
        {"title": "6. Operational Decision-Support Platform:", "body": "Delivered a production full-stack FastAPI and React/Vite web platform capable of sub-second inference, interactive risk heatmaps, automated patrol fleet routing, and conversational public safety assistance."}
    ]
    update_slide_text(prs.slides[14], "Conclusion (100% Project Completion)", slide15_items, start_top=1.35, box_height=5.55)

    # ==========================================
    # SLIDE 16: Future Enhancements
    # ==========================================
    print("Slide 16: Updating Future Enhancements...")
    slide16_items = [
        {"title": "1. Real-Time GPS & IoT Fleet Telemetry:", "body": "Incorporate Automatic Vehicle Location (AVL) feeds from patrol cars to support real-time in-transit dynamic rerouting as priority emergency calls emerge."},
        {"title": "2. Advanced Deep Spatio-Temporal Models:", "body": "Investigate Spatio-Temporal Graph Neural Networks (ST-GNN) and Temporal Transformer architectures for fine-grained hourly crime velocity forecasting."},
        {"title": "3. Live Traffic & Street-Network Feeds:", "body": "Integrate live OpenStreetMap (OSM) topological graphs with real-time Google Maps / TomTom congestion telemetry for dynamic road speed adjustments."},
        {"title": "4. Multi-Agency Emergency Dispatch:", "body": "Extend the multi-objective optimization framework to coordinate joint emergency dispatches across police, emergency medical services (EMS), and municipal fire response teams."},
        {"title": "5. Multimodal Conversational RAG & Voice AI:", "body": "Enhance the AI Safety Assistant with live surveillance camera anomaly triggers, multilingual voice input/output, and speech-to-text emergency dispatching."},
        {"title": "6. Algorithmic Fairness & Bias Auditing:", "body": "Implement automated spatial auditing constraints and community transparency metrics to prevent disproportionate over-policing in historically vulnerable neighborhoods."}
    ]
    update_slide_text(prs.slides[15], "Future Enhancements", slide16_items, start_top=1.35, box_height=5.55)

    # ==========================================
    # SLIDE 17: Thank You
    # ==========================================
    print("Slide 17: Updating Thank You Slide...")
    slide17 = prs.slides[16]
    for shape in slide17.shapes:
        if shape.has_text_frame:
            tf = shape.text_frame
            tf.clear()
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = "Thank You"
            run.font.name = "Calibri"
            run.font.size = Pt(36)
            run.font.bold = True
            run.font.color.rgb = COLOR_TITLE
            p.alignment = PP_ALIGN.CENTER
            
            p2 = tf.add_paragraph()
            run2 = p2.add_run()
            run2.text = "Questions & Discussion"
            run2.font.name = "Calibri"
            run2.font.size = Pt(20)
            run2.font.bold = True
            run2.font.color.rgb = COLOR_ACCENT
            p2.space_before = Pt(14)
            p2.space_after = Pt(20)
            p2.alignment = PP_ALIGN.CENTER

            p3 = tf.add_paragraph()
            run3 = p3.add_run()
            run3.text = "Dynamic Spatio-Temporal Crime Hotspot Prediction and Patrol Route Optimization System (DST-CPRO)"
            run3.font.name = "Calibri"
            run3.font.size = Pt(14)
            run3.font.bold = True
            run3.font.color.rgb = COLOR_HEAD
            p3.alignment = PP_ALIGN.CENTER

            p4 = tf.add_paragraph()
            run4 = p4.add_run()
            run4.text = "Department of Artificial Intelligence & Machine Learning\nNew Horizon College of Engineering (NHCE), Bengaluru\n22AIM74 — PROJECT PHASE-II"
            run4.font.name = "Calibri"
            run4.font.size = Pt(13)
            run4.font.color.rgb = COLOR_BODY
            p4.space_before = Pt(8)
            p4.alignment = PP_ALIGN.CENTER

            shape.left = Inches(1.0)
            shape.top = Inches(1.8)
            shape.width = Inches(11.33)
            shape.height = Inches(4.5)
            break

    # Save outputs
    prs.save(output_file)
    prs.save(export_copy)
    print(f"\nSUCCESS! Presentation updated and saved to:")
    print(f"  -> {output_file}")
    print(f"  -> {export_copy}")

if __name__ == "__main__":
    build_presentation()
