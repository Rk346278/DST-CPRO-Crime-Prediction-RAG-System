import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def draw_rounded_rect(ax, x, y, w, h, text, title=None, fill='#EBF5FB', border='#2980B9', text_color='#1A5276', fontsize=9):
    box = patches.FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.15",
        edgecolor=border, facecolor=fill, lw=2, zorder=2
    )
    ax.add_patch(box)
    if title:
        ax.text(x, y + h*0.22, title, ha='center', va='center', fontsize=fontsize+1.5, fontweight='bold', color=text_color, zorder=3)
        ax.text(x, y - h*0.14, text, ha='center', va='center', fontsize=fontsize, color='#2C3E50', zorder=3, linespacing=1.2)
    else:
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, fontweight='bold', color=text_color, zorder=3, linespacing=1.2)

def draw_circle_process(ax, x, y, r, text, num="0.0", fill='#E8F8F5', border='#16A085', text_color='#0E6251', fontsize=9.5):
    circle = patches.Circle((x, y), r, edgecolor=border, facecolor=fill, lw=2.5, zorder=2)
    ax.add_patch(circle)
    ax.text(x, y + r*0.42, f"[{num}]", ha='center', va='center', fontsize=fontsize+1, fontweight='bold', color=border, zorder=3)
    ax.text(x, y - r*0.10, text, ha='center', va='center', fontsize=fontsize, fontweight='bold', color=text_color, zorder=3, linespacing=1.15)

def draw_datastore(ax, x, y, w, h, text, num="D1", fill='#FEF9E7', border='#D4AC0D', text_color='#7D6608', fontsize=8.5):
    box = patches.Rectangle((x - w/2, y - h/2), w, h, edgecolor=border, facecolor=fill, lw=1.8, zorder=2)
    ax.add_patch(box)
    # divider for store ID
    ax.plot([x - w/2 + w*0.20, x - w/2 + w*0.20], [y - h/2, y + h/2], color=border, lw=1.8, zorder=3)
    ax.text(x - w/2 + w*0.10, y, num, ha='center', va='center', fontsize=fontsize+1, fontweight='bold', color=border, zorder=3)
    ax.text(x + w*0.10, y, text, ha='center', va='center', fontsize=fontsize, fontweight='bold', color=text_color, zorder=3, linespacing=1.15)

def draw_arrow(ax, x1, y1, x2, y2, label="", rad=0.0, label_offset=(0, 0.15), fontsize=8, color='#34495E'):
    connectionstyle = f"arc3,rad={rad}" if rad != 0 else "arc3"
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color=color, mutation_scale=13, connectionstyle=connectionstyle),
        zorder=1
    )
    if label:
        mx = (x1 + x2) / 2 + label_offset[0]
        my = (y1 + y2) / 2 + label_offset[1]
        ax.text(mx, my, label, ha='center', va='center', fontsize=fontsize, color='#1B2631',
                bbox=dict(boxstyle="square,pad=0.15", facecolor='white', edgecolor='#D5D8DC', lw=0.6, alpha=0.95), zorder=4)

def generate_dfd_level_0():
    fig, ax = plt.subplots(figsize=(13.33, 7.5), dpi=300)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.5)
    ax.axis('off')
    
    # Title Banner
    ax.text(7.5, 8.1, "Data Flow Diagram (DFD) — Level 0: Updated Context Diagram", ha='center', va='center',
            fontsize=15, fontweight='bold', color='#1A5276')
    ax.text(7.5, 7.75, "DST-CPRO System: Predictive Hotspot Discovery, A* Patrol Routing & Generative AI Safety Advisory", ha='center', va='center',
            fontsize=10.5, fontstyle='italic', color='#566573')

    # Central Process
    draw_circle_process(ax, 7.5, 4.3, 1.65, "DST-CPRO Core Engine\nHotspot Prediction,\nPatrol Optimization &\nConversational AI Advisory", 
                        num="0.0", fill='#EAF2F8', border='#2471A3', text_color='#154360', fontsize=10)

    # External Entities
    # 1. Crime Data Sources (Top Left)
    draw_rounded_rect(ax, 2.2, 6.7, 2.7, 1.25, "Municipal Incident Feeds\n(Chicago / Bangalore Records)\nCoords, Time, Offense Type",
                      title="CRIME DATA SOURCES", fill='#FADBD8', border='#C0392B', text_color='#78281F', fontsize=8.5)

    # 2. External Knowledge & AI APIs (Top Right)
    draw_rounded_rect(ax, 12.8, 6.7, 2.7, 1.25, "Wikipedia MediaWiki API\nOpenStreetMap Overpass API\nGoogle Gemini Generative LLM",
                      title="EXTERNAL KNOWLEDGE & AI", fill='#E8F8F5', border='#16A085', text_color='#0E6251', fontsize=8.5)

    # 3. Police Command / Dispatcher (Center Right)
    draw_rounded_rect(ax, 12.8, 4.3, 2.7, 1.25, "Law Enforcement Control\nThreat Surface Evaluation\nAutomated Fleet Dispatch",
                      title="POLICE DISPATCHER", fill='#D5F5E3', border='#27AE60', text_color='#145A32', fontsize=8.5)

    # 4. Patrol Fleet Units (Bottom Right)
    draw_rounded_rect(ax, 12.8, 1.9, 2.7, 1.25, "Station Units (North, Central, South)\nField Vehicle AVL / GPS\nWaypoint Navigation",
                      title="PATROL FLEET UNITS", fill='#FCF3CF', border='#D4AC0D', text_color='#7D6608', fontsize=8.5)

    # 5. Citizen & Field Inquiries (Center Left)
    draw_rounded_rect(ax, 2.2, 4.3, 2.7, 1.25, "Web & Mobile Users\nConversational Safety Chat\nNight Travel & Facility Inquiries",
                      title="CITIZEN & PUBLIC USERS", fill='#EBF5FB', border='#2980B9', text_color='#1A5276', fontsize=8.5)

    # Data Stores
    draw_datastore(ax, 2.2, 1.8, 2.8, 0.9, "Historical Crime DB\n& Spatial Radian Index", num="D1", fontsize=8.5)
    draw_datastore(ax, 6.1, 1.1, 2.8, 0.85, "Road Graph & Models\n(2,500 Nodes / XGBoost)", num="D2", fontsize=8.5)
    draw_datastore(ax, 9.2, 1.1, 2.8, 0.85, "Geo-Knowledge Store\n(OSM & Wikipedia Cache)", num="D3", fontsize=8.5)

    # Connecting Arrows
    # 1. Crime Feeds -> 0.0
    draw_arrow(ax, 3.55, 6.7, 6.0, 5.2, "Raw Incident Logs (Coords, Timestamps, Categories)", rad=0.06, label_offset=(-0.1, 0.22), fontsize=7.5)

    # 2. Knowledge Feeds <-> 0.0
    draw_arrow(ax, 8.9, 5.3, 11.45, 6.7, "RAG Query Context (Locality, Amenities)", rad=-0.06, label_offset=(0.1, 0.22), fontsize=7.5)
    draw_arrow(ax, 11.45, 6.3, 9.0, 4.9, "Wikipedia Summaries, OSM POIs, Gemini Answers", rad=0.06, label_offset=(0.2, -0.22), fontsize=7.5)

    # 3. Dispatcher <-> 0.0
    draw_arrow(ax, 11.45, 4.6, 9.2, 4.6, "Query Filters (Date, Hour, α, β, λ)", rad=0.0, label_offset=(0.0, 0.16), fontsize=7.5)
    draw_arrow(ax, 9.2, 4.0, 11.45, 4.0, "Risk Maps, 4-Class Tiers, Ranked Hotspots", rad=0.0, label_offset=(0.0, -0.16), fontsize=7.5)

    # 4. DST-CPRO -> Patrol Fleet
    draw_arrow(ax, 8.9, 3.4, 11.45, 2.1, "Optimized Routes, Turn Waypoints & Assigned Priorities", rad=-0.06, label_offset=(0.1, -0.22), fontsize=7.5)

    # 5. Citizen Chat <-> 0.0
    draw_arrow(ax, 3.55, 4.6, 5.85, 4.6, "Natural Language Questions (Safety, Hospitals, Transit)", rad=0.0, label_offset=(0.0, 0.16), fontsize=7.5)
    draw_arrow(ax, 5.85, 4.0, 3.55, 4.0, "Grounded Precautions, Geo-Facts & Reference Links", rad=0.0, label_offset=(0.0, -0.16), fontsize=7.5)

    # 6. Data Stores <-> 0.0
    draw_arrow(ax, 3.6, 2.1, 6.1, 3.4, "Rolling Historical Densities (7d, 14d, 30d)", rad=-0.06, label_offset=(-0.1, -0.2), fontsize=7.5)
    draw_arrow(ax, 6.1, 1.55, 6.8, 2.7, "Topological Weights & ML Classifiers", rad=-0.04, label_offset=(-0.35, 0.0), fontsize=7.5)
    draw_arrow(ax, 8.2, 2.7, 9.2, 1.55, "OSM Emergency Amenities & Wiki Context", rad=-0.04, label_offset=(0.4, 0.0), fontsize=7.5)

    plt.tight_layout()
    os.makedirs("reports/figures", exist_ok=True)
    plt.savefig("reports/figures/dfd_level_0.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("reports/figures/dfd_level_0.png updated successfully.")

def generate_dfd_level_1():
    fig, ax = plt.subplots(figsize=(13.33, 7.8), dpi=300)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 9.0)
    ax.axis('off')

    # Title Banner
    ax.text(7.75, 8.6, "Data Flow Diagram (DFD) — Level 1: Subsystem Architecture", ha='center', va='center',
            fontsize=15, fontweight='bold', color='#1A5276')
    ax.text(7.75, 8.25, "Detailed Functional Processes including Multi-Source RAG & Conversational Safety Advisory", ha='center', va='center',
            fontsize=10.5, fontstyle='italic', color='#566573')

    # Subsystem Processes (Circles)
    # Row 1 (Top): Data Pipeline & Spatial Clustering
    # 1.0 Preprocessing
    draw_circle_process(ax, 2.0, 6.7, 0.85, "Ingestion &\nPreprocessing", num="1.0",
                        fill='#EAF2F8', border='#2980B9', text_color='#154360', fontsize=8.5)
    # 2.0 Feature Engineering
    draw_circle_process(ax, 5.7, 6.7, 0.85, "Spatio-Temporal\nFeature Eng.", num="2.0",
                        fill='#EAF2F8', border='#2980B9', text_color='#154360', fontsize=8.5)
    # 3.0 DBSCAN Hotspots
    draw_circle_process(ax, 9.4, 6.7, 0.85, "DBSCAN Hotspot\nClustering", num="3.0",
                        fill='#FEF9E7', border='#D4AC0D', text_color='#7D6608', fontsize=8.5)

    # Row 2 (Middle): ML Prediction & Patrol Optimization
    # 4.0 ML Risk Prediction
    draw_circle_process(ax, 5.7, 3.8, 0.85, "4-Class ML Risk\nClassification", num="4.0",
                        fill='#FDEDEC', border='#C0392B', text_color='#78281F', fontsize=8.5)
    # 5.0 Priority Scoring
    draw_circle_process(ax, 9.4, 3.8, 0.85, "Multi-Attribute\nPriority Scoring", num="5.0",
                        fill='#F5EEF8', border='#8E44AD', text_color='#512E5F', fontsize=8.5)
    # 6.0 A* Patrol Route Optimization
    draw_circle_process(ax, 13.5, 3.8, 0.85, "A* Heuristic Patrol\nOptimization", num="6.0",
                        fill='#E8F8F5', border='#16A085', text_color='#0E6251', fontsize=8.5)

    # Row 3 / Column 4: RAG, LLM & Unified UI Platform
    # 7.0 Multi-Source RAG Retrieval
    draw_circle_process(ax, 2.0, 3.8, 0.85, "Multi-Source RAG\nGeo Retrieval", num="7.0",
                        fill='#E8F8F5', border='#16A085', text_color='#0E6251', fontsize=8.5)
    # 8.0 Grounded Generative AI Safety Advisory
    draw_circle_process(ax, 2.0, 1.2, 0.85, "Grounded Gemini\nSafety Advisory", num="8.0",
                        fill='#FEF5E7', border='#E67E22', text_color='#935116', fontsize=8.5)
    # 9.0 Unified Command & Chatbot Platform
    draw_circle_process(ax, 13.5, 6.7, 0.85, "Unified Command &\nAI Chatbot UI", num="9.0",
                        fill='#EAFAF1', border='#27AE60', text_color='#145A32', fontsize=8.5)

    # Data Stores
    draw_datastore(ax, 2.0, 8.0, 2.4, 0.65, "Raw Incident Logs\n(Chicago / Bangalore)", num="D1", fontsize=8)
    draw_datastore(ax, 5.7, 1.3, 2.4, 0.65, "Trained ML Ensembles\n(XGBoost / RF Models)", num="D2", fontsize=8)
    draw_datastore(ax, 10.5, 1.3, 2.5, 0.65, "Road Graph (2,500 Nodes)\n& Station Coordinates", num="D3", fontsize=8)
    draw_datastore(ax, 5.7, 2.5, 2.5, 0.65, "RAG Knowledge Index\n(OSM POIs & Wiki Cache)", num="D4", fontsize=8)

    # Data Flows (Arrows)
    # D1 -> 1.0
    draw_arrow(ax, 2.0, 7.65, 2.0, 7.55, "Incident Data", fontsize=7.5, label_offset=(0.35, 0.0))
    # 1.0 -> 2.0
    draw_arrow(ax, 2.85, 6.7, 4.85, 6.7, "Cleaned Coords\n& Timestamps", fontsize=7.5, label_offset=(0.0, 0.22))
    # 2.0 -> 3.0
    draw_arrow(ax, 6.55, 6.7, 8.55, 6.7, "Haversine Distance\nMatrices", fontsize=7.5, label_offset=(0.0, 0.22))
    # 2.0 -> 4.0
    draw_arrow(ax, 5.7, 5.85, 5.7, 4.65, "Causal Densities (7d/14d/30d)\n& Cyclical Temporal Harmonics", fontsize=7.5, label_offset=(0.85, 0.0))
    # D2 -> 4.0
    draw_arrow(ax, 5.7, 1.65, 5.7, 2.95, "Fitted Ensembles", fontsize=7.5, label_offset=(0.55, 0.0))
    # 3.0 -> 5.0
    draw_arrow(ax, 9.4, 5.85, 9.4, 4.65, "Centroids, Volume &\nDominant Crime Type", fontsize=7.5, label_offset=(0.85, 0.0))
    # 4.0 -> 5.0
    draw_arrow(ax, 6.55, 3.8, 8.55, 3.8, "Posterior Risk Probs\nR_i Tier Assignment", fontsize=7.5, label_offset=(0.0, 0.22))
    # 5.0 -> 6.0
    draw_arrow(ax, 10.25, 3.8, 12.65, 3.8, "Priority Composite\nP_i = 0.4R+0.4S+0.2V", fontsize=7.5, label_offset=(0.0, 0.22))
    # D3 -> 6.0
    draw_arrow(ax, 11.75, 1.65, 13.0, 2.95, "Topological Graph Weights", fontsize=7.5, label_offset=(0.5, -0.1))
    # 6.0 -> 9.0
    draw_arrow(ax, 13.5, 4.65, 13.5, 5.85, "A* Route Waypoints &\nAssigned Fleet Priority", fontsize=7.5, label_offset=(0.95, 0.0))
    # 3.0 -> 9.0
    draw_arrow(ax, 10.25, 6.7, 12.65, 6.7, "Hotspot Centroid Markers", fontsize=7.5, label_offset=(0.0, 0.22))

    # New RAG and Conversational AI Flows
    # 4.0 -> 8.0 (Prediction Context to Advisory)
    draw_arrow(ax, 4.85, 3.8, 2.85, 2.0, "Predicted Risk Score & Tier", rad=-0.08, fontsize=7.5, label_offset=(-0.1, -0.22))
    # 9.0 -> 7.0 & 8.0 (User Chat Query)
    draw_arrow(ax, 12.65, 6.9, 2.85, 4.0, "User Locality Safety Query (Chatbot)", rad=0.12, fontsize=7.5, label_offset=(0.0, 0.25))
    # D4 <-> 7.0 (Knowledge Store)
    draw_arrow(ax, 4.45, 2.5, 2.85, 3.5, "Cached POIs & Wiki Summaries", rad=-0.05, fontsize=7.5, label_offset=(0.1, 0.2))
    # 7.0 -> 8.0 (Retrieved Context to Gemini)
    draw_arrow(ax, 2.0, 2.95, 2.0, 2.05, "Retrieved Infra Facts\n(Hospitals, Police, Transit)", fontsize=7.5, label_offset=(-0.85, 0.0))
    # 8.0 -> 9.0 (Grounded Advisory to UI)
    draw_arrow(ax, 2.85, 1.2, 12.65, 6.4, "Grounded Safety Advisory & Verified Sources", rad=-0.12, fontsize=7.5, label_offset=(0.0, -0.25))

    plt.tight_layout()
    plt.savefig("reports/figures/dfd_level_1.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("reports/figures/dfd_level_1.png updated successfully.")

if __name__ == "__main__":
    generate_dfd_level_0()
    generate_dfd_level_1()

