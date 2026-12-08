import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def draw_box(ax, center_x, center_y, width, height, title, subtitle=None, fill='#F8F9FA', border='#2C3E50', text_color='#1B2631', fontsize=9.5):
    box = patches.FancyBboxPatch(
        (center_x - width/2, center_y - height/2), width, height,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        edgecolor=border, facecolor=fill, lw=1.8, zorder=2
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(center_x, center_y + height*0.20, title, ha='center', va='center', 
                fontsize=fontsize+1, fontweight='bold', color=text_color, zorder=3)
        ax.text(center_x, center_y - height*0.18, subtitle, ha='center', va='center', 
                fontsize=fontsize-0.5, color='#4A5568', zorder=3, linespacing=1.15)
    else:
        ax.text(center_x, center_y, title, ha='center', va='center', 
                fontsize=fontsize, fontweight='bold', color=text_color, zorder=3, linespacing=1.15)

def draw_arrow(ax, x1, y1, x2, y2, color='#2C3E50', lw=1.6):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, mutation_scale=12), zorder=1)

def main():
    fig, ax = plt.subplots(figsize=(11, 13.5), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 14.5)
    ax.axis('off')

    # Title
    ax.text(5.5, 14.0, "DST-CPRO: End-to-End System Architecture", ha='center', va='center',
            fontsize=15, fontweight='bold', color='#1A5276')
    ax.text(5.5, 13.6, "Predictive Spatio-Temporal Machine Learning, A* Patrol Routing & Multi-Source RAG Advisory", ha='center', va='center',
            fontsize=10, fontstyle='italic', color='#566573')

    bw, bh = 3.2, 0.95

    # 1. Ingestion Layer
    y1 = 12.6
    draw_box(ax, 5.5, y1, 7.8, bh, "Data Ingestion & Cleaning Layer", 
             "Municipal Incident Feeds (Chicago / Bengaluru), Deduplication & Coordinate Validation", 
             fill='#FADBD8', border='#C0392B', text_color='#78281F')

    # 2. Feature & Spatial Layer
    y2 = 10.9
    draw_box(ax, 3.2, y2, bw+0.2, bh, "Causal Spatio-Temporal Features", "Cyclical Hour Sin/Cos, Trailing 7d/14d/30d Rolling Densities", 
             fill='#EAF2F8', border='#2980B9', text_color='#154360')
    draw_box(ax, 7.8, y2, bw+0.2, bh, "DBSCAN Hotspot Detection", "Spherical Haversine (eps=0.25km, MinPts=15) -> Hotspot Centroids", 
             fill='#FEF9E7', border='#D4AC0D', text_color='#7D6608')

    draw_arrow(ax, 4.2, y1 - bh/2, 3.2, y2 + bh/2)
    draw_arrow(ax, 6.8, y1 - bh/2, 7.8, y2 + bh/2)

    # 3. ML Risk Modeling Layer
    y3 = 9.2
    draw_box(ax, 2.3, y3, 2.6, bh, "Random Forest Classifier", "100 Trees, Max Depth 10\n71.49% Acc | 0.915 AUC",
             fill='#FDEDEC', border='#C0392B', text_color='#78281F')
    draw_box(ax, 5.5, y3, 3.0, bh, "4-Class Risk Prediction", "Low, Medium, High, Critical\nPosterior Probabilities",
             fill='#F5EEF8', border='#8E44AD', text_color='#512E5F')
    draw_box(ax, 8.7, y3, 2.6, bh, "XGBoost Classifier", "eta=0.08, Max Depth 6\n74.36% Acc | 0.935 AUC",
             fill='#FDEDEC', border='#C0392B', text_color='#78281F')

    draw_arrow(ax, 3.2, y2 - bh/2, 2.3, y3 + bh/2)
    draw_arrow(ax, 3.2, y2 - bh/2, 8.7, y3 + bh/2)
    draw_arrow(ax, 7.8, y2 - bh/2, 5.5, y3 + bh/2)
    draw_arrow(ax, 3.6, y3, 4.0, y3)
    draw_arrow(ax, 7.4, y3, 7.0, y3)

    # 4. Priority Scoring & Patrol Allocation Layer
    y4 = 7.4
    draw_box(ax, 3.2, y4, bw+0.2, bh, "Priority Scoring Engine", "Composite P_i = 0.4 R_i + 0.4 S_i + 0.2 V_i\nBalances Risk, Severity & Volume",
             fill='#EAF2F8', border='#2980B9', text_color='#154360')
    draw_box(ax, 7.8, y4, bw+0.2, bh, "A* Heuristic Patrol Router", "2,500-Node Topological Road Graph\n+28.57% Priority Serviced over Greedy",
             fill='#E8F8F5', border='#16A085', text_color='#0E6251')

    draw_arrow(ax, 5.5, y3 - bh/2, 3.2, y4 + bh/2)
    draw_arrow(ax, 4.9, y4, 6.1, y4)

    # 5. Multi-Source RAG Knowledge Layer (NEW)
    y5 = 5.5
    draw_box(ax, 3.2, y5, bw+0.2, bh, "Wikipedia Knowledge Retrieval", "MediaWiki API: Locality Background,\nDemographics & Spatial Boundaries",
             fill='#EBF5FB', border='#2980B9', text_color='#1A5276')
    draw_box(ax, 7.8, y5, bw+0.2, bh, "OpenStreetMap Overpass API", "Emergency Amenities: Hospitals, Police,\nTransit Stations & Arterial Highways",
             fill='#E8F8F5', border='#16A085', text_color='#0E6251')

    # 6. Generative AI Safety Advisory Layer (NEW)
    y6 = 3.6
    draw_box(ax, 5.5, y6, 7.8, bh, "Grounded Gemini LLM Advisory Engine", 
             "Strict Grounding Protocol: Segregates ML Risk Scores from Physical POI Facts;\nProduces Actionable Precautions & Verifiable Source Citations",
             fill='#FEF5E7', border='#E67E22', text_color='#935116')

    draw_arrow(ax, 3.2, y4 - bh/2, 4.0, y6 + bh/2)
    draw_arrow(ax, 3.2, y5 - bh/2, 4.5, y6 + bh/2)
    draw_arrow(ax, 7.8, y5 - bh/2, 6.5, y6 + bh/2)

    # 7. Unified Presentation Layer (UI)
    y7 = 1.7
    draw_box(ax, 5.5, y7, 7.8, bh, "Unified Law Enforcement & Citizen Platform", 
             "FastAPI Async Backend + React/Vite Dashboard: Interactive Risk Heatmaps,\nPatrol Dispatching & ChatGPT-Style AI Safety Assistant with Multi-Turn Memory",
             fill='#EAFAF1', border='#27AE60', text_color='#145A32')

    draw_arrow(ax, 7.8, y4 - bh/2, 7.0, y7 + bh/2)
    draw_arrow(ax, 5.5, y6 - bh/2, 5.5, y7 + bh/2)

    plt.tight_layout()
    os.makedirs("reports/figures", exist_ok=True)
    plt.savefig("reports/figures/Figure1_Architecture.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("reports/figures/Figure1_Architecture.png updated successfully.")

if __name__ == "__main__":
    main()
