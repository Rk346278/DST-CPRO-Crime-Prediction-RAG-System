"""
DST-CPRO Flask application — Dynamic Crime Hotspot Prediction System.

Routes
------
/           : Welcome / home page
/dashboard  : Hotspot analysis dashboard with Folium map
"""

from __future__ import annotations

import folium
from flask import Flask, render_template, request

from clustering_and_ml import (
    DBSCAN_EPS_KM,
    DBSCAN_MIN_SAMPLES,
    detect_and_score_hotspots,
    risk_color,
    train_risk_model,
)
from data_processing import DAY_NAMES, prepare_dataset

# Bengaluru map centre (city centroid).
BENGALURU_CENTER = (12.9716, 77.5946)
MAP_ZOOM = 11

# Risk colour palette for map markers and table badges.
RISK_HEX = {
    "red": "#d9534f",
    "orange": "#f0ad4e",
    "green": "#5cb85c",
}

app = Flask(__name__)

# Loaded once at startup for fast request handling.
CRIME_DATA = prepare_dataset()
RISK_MODEL = train_risk_model(CRIME_DATA)


def build_hotspot_map(hotspots) -> str:
    """
    Build a Folium map centred on Bengaluru with colour-coded risk circles.

    Each marker includes an interactive popup with Hotspot ID, incident count,
    and predicted risk score. Returns HTML for Jinja2 embedding.
    """
    crime_map = folium.Map(
        location=BENGALURU_CENTER,
        zoom_start=MAP_ZOOM,
        tiles="cartodbdark_matter",
    )

    if hotspots.empty:
        folium.Marker(
            location=BENGALURU_CENTER,
            popup=(
                "No DBSCAN hotspots detected for this time window. "
                "Try selecting a different day or hour."
            ),
            icon=folium.Icon(color="blue", icon="info-sign"),
        ).add_to(crime_map)
    else:
        for _, row in hotspots.iterrows():
            color_name = risk_color(row["risk_score"])
            hex_color = RISK_HEX[color_name]
            marker_radius = max(10, min(int(row["incident_count"]) * 2, 22))

            popup_html = (
                f"<div style='font-family:sans-serif; min-width:180px;'>"
                f"<b>Hotspot ID:</b> {row['hotspot_id']}<br>"
                f"<b>Station:</b> {row['police_station']}<br>"
                f"<b>Incident Count:</b> {int(row['incident_count'])}<br>"
                f"<b>Predicted Risk Score:</b> "
                f"<span style='color:{hex_color}; font-weight:bold;'>"
                f"{row['risk_score']:.1f}</span>"
                f"</div>"
            )
            tooltip_text = (
                f"{row['hotspot_id']} | "
                f"{int(row['incident_count'])} incidents | "
                f"Risk {row['risk_score']:.1f}"
            )

            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=marker_radius,
                color=hex_color,
                fill=True,
                fill_color=hex_color,
                fill_opacity=0.7,
                weight=2,
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=folium.Tooltip(tooltip_text),
            ).add_to(crime_map)

    return crime_map.get_root().render()


def top_hotspots(hotspots, top_n: int = 5) -> list[dict]:
    """Return the top-N unique police station areas ranked by predicted risk score."""
    if hotspots.empty:
        return []

    deduped = (
        hotspots.sort_values("risk_score", ascending=False)
        .groupby("police_station", as_index=False)
        .first()
    )
    ranked = deduped.sort_values("risk_score", ascending=False).head(top_n)
    return [
        {
            "hotspot_id": row["hotspot_id"],
            "police_station": row["police_station"],
            "latitude": round(row["latitude"], 6),
            "longitude": round(row["longitude"], 6),
            "incident_count": int(row["incident_count"]),
            "risk_score": row["risk_score"],
            "risk_color": risk_color(row["risk_score"]),
        }
        for _, row in ranked.iterrows()
    ]


@app.route("/")
def home():
    """Render the DST-CPRO welcome page."""
    return render_template("home.html")


@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    """
    Render the hotspot dashboard.

    Accepts GET (defaults) and POST (form submission) to filter by day/hour,
    run DBSCAN + XGBoost, and embed the resulting Folium map.
    """
    selected_day = request.form.get("day_of_week", "Friday")
    selected_hour = int(request.form.get("hour", 20))

    if selected_day not in DAY_NAMES:
        selected_day = "Friday"
    selected_hour = max(0, min(23, selected_hour))

    filtered_count = len(
        CRIME_DATA[
            (CRIME_DATA["day_of_week"] == selected_day)
            & (CRIME_DATA["hour"] == selected_hour)
        ]
    )

    hotspots = detect_and_score_hotspots(
        CRIME_DATA,
        RISK_MODEL,
        selected_day,
        selected_hour,
    )

    return render_template(
        "dashboard.html",
        days=DAY_NAMES,
        selected_day=selected_day,
        selected_hour=selected_hour,
        filtered_count=filtered_count,
        hotspot_count=len(hotspots),
        map_html=build_hotspot_map(hotspots),
        top_hotspots=top_hotspots(hotspots),
        dbscan_eps=DBSCAN_EPS_KM,
        dbscan_min_samples=DBSCAN_MIN_SAMPLES,
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
