import json
import numpy as np
import pandas as pd
import networkx as nx
from ml.config import PROJECT_ROOT
from ml.spatial import haversine_km
from backend.services.route_service import haversine_distance, calculate_priority_score

CHICAGO_STATIONS = [
    {"id": "North", "name": "North District Station", "latitude": 41.95, "longitude": -87.68},
    {"id": "Central", "name": "Central District Station", "latitude": 41.83, "longitude": -87.65},
    {"id": "South", "name": "South District Station", "latitude": 41.72, "longitude": -87.62}
]

class ChicagoRouteService:
    def __init__(self):
        self.GRID_SIZE = 50
        self.MIN_LAT, self.MAX_LAT = 41.64, 42.03
        self.MIN_LON, self.MAX_LON = -87.94, -87.52
        self.graph = nx.grid_2d_graph(self.GRID_SIZE, self.GRID_SIZE)
        
        for i, j in self.graph.nodes():
            lat = self.MIN_LAT + (self.MAX_LAT - self.MIN_LAT) * (i / (self.GRID_SIZE - 1))
            lon = self.MIN_LON + (self.MAX_LON - self.MIN_LON) * (j / (self.GRID_SIZE - 1))
            self.graph.nodes[(i, j)]["lat"] = lat
            self.graph.nodes[(i, j)]["lon"] = lon

        for u, v in self.graph.edges():
            dist = haversine_distance(
                self.graph.nodes[u]["lat"], self.graph.nodes[u]["lon"],
                self.graph.nodes[v]["lat"], self.graph.nodes[v]["lon"]
            )
            self.graph[u][v]["weight"] = dist * (1.0 + (hash(u) % 10) / 100.0)

    def _get_nearest_node(self, lat: float, lon: float) -> tuple[int, int]:
        best_node = None
        min_dist = float('inf')
        for n, data in self.graph.nodes(data=True):
            d = (data["lat"] - lat)**2 + (data["lon"] - lon)**2
            if d < min_dist:
                min_dist = d
                best_node = n
        return best_node

    def calculate_patrol_route(self, hotspots: list[dict], lambda_param: float, alpha: float, beta: float, gamma: float) -> dict:
        # Calculate P_i for all hotspots
        for h in hotspots:
            h["priority_score"] = calculate_priority_score(h, alpha=alpha, beta=beta, gamma=gamma)
            
        max_p = max(h["priority_score"] for h in hotspots) if hotspots else 1.0
        if max_p == 0: max_p = 1.0
        for h in hotspots:
            h["p_norm"] = h["priority_score"] / max_p

        routes = []
        assigned_hotspots = set()
        
        def astar_heuristic(n1, n2):
            return haversine_distance(self.graph.nodes[n1]["lat"], self.graph.nodes[n1]["lon"], self.graph.nodes[n2]["lat"], self.graph.nodes[n2]["lon"])

        for unit in range(3):
            for station in CHICAGO_STATIONS:
                best_score = -float('inf')
                best_hotspot = None
                best_path_coords = None
                best_dist = 0.0
                
                s_lat, s_lon = station["latitude"], station["longitude"]
                start_node = self._get_nearest_node(s_lat, s_lon)
                
                t_ij_map = {}
                max_t = 0.0001
                for j, target in enumerate(hotspots):
                    if j in assigned_hotspots: continue
                    end_node = self._get_nearest_node(target["latitude"], target["longitude"])
                    try:
                        path = nx.astar_path(self.graph, start_node, end_node, heuristic=astar_heuristic, weight="weight")
                        dist = sum(haversine_distance(self.graph.nodes[path[k]]["lat"], self.graph.nodes[path[k]]["lon"], self.graph.nodes[path[k+1]]["lat"], self.graph.nodes[path[k+1]]["lon"]) for k in range(len(path)-1))
                        t_ij_map[j] = {"dist": dist, "path": path}
                        if dist > max_t: max_t = dist
                    except nx.NetworkXNoPath:
                        pass
                        
                if not t_ij_map: continue

                for j, data in t_ij_map.items():
                    t_norm = data["dist"] / max_t
                    p_norm = hotspots[j]["p_norm"]
                    score = lambda_param * p_norm - (1 - lambda_param) * t_norm
                    if score > best_score:
                        best_score = score
                        best_hotspot = j
                        best_dist = data["dist"]
                        best_path_coords = [[self.graph.nodes[n]["lat"], self.graph.nodes[n]["lon"]] for n in data["path"]]
                        
                if best_hotspot is not None:
                    assigned_hotspots.add(best_hotspot)
                    routes.append({
                        "station_id": station["id"],
                        "station_name": station["name"],
                        "hotspot_id": hotspots[best_hotspot]["hotspot_id"],
                        "latitude": hotspots[best_hotspot]["latitude"],
                        "longitude": hotspots[best_hotspot]["longitude"],
                        "risk_level": hotspots[best_hotspot].get("risk_level", "UNKNOWN"),
                        "risk_score": hotspots[best_hotspot].get("risk_score", 0.0),
                        "crime_count": hotspots[best_hotspot].get("crime_count", 0),
                        "priority_score": hotspots[best_hotspot]["priority_score"],
                        "distance_km": best_dist,
                        "path_coordinates": best_path_coords
                    })
        return {"routes": routes}

hotspots_df = pd.read_csv(PROJECT_ROOT / "data" / "hotspots" / "chicago_hotspots.csv")
hotspots = hotspots_df.head(40).to_dict(orient="records")
route_service = ChicagoRouteService()

# 1. Baseline: Without priority scoring (purely distance-oriented, lambda = 0.0)
# But evaluated on the true priority scores with (alpha=0.4, beta=0.4, gamma=0.2)
res_baseline = route_service.calculate_patrol_route(hotspots, lambda_param=0.0, alpha=0.4, beta=0.4, gamma=0.2)

# 2. Proposed Full DST-CPRO: Multi-objective allocation with priority scoring (lambda = 0.9, alpha=0.4, beta=0.4, gamma=0.2)
res_dst_cpro = route_service.calculate_patrol_route(hotspots, lambda_param=0.9, alpha=0.4, beta=0.4, gamma=0.2)

def analyze_res(name, res):
    routes = res["routes"]
    total_dist = sum(r["distance_km"] for r in routes)
    total_prio = sum(r["priority_score"] for r in routes)
    high_crit_count = sum(1 for r in routes if r["risk_level"] in ["HIGH", "CRITICAL"])
    prio_per_km = total_prio / total_dist if total_dist > 0 else 0.0
    
    print(f"=== {name} ===")
    print(f"Total Routes / Units: {len(routes)}")
    print(f"Total Route Distance: {total_dist:.4f} km")
    print(f"Total Priority Score Covered: {total_prio:.4f}")
    print(f"Number of High/Critical Locations: {high_crit_count} / {len(routes)}")
    print(f"Priority Score per km: {prio_per_km:.4f}")
    print("\nSelected Patrol Locations:")
    for i, r in enumerate(routes, 1):
        print(f"  {i}. Station: {r['station_id']:<7} -> {r['hotspot_id']} (Lat: {r['latitude']:.4f}, Lon: {r['longitude']:.4f}) | Risk: {r['risk_level']:<8} | Priority: {r['priority_score']:.2f} | Dist: {r['distance_km']:.2f} km")
    print("\n")
    return {
        "total_distance_km": total_dist,
        "total_priority": total_prio,
        "high_critical_count": high_crit_count,
        "priority_per_km": prio_per_km,
        "routes": routes
    }

out_base = analyze_res("1. Baseline (Without Priority Scoring, Distance-Only lambda=0.0)", res_baseline)
out_cpro = analyze_res("2. Full DST-CPRO (With Priority Scoring lambda=0.9, alpha=0.4, beta=0.4, gamma=0.2)", res_dst_cpro)

