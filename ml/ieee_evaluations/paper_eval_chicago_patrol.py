import json
import logging
import pandas as pd
import numpy as np
import networkx as nx

from ml.config import PROJECT_ROOT
from backend.services.route_service import haversine_distance, calculate_priority_score

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

CHICAGO_STATIONS = [
    {"id": "North", "name": "North District Station", "latitude": 41.95, "longitude": -87.68},
    {"id": "Central", "name": "Central District Station", "latitude": 41.83, "longitude": -87.65},
    {"id": "South", "name": "South District Station", "latitude": 41.72, "longitude": -87.62},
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

    def calculate_patrol_route(self, hotspots: list[dict], lambda_param: float = 0.7) -> dict:
        if not hotspots: return {"routes": []}

        for h in hotspots:
            h["priority_score"] = calculate_priority_score(h)
            
        max_p = max(h["priority_score"] for h in hotspots) if hotspots else 1.0
        if max_p == 0: max_p = 1.0
        for h in hotspots:
            h["p_norm"] = h["priority_score"] / max_p

        routes = []
        assigned_hotspots = set()
        
        def astar_heuristic(n1, n2):
            return haversine_distance(
                self.graph.nodes[n1]["lat"], self.graph.nodes[n1]["lon"],
                self.graph.nodes[n2]["lat"], self.graph.nodes[n2]["lon"]
            )

        # 3 units per station
        for unit in range(3):
            for station in CHICAGO_STATIONS:
                best_score = -float('inf')
                best_hotspot = None
                best_path_coords = None
                
                s_lat, s_lon = station["latitude"], station["longitude"]
                start_node = self._get_nearest_node(s_lat, s_lon)
                
                t_ij_map = {}
                max_t = 0.0001
                for j, target in enumerate(hotspots):
                    if j in assigned_hotspots: continue
                    end_node = self._get_nearest_node(target["latitude"], target["longitude"])
                    try:
                        path = nx.astar_path(self.graph, start_node, end_node, heuristic=astar_heuristic, weight="weight")
                        dist = sum(haversine_distance(self.graph.nodes[path[k]]["lat"], self.graph.nodes[path[k]]["lon"],
                                                      self.graph.nodes[path[k+1]]["lat"], self.graph.nodes[path[k+1]]["lon"]) 
                                   for k in range(len(path)-1))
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
                        best_path_coords = [[self.graph.nodes[n]["lat"], self.graph.nodes[n]["lon"]] for n in data["path"]]
                        
                if best_hotspot is not None:
                    assigned_hotspots.add(best_hotspot)
                    routes.append({
                        "priority_score": hotspots[best_hotspot]["priority_score"],
                        "path_coordinates": best_path_coords
                    })

        return {"routes": routes}

def main():
    logger.info("Evaluating Chicago Patrol Routing for IEEE Paper")
    hotspots_df = pd.read_csv(PROJECT_ROOT / "data" / "hotspots" / "chicago_hotspots.csv")
    hotspots = hotspots_df.head(40).to_dict(orient="records")
    
    route_service = ChicagoRouteService()
    
    # Baseline: purely nearest
    baseline_results = route_service.calculate_patrol_route(hotspots, lambda_param=0.0)
    baseline_distance = sum(sum(haversine_distance(p[i][0], p[i][1], p[i+1][0], p[i+1][1]) for i in range(len(p)-1)) for r in baseline_results["routes"] for p in [r["path_coordinates"]])
    baseline_priority = sum(r["priority_score"] for r in baseline_results["routes"])

    # Optimized: heavy priority weighting
    results = route_service.calculate_patrol_route(hotspots, lambda_param=0.9)
    optimized_distance = sum(sum(haversine_distance(p[i][0], p[i][1], p[i+1][0], p[i+1][1]) for i in range(len(p)-1)) for r in results["routes"] for p in [r["path_coordinates"]])
    optimized_priority = sum(r["priority_score"] for r in results["routes"])
        
    metrics = {
        "dataset": "Chicago",
        "optimized_total_distance_km": float(optimized_distance),
        "baseline_total_distance_km": float(baseline_distance),
        "distance_difference_km": float(optimized_distance - baseline_distance),
        "optimized_priority_serviced": float(optimized_priority),
        "baseline_priority_serviced": float(baseline_priority),
        "priority_improvement_percentage": float((optimized_priority - baseline_priority) / baseline_priority * 100) if baseline_priority > 0 else 0.0
    }
    
    with open(PROJECT_ROOT / "reports" / "paper_chicago_patrol_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
