"""Route Service utilizing NetworkX to calculate patrol routes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import networkx as nx

BENGALURU_STATIONS = [
    {"id": "Central", "name": "Central Police Station", "latitude": 12.9716, "longitude": 77.5946},
    {"id": "East", "name": "East Police Station", "latitude": 12.9800, "longitude": 77.6400},
    {"id": "South", "name": "South Police Station", "latitude": 12.9300, "longitude": 77.5800},
]

# Bengaluru bounding box for synthetic road network
MIN_LAT, MAX_LAT = 12.80, 13.15
MIN_LON, MAX_LON = 77.45, 77.80
GRID_SIZE = 50  # 50x50 grid


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def calculate_priority_score(hotspot: dict, alpha: float = 0.5, beta: float = 0.3, gamma: float = 0.2) -> float:
    """
    P_i = alpha * R_i + beta * S_i + gamma * V_i
    R_i: Risk score (0-100)
    S_i: Severity mapping (0-100) based on crime type
    V_i: Volume / count normalized (0-100)
    """
    r_i = float(hotspot.get("risk_score", 50.0))
    
    # Simple severity mapping
    severity_map = {
        "Assault": 100.0, "Robbery": 100.0,
        "Burglary": 70.0, "Vehicle Theft": 60.0,
        "Theft": 50.0, "Fraud": 30.0
    }
    dominant = hotspot.get("dominant_crime", "Theft")
    s_i = severity_map.get(dominant, 50.0)
    
    # Normalize volume assuming max 50 incidents per hotspot
    v_i = min(float(hotspot.get("crime_count", 10)) / 50.0 * 100.0, 100.0)
    
    p_i = alpha * r_i + beta * s_i + gamma * v_i
    return p_i


@dataclass
class RouteService:
    graph: nx.Graph

    @classmethod
    def create(cls) -> "RouteService":
        # Create a synthetic grid graph representing a road network
        G = nx.grid_2d_graph(GRID_SIZE, GRID_SIZE)
        
        # Add spatial attributes to nodes and edge weights based on distance
        for i, j in G.nodes():
            lat = MIN_LAT + (MAX_LAT - MIN_LAT) * (i / (GRID_SIZE - 1))
            lon = MIN_LON + (MAX_LON - MIN_LON) * (j / (GRID_SIZE - 1))
            G.nodes[(i, j)]["lat"] = lat
            G.nodes[(i, j)]["lon"] = lon

        for u, v in G.edges():
            dist = haversine_distance(
                G.nodes[u]["lat"], G.nodes[u]["lon"],
                G.nodes[v]["lat"], G.nodes[v]["lon"]
            )
            # Add some random traffic variance to weights
            G[u][v]["weight"] = dist * (1.0 + (hash(u) % 10) / 100.0)

        return cls(graph=G)

    def _get_nearest_node(self, lat: float, lon: float) -> tuple[int, int]:
        # Simple Euclidean distance mapping to grid
        best_node = None
        min_dist = float('inf')
        for n, data in self.graph.nodes(data=True):
            d = (data["lat"] - lat)**2 + (data["lon"] - lon)**2
            if d < min_dist:
                min_dist = d
                best_node = n
        return best_node

    def calculate_patrol_route(self, hotspots: list[dict], lambda_param: float = 0.7) -> dict:
        """
        Calculates optimized routes using scalarized objective:
        Score(i,j) = lambda * P_j - (1 - lambda) * T_ij
        """
        if not hotspots:
            return {"routes": [], "stations": BENGALURU_STATIONS}

        # Calculate Priority Scores P_j
        for h in hotspots:
            h["priority_score"] = calculate_priority_score(h)
            
        # Normalize P_j to [0, 1]
        max_p = max(h["priority_score"] for h in hotspots) if hotspots else 1.0
        if max_p == 0: max_p = 1.0
        for h in hotspots:
            h["p_norm"] = h["priority_score"] / max_p

        routes = []
        assigned_hotspots = set()
        
        # Heuristic for A*
        def astar_heuristic(n1, n2):
            return haversine_distance(
                self.graph.nodes[n1]["lat"], self.graph.nodes[n1]["lon"],
                self.graph.nodes[n2]["lat"], self.graph.nodes[n2]["lon"]
            )

        # For each station, find the best hotspot based on objective score
        for station in BENGALURU_STATIONS:
            best_score = -float('inf')
            best_hotspot = None
            best_path_coords = None
            
            s_lat, s_lon = station["latitude"], station["longitude"]
            start_node = self._get_nearest_node(s_lat, s_lon)
            
            # Normalize Travel Time T_ij (we use distance as proxy for time)
            # Precompute T_ij for this station to all unassigned hotspots to normalize it
            t_ij_map = {}
            max_t = 0.0001
            for j, target in enumerate(hotspots):
                if j in assigned_hotspots:
                    continue
                t_lat, t_lon = target["latitude"], target["longitude"]
                end_node = self._get_nearest_node(t_lat, t_lon)
                try:
                    path = nx.astar_path(self.graph, start_node, end_node, heuristic=astar_heuristic, weight="weight")
                    # Calculate actual path distance
                    dist = sum(haversine_distance(self.graph.nodes[path[k]]["lat"], self.graph.nodes[path[k]]["lon"],
                                                  self.graph.nodes[path[k+1]]["lat"], self.graph.nodes[path[k+1]]["lon"]) 
                               for k in range(len(path)-1))
                    t_ij_map[j] = {"dist": dist, "path": path}
                    if dist > max_t:
                        max_t = dist
                except nx.NetworkXNoPath:
                    pass
                    
            if not t_ij_map:
                continue

            for j, data in t_ij_map.items():
                t_norm = data["dist"] / max_t
                p_norm = hotspots[j]["p_norm"]
                
                # Objective Function
                score = lambda_param * p_norm - (1 - lambda_param) * t_norm
                
                if score > best_score:
                    best_score = score
                    best_hotspot = j
                    best_path_coords = [[self.graph.nodes[n]["lat"], self.graph.nodes[n]["lon"]] for n in data["path"]]
                    
            if best_hotspot is not None:
                assigned_hotspots.add(best_hotspot)
                routes.append({
                    "hotspot_rank": hotspots[best_hotspot].get("rank", best_hotspot + 1),
                    "hotspot_area": hotspots[best_hotspot].get("area", "Unknown Area"),
                    "station": station,
                    "path_coordinates": best_path_coords,
                    "objective_score": best_score,
                    "priority_score": hotspots[best_hotspot]["priority_score"]
                })

        return {
            "stations": BENGALURU_STATIONS,
            "routes": routes
        }
