import json
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
import joblib

from ml.config import PROJECT_ROOT, FEATURE_COLUMNS, TARGET_COLUMN
from ml.preprocessing import preprocess_chicago, apply_artifacts, build_feature_matrix
from ml.spatial import compute_temporal_relative_density, assign_risk_level, detect_hotspots_dbscan, haversine_km
from backend.services.route_service import haversine_distance, calculate_priority_score
import networkx as nx
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

#######################################################################
# TASK 1: FULL-DATASET SPATIAL EVALUATION (NO 20-HOTSPOT LIMIT)
#######################################################################
def run_task1_spatial():
    logger.info("Running Task 1: Full-Dataset Spatial Evaluation...")
    
    chicago_df = preprocess_chicago(compute_density=False)
    chicago_df["historical_crime_density_7d"] = compute_temporal_relative_density(chicago_df, direction="past", window_days=7)
    chicago_df["historical_crime_density_14d"] = compute_temporal_relative_density(chicago_df, direction="past", window_days=14)
    chicago_df["historical_crime_density"] = compute_temporal_relative_density(chicago_df, direction="past")
    chicago_df["future_crime_density"] = compute_temporal_relative_density(chicago_df, direction="future")
    chicago_df = chicago_df[chicago_df["timestamp"] <= chicago_df["timestamp"].max() - pd.Timedelta(days=30)].copy()
    
    artifacts = joblib.load(PROJECT_ROOT / "models" / "preprocessing_artifacts.joblib")
    chicago_df = apply_artifacts(chicago_df, artifacts)
    chicago_df["historical_risk_level"] = assign_risk_level(chicago_df["historical_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    chicago_df[TARGET_COLUMN] = assign_risk_level(chicago_df["future_crime_density"].to_numpy(), artifacts.risk_quantile_thresholds)
    chicago_df = chicago_df.sort_values("timestamp").reset_index(drop=True)
    
    X = build_feature_matrix(chicago_df, FEATURE_COLUMNS)
    y = chicago_df[TARGET_COLUMN].to_numpy()
    
    tscv = TimeSeriesSplit(n_splits=5)
    model = joblib.load(PROJECT_ROOT / "models" / "xgboost_model.joblib")
    
    fold_results = []
    all_errors = []
    
    for i, (train_index, test_index) in enumerate(tscv.split(X)):
        # We only predict on the test set to avoid temporal leakage!
        test_df = chicago_df.iloc[test_index].copy()
        
        # True hotspots based on future density in the test set
        true_high_risk = test_df[test_df[TARGET_COLUMN] >= 2].copy()
        true_hotspots = detect_hotspots_dbscan(true_high_risk, city=f"test_true_{i}", min_samples=20)
        
        # Predicted hotspots
        X_test = X[test_index]
        preds = model.predict(X_test)
        pred_high_risk = test_df[preds >= 2].copy()
        pred_hotspots = detect_hotspots_dbscan(pred_high_risk, city=f"test_pred_{i}", min_samples=20)
        
        if len(true_hotspots) == 0 or len(pred_hotspots) == 0:
            continue
            
        fold_errors = []
        matches_2km = 0
        
        for _, p_row in pred_hotspots.iterrows():
            dists = haversine_km(
                np.full(len(true_hotspots), p_row["latitude"]),
                np.full(len(true_hotspots), p_row["longitude"]),
                true_hotspots["latitude"].to_numpy(),
                true_hotspots["longitude"].to_numpy()
            )
            min_dist = np.min(dists)
            fold_errors.append(min_dist)
            if min_dist <= 2.0:
                matches_2km += 1
                
        all_errors.extend(fold_errors)
        
        fold_results.append({
            "fold": i + 1,
            "N_evaluated": len(pred_hotspots),
            "mean_error_km": float(np.mean(fold_errors)),
            "median_error_km": float(np.median(fold_errors)),
            "std_error_km": float(np.std(fold_errors)),
            "captured_2km": matches_2km,
            "capture_rate_percent": float(matches_2km / len(pred_hotspots) * 100)
        })
        
    overall = {
        "N_evaluated": len(all_errors),
        "mean_error_km": float(np.mean(all_errors)),
        "median_error_km": float(np.median(all_errors)),
        "std_error_km": float(np.std(all_errors)),
        "captured_2km": sum(f["captured_2km"] for f in fold_results),
        "capture_rate_percent": float(sum(f["captured_2km"] for f in fold_results) / len(all_errors) * 100) if all_errors else 0.0
    }
    
    res = {"overall": overall, "folds": fold_results}
    with open(PROJECT_ROOT / "reports" / "spatial_full_dataset_metrics.json", "w") as f:
        json.dump(res, f, indent=2)
    return res


#######################################################################
# TASKS 2 & 3 ROUTE SERVICE MOCK
#######################################################################
CHICAGO_STATIONS = [
    {"id": "North", "latitude": 41.95, "longitude": -87.68},
    {"id": "Central", "latitude": 41.83, "longitude": -87.65},
    {"id": "South", "latitude": 41.72, "longitude": -87.62}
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

        # 3 patrol units per station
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
                        best_path_coords = [[self.graph.nodes[n]["lat"], self.graph.nodes[n]["lon"]] for n in data["path"]]
                        
                if best_hotspot is not None:
                    assigned_hotspots.add(best_hotspot)
                    routes.append({
                        "priority_score": hotspots[best_hotspot]["priority_score"],
                        "path_coordinates": best_path_coords
                    })
        return {"routes": routes}


#######################################################################
# TASK 2: PRIORITY-WEIGHT ABLATION
#######################################################################
def run_task2_ablation(route_service, hotspots):
    logger.info("Running Task 2: Priority-Weight Ablation...")
    configs = [
        {"name": "A_Current", "alpha": 0.5, "beta": 0.3, "gamma": 0.2},
        {"name": "B_Balanced_RB", "alpha": 0.4, "beta": 0.4, "gamma": 0.2},
        {"name": "C_Risk_Heavy", "alpha": 0.6, "beta": 0.2, "gamma": 0.2}
    ]
    
    results = {}
    for c in configs:
        res = route_service.calculate_patrol_route(hotspots, lambda_param=0.9, alpha=c["alpha"], beta=c["beta"], gamma=c["gamma"])
        dist = sum(sum(haversine_distance(p[i][0], p[i][1], p[i+1][0], p[i+1][1]) for i in range(len(p)-1)) for r in res["routes"] for p in [r["path_coordinates"]])
        priority = sum(r["priority_score"] for r in res["routes"])
        results[c["name"]] = {
            "alpha": c["alpha"], "beta": c["beta"], "gamma": c["gamma"],
            "routed_distance_km": dist,
            "aggregate_priority": priority,
            "coverage_count": len(res["routes"])
        }
    
    with open(PROJECT_ROOT / "reports" / "ablation_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


#######################################################################
# TASK 3: DETERMINISTIC GREEDY BASELINE vs PRIORITY
#######################################################################
def run_task3_greedy(route_service, hotspots):
    logger.info("Running Task 3: Deterministic Greedy Baseline...")
    # Baseline: strictly shortest path, completely ignores priority (lambda = 0.0)
    baseline_res = route_service.calculate_patrol_route(hotspots, lambda_param=0.0, alpha=0.5, beta=0.3, gamma=0.2)
    baseline_dist = sum(sum(haversine_distance(p[i][0], p[i][1], p[i+1][0], p[i+1][1]) for i in range(len(p)-1)) for r in baseline_res["routes"] for p in [r["path_coordinates"]])
    baseline_priority = sum(r["priority_score"] for r in baseline_res["routes"])
    
    # Priority: heavily favors priority (lambda = 0.9)
    opt_res = route_service.calculate_patrol_route(hotspots, lambda_param=0.9, alpha=0.5, beta=0.3, gamma=0.2)
    opt_dist = sum(sum(haversine_distance(p[i][0], p[i][1], p[i+1][0], p[i+1][1]) for i in range(len(p)-1)) for r in opt_res["routes"] for p in [r["path_coordinates"]])
    opt_priority = sum(r["priority_score"] for r in opt_res["routes"])
    
    results = {
        "Greedy_Baseline": {
            "routed_distance_km": float(baseline_dist),
            "aggregate_priority": float(baseline_priority),
            "coverage_count": len(baseline_res["routes"])
        },
        "Priority_Strategy": {
            "routed_distance_km": float(opt_dist),
            "aggregate_priority": float(opt_priority),
            "coverage_count": len(opt_res["routes"])
        }
    }
    
    with open(PROJECT_ROOT / "reports" / "greedy_vs_priority_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    return results

if __name__ == "__main__":
    run_task1_spatial()
    
    hotspots_df = pd.read_csv(PROJECT_ROOT / "data" / "hotspots" / "chicago_hotspots.csv")
    hotspots = hotspots_df.head(40).to_dict(orient="records")
    route_service = ChicagoRouteService()
    
    run_task2_ablation(route_service, hotspots)
    run_task3_greedy(route_service, hotspots)
    
    logger.info("All evaluations complete.")
