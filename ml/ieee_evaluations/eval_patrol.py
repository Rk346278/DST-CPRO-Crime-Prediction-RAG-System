import json
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from backend.services.route_service import RouteService, haversine_distance, BENGALURU_STATIONS, calculate_priority_score
from ml.config import PROJECT_ROOT

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def main():
    logger.info("Evaluating Patrol Optimization vs Baseline (With Objective Scoring)")
    
    # Load Bengaluru hotspots
    hotspots_df = pd.read_csv(PROJECT_ROOT / "data" / "hotspots" / "bangalore_hotspots.csv")
    hotspots = hotspots_df.head(20).to_dict(orient="records") # test top 20
    
    route_service = RouteService.create()
    
    # We assign exactly len(BENGALURU_STATIONS) patrols.
    results = route_service.calculate_patrol_route(hotspots, lambda_param=0.7)
    
    optimized_distance = 0
    optimized_priority = 0
    
    for r in results["routes"]:
        path = r["path_coordinates"]
        d = sum(haversine_distance(path[i][0], path[i][1], path[i+1][0], path[i+1][1]) for i in range(len(path)-1))
        optimized_distance += d
        optimized_priority += r["priority_score"]
        
    # Baseline: Nearest Station purely by distance (lambda = 0.0) - effectively greedy distance minimizing without caring about priority
    baseline_results = route_service.calculate_patrol_route(hotspots, lambda_param=0.0)
    baseline_distance = 0
    baseline_priority = 0
    
    for r in baseline_results["routes"]:
        path = r["path_coordinates"]
        d = sum(haversine_distance(path[i][0], path[i][1], path[i+1][0], path[i+1][1]) for i in range(len(path)-1))
        baseline_distance += d
        baseline_priority += r["priority_score"]
        
    speed_kmh = 40
    opt_time_mins = (optimized_distance / speed_kmh) * 60
    base_time_mins = (baseline_distance / speed_kmh) * 60
    
    metrics = {
        "optimized_total_distance_km": float(optimized_distance),
        "baseline_total_distance_km": float(baseline_distance),
        "distance_difference_km": float(optimized_distance - baseline_distance),
        "optimized_priority_serviced": float(optimized_priority),
        "baseline_priority_serviced": float(baseline_priority),
        "priority_improvement_percentage": float((optimized_priority - baseline_priority) / baseline_priority * 100) if baseline_priority > 0 else 0.0
    }
    
    with open(PROJECT_ROOT / "reports" / "patrol_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
        
    # Plot
    labels = ['Baseline (Min Distance, lambda=0)', 'Optimized (Balanced, lambda=0.7)']
    distances = [baseline_distance, optimized_distance]
    priorities = [baseline_priority, optimized_priority]
    
    fig, ax1 = plt.subplots(figsize=(8, 6))
    
    color = 'tab:red'
    ax1.set_ylabel('Total Patrol Distance (km)', color=color)
    ax1.bar([l + '\nDist' for l in labels], distances, color=color, alpha=0.7)
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Total Priority Serviced', color=color)
    ax2.bar([l + '\nPriority' for l in labels], priorities, color=color, alpha=0.7)
    ax2.tick_params(axis='y', labelcolor=color)
    
    fig.tight_layout()
    plt.title('Routing Objective: Distance vs Priority (λ trade-off)')
    plt.savefig(PROJECT_ROOT / "reports" / "figures" / "patrol_improvement.png", dpi=300)

if __name__ == "__main__":
    main()
