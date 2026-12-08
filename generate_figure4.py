import matplotlib.pyplot as plt

def set_ieee_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
    })

def main():
    # Final IEEE paper values
    baseline_dist = 56.20
    optimized_dist = 109.01
    baseline_prio = 245.0
    optimized_prio = 360.0
    
    set_ieee_style()
    fig, ax1 = plt.subplots(figsize=(7, 6))
    
    bar_width = 0.35
    x = [0, 1]
    
    dist_color = '#1f77b4'
    prio_color = '#d62728'
    
    ax1.set_ylabel('Total Patrol Distance (km)', color=dist_color, fontweight='bold')
    bars1 = ax1.bar([i - bar_width/2 for i in x], [baseline_dist, optimized_dist], 
                    width=bar_width, color=dist_color, alpha=0.8, label='Distance (km)')
    ax1.tick_params(axis='y', labelcolor=dist_color)
    ax1.set_ylim(0, 145)
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Aggregate Priority Serviced', color=prio_color, fontweight='bold')
    bars2 = ax2.bar([i + bar_width/2 for i in x], [baseline_prio, optimized_prio], 
                    width=bar_width, color=prio_color, alpha=0.8, label='Priority')
    ax2.tick_params(axis='y', labelcolor=prio_color)
    ax2.set_ylim(0, 460)
    ax2.spines['top'].set_visible(False)
    
    # Add values on top of bars
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + 2.5, f'{yval:.1f}', ha='center', va='bottom', color=dist_color, fontsize=11, fontweight='bold')
        
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + 6.0, f'{yval:.1f}', ha='center', va='bottom', color=prio_color, fontsize=11, fontweight='bold')
    
    plt.xticks(x, ['Greedy Baseline\n(Distance Only)', 'DST-CPRO\n(Distance + Priority)'])
    
    # Legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', frameon=True, edgecolor='black')
    
    plt.title("Fig. 4. Patrol Objective Trade-off: Distance vs. Priority", pad=20)
    plt.tight_layout()
    plt.savefig("ieee_figures_final/figure4_clean.png", dpi=300, bbox_inches='tight')
    plt.savefig("reports/figures/patrol_improvement.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Fig. 4 successfully updated with Priority = 360.0 and Distance = 109.01 km")

if __name__ == "__main__":
    main()
