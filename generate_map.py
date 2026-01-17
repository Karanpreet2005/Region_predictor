#!/usr/bin/env python3
"""
Simple script to generate world map from list of names.
Usage: python generate_map.py "Name1, Name2, Name3, ..."
"""
import sys
import pandas as pd
from ollama_predictor import predict_with_ollama
from visualize_map import WorldMapVisualizer


def main():
    if len(sys.argv) < 2:
        print("Usage: python generate_map.py \"Name1, Name2, Name3, ...\"")
        print("\nOr provide names via stdin (one per line)")
        
        # Read from stdin
        names_input = sys.stdin.read().strip()
        if not names_input:
            sys.exit(1)
    else:
        # Get from command line argument
        names_input = sys.argv[1]
    
    # Parse names (split by comma or newline)
    if ',' in names_input:
        names_list = [name.strip() for name in names_input.split(',') if name.strip()]
    else:
        names_list = [name.strip() for name in names_input.split('\n') if name.strip()]
    
    if not names_list:
        print("Error: No names provided")
        sys.exit(1)
    
    print(f"\n{'='*70}")
    print(f"  Processing {len(names_list)} names...")
    print(f"{'='*70}\n")
    
    # Predict regions using local Ollama LLM
    print("[1/2] Predicting geographical origins using local AI...")
    predictions_final = predict_with_ollama(names_list)
    
    # Show summary
    summary = predictions_final.groupby('detailed_region').agg({
        'last_name': 'count',
        'confidence': 'mean'
    }).rename(columns={'last_name': 'count'}).reset_index().sort_values('count', ascending=False)
    print("\n📊 Regional Distribution:")
    print("-" * 70)
    for _, row in summary.iterrows():
        percentage = row['count']/len(predictions_final)*100
        bar_length = int(percentage / 2)
        bar = '█' * bar_length
        print(f"  {row['detailed_region']:<25} {bar:<50} {row['count']:>3} ({percentage:>5.1f}%)")
    
    # Create visualization
    print(f"\n[2/2] Creating world map visualization...")
    visualizer = WorldMapVisualizer(predictions_final)
    visualizer.create_bubble_map('world_map.html')
    
    print(f"\n{'='*70}")
    print(f"  ✅ Done! Open world_map.html to view the map")
    print(f"{'='*70}\n")
    
    # Auto-open the map
    import subprocess
    subprocess.run(['open', 'world_map.html'], check=False)


if __name__ == "__main__":
    main()
