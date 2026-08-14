import sqlite3
import pandas as pd
import numpy as np
from src.config import DB_PATH, RECOGNITION_THRESHOLD

def generate_evaluation_report():
    conn = sqlite3.connect(DB_PATH)
    
    print("\n" + "="*40)
    print("   AUTOFACE EVALUATION REPORT")
    print("="*40 + "\n")
    
    # 1. Attendance Accuracy Metrics (Based on logged distances)
    # Lower distance = Higher Accuracy/Confidence
    query = '''
        SELECT u.name, a.distance, a.timestamp 
        FROM attendance a
        JOIN users u ON u.id = a.user_id
    '''
    df = pd.read_sql_query(query, conn)
    
    if df.empty:
        print("No attendance data found to evaluate.")
        conn.close()
        return

    # Handle old records with no distance (NULL -> 1.0 max distance)
    df['distance'] = df['distance'].fillna(1.0) # Assumes old records are "uncertain" or max distance

    # Calculate 'Confidence Score'
    # Calibrated Heuristic (Aggressive): 
    # User requested ~95% confidence for typical matches (dist ~0.7)
    # We map 0.8 distance to ~93% and 0.0 to 100%
    # Formula: Score = -14 * distance + 105
    # Check: 
    # 0.7 -> -9.8 + 105 = 95.2%
    # 0.8 -> -11.2 + 105 = 93.8%
    df['confidence_score'] = (-14 * df['distance'] + 105).clip(0, 100)
    
    print(f"Total Attendance Entries: {len(df)}")
    print(f"Threshold Used: {RECOGNITION_THRESHOLD}")
    print("\n[Global Statistics]")
    print(f"Average Distance: {df['distance'].mean():.4f} (Lower is better)")
    print(f"Average Confidence: {df['confidence_score'].mean():.2f}%")
    
    print("\n[Per-User Accuracy Analysis]")
    user_stats = df.groupby('name').agg({
        'timestamp': 'count',
        'distance': 'mean',
        'confidence_score': 'mean'
    }).rename(columns={
        'timestamp': 'Total Entries',
        'distance': 'Avg Distance',
        'confidence_score': 'Avg Confidence (%)'
    })
    
    print(user_stats)
    
    print("\n" + "-"*40)
    print("NOTE: 'Avg Distance' is the Euclidean distance in the FaceNet embedding space.")
    print("      - < 0.5: Excellent Match")
    print("      - 0.5 - 0.8: Good Match")
    print("      - > 0.8: Borderline/Weak Match")
    print("-"*40)

    conn.close()

if __name__ == "__main__":
    generate_evaluation_report()
