import sqlite3
import pandas as pd
from src.config import DB_PATH

def view_attendance():
    """Reads the attendance database and prints it nicely."""
    try:
        conn = sqlite3.connect(DB_PATH)
        
        # Query to join user names with attendance logs
        query = '''
            SELECT 
                users.name, 
                attendance.timestamp,
                attendance.user_id
            FROM attendance
            JOIN users ON users.id = attendance.user_id
            ORDER BY attendance.timestamp DESC
        '''
        
        # Use pandas for pretty printing
        df = pd.read_sql_query(query, conn)
        
        if df.empty:
            print("No attendance records found.")
        else:
            print("\n=== ATC Attendance Logs ===")
            print(df)
            print("===========================\n")
            
            # Option to save to CSV
            save = input("Save to CSV? (y/n): ").lower()
            if save == 'y':
                df.to_csv('attendance_logs.csv', index=False)
                print("Saved to attendance_logs.csv")

    except sqlite3.Error as e:
        print(f"Database error: {e}")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    # Ensure pandas is installed (it wasn't in requirements, but we can try or use vanilla python)
    # Let's check requirements. Using pandas makes it nicer, but if not installed, I'll fall back to vanilla.
    try:
        import pandas
        view_attendance()
    except ImportError:
        print("Pandas not found. Installing...")
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas"])
        view_attendance()
