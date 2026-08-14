import sqlite3
import datetime
import json
import os
from .config import DB_PATH

class Database:
    def __init__(self):
        self.conn = None
        self.cursor = None
        self.connect()
        self.create_tables()

    def connect(self):
        """Establish connection to SQLite database."""
        try:
            self.conn = sqlite3.connect(DB_PATH, check_same_thread=False)
            self.cursor = self.conn.cursor()
            print(f"Connected to database at {DB_PATH}")
        except sqlite3.Error as e:
            print(f"Database connection error: {e}")

    def create_tables(self):
        """Create users and attendance tables if they don't exist."""
        try:
            # Users table: stores name and face embedding (as JSON string)
            self.cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    embedding TEXT NOT NULL, 
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Attendance table: stores logs and recognition confidence (distance)
            self.cursor.execute('''
                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    distance REAL,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            # Migration: Ensure distance column exists (for existing dbs)
            self.cursor.execute("PRAGMA table_info(attendance)")
            columns = [info[1] for info in self.cursor.fetchall()]
            if 'distance' not in columns:
                print("Migrating database: Adding 'distance' column to attendance table...")
                self.cursor.execute('ALTER TABLE attendance ADD COLUMN distance REAL')
            
            self.conn.commit()
        except sqlite3.Error as e:
            print(f"Error creating tables: {e}")

    def add_user(self, name, embedding):
        """Register a new user with their face embedding."""
        try:
            # Convert numpy array to list for JSON serialization
            embedding_json = json.dumps(embedding.tolist())
            self.cursor.execute('INSERT INTO users (name, embedding) VALUES (?, ?)', (name, embedding_json))
            self.conn.commit()
            print(f"User {name} added successfully.")
            return self.cursor.lastrowid
        except sqlite3.Error as e:
            print(f"Error adding user: {e}")
            return None

    def get_all_users(self):
        """Retrieve all users and their embeddings."""
        try:
            self.cursor.execute('SELECT id, name, embedding FROM users')
            rows = self.cursor.fetchall()
            users = []
            for row in rows:
                users.append({
                    'id': row[0],
                    'name': row[1],
                    'embedding': json.loads(row[2]) # Convert back to list
                })
            return users
        except sqlite3.Error as e:
            print(f"Error fetching users: {e}")
            return []

    def log_attendance(self, user_id, distance):
        """Log attendance with confidence score. returns True if logged, False if recently logged."""
        # Simple debounce logic: check if user logged in the last minute
        try:
             # Check last log for this user
            self.cursor.execute('''
                SELECT timestamp FROM attendance 
                WHERE user_id = ? 
                ORDER BY timestamp DESC LIMIT 1
            ''', (user_id,))
            last_log = self.cursor.fetchone()
            
            should_log = True
            if last_log:
                last_time_str = last_log[0]
                try:
                    # Parse timestamp
                    last_time = datetime.datetime.strptime(last_time_str, "%Y-%m-%d %H:%M:%S")
                    
                    # Check if date matches today
                    if last_time.date() == datetime.datetime.now().date():
                        should_log = False
                        # Optional: Print verbose only if needed, OR just return False silently to avoid spam
                        # print(f"User {user_id} already logged today.") 
                except ValueError:
                    pass 

            if should_log:
                self.cursor.execute('INSERT INTO attendance (user_id, distance) VALUES (?, ?)', (user_id, distance))
                self.conn.commit()
                print(f"Attendance logged for user_id {user_id} (Dist: {distance:.4f})")
                return True
            return False

        except sqlite3.Error as e:
            print(f"Error logging attendance: {e}")
            return False

    def close(self):
        if self.conn:
            self.conn.close()
