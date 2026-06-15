# check_db.py
import sqlite3
import os

# Database path
DB_PATH = os.path.join(os.getcwd(), "users.db")

# Connect to DB
conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

print("=== Users Table ===")
c.execute("SELECT * FROM users")
users = c.fetchall()
if users:
    for user in users:
        print(user)
else:
    print("No users found!")

print("\n=== Results Table ===")
c.execute("SELECT * FROM results")
results = c.fetchall()
if results:
    for result in results:
        print(result)
else:
    print("No results found!")

conn.close()
