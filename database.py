import sqlite3
from datetime import datetime

DB_NAME = "mindmate.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS thought_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            situation TEXT,
            automatic_thought TEXT,
            emotion TEXT,
            distortion TEXT,
            evidence_for TEXT,
            evidence_against TEXT,
            alternative_thought TEXT,
            clinical_notes TEXT,
            intensity_before INTEGER DEFAULT 7,
            intensity_after INTEGER DEFAULT 4
        )
    ''')
    for col_def in [
        "ALTER TABLE thought_records ADD COLUMN clinical_notes TEXT",
        "ALTER TABLE thought_records ADD COLUMN intensity_before INTEGER DEFAULT 7",
        "ALTER TABLE thought_records ADD COLUMN intensity_after INTEGER DEFAULT 4"
    ]:
        try:
            c.execute(col_def)
        except sqlite3.OperationalError:
            pass
    conn.commit()
    conn.close()

def add_record(situation, automatic_thought, emotion, distortion, evidence_for, evidence_against, alternative_thought, clinical_notes="", intensity_before=7, intensity_after=4):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    c.execute('''
        INSERT INTO thought_records 
        (created_at, situation, automatic_thought, emotion, distortion, evidence_for, evidence_against, alternative_thought, clinical_notes, intensity_before, intensity_after)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (created_at, situation, automatic_thought, emotion, distortion, evidence_for, evidence_against, alternative_thought, clinical_notes, intensity_before, intensity_after))
    conn.commit()
    conn.close()

def get_all_records():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT * FROM thought_records ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return rows

def delete_record(record_id):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("DELETE FROM thought_records WHERE id = ?", (record_id,))
    conn.commit()
    conn.close()