import sqlite3
import os
import hashlib
from datetime import datetime

DATA_DIR = "data"
DB_PATH = os.path.join(DATA_DIR, "movies.db")
CSV_PATH = os.path.join(DATA_DIR, "MoviesData.csv")


def init_database():
    os.makedirs(DATA_DIR, exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS movies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            year INTEGER,
            region TEXT,
            score REAL,
            num_of_ratings INTEGER,
            summary TEXT
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT DEFAULT 'user',
            nickname TEXT,
            email TEXT,
            avatar TEXT,
            created_at TEXT,
            last_login TEXT
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS favorites (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            movie_id INTEGER,
            created_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (movie_id) REFERENCES movies (id),
            UNIQUE(user_id, movie_id)
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS ratings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            movie_id INTEGER,
            rating REAL,
            comment TEXT,
            created_at TEXT,
            updated_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (movie_id) REFERENCES movies (id),
            UNIQUE(user_id, movie_id)
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS view_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            movie_id INTEGER,
            viewed_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (movie_id) REFERENCES movies (id)
        )
    ''')
    
    conn.commit()
    conn.close()


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def import_movies_from_csv():
    if not os.path.exists(CSV_PATH):
        return False
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('SELECT COUNT(*) FROM movies')
    if cursor.fetchone()[0] > 0:
        conn.close()
        return True
    
    with open(CSV_PATH, 'r', encoding='UTF-8') as f:
        lines = f.readlines()
    
    for line in lines[1:]:
        parts = line.strip().split(',')
        if len(parts) >= 6:
            try:
                cursor.execute('''
                    INSERT INTO movies (title, year, region, score, num_of_ratings, summary)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (
                    parts[0],
                    int(parts[1]),
                    parts[2],
                    float(parts[3]),
                    int(parts[4]),
                    parts[5]
                ))
            except:
                continue
    
    conn.commit()
    conn.close()
    return True


def create_user(username, password, role='user', nickname=None, email=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    try:
        password_hash = hash_password(password)
        created_at = datetime.now().isoformat()
        cursor.execute('''
            INSERT INTO users (username, password_hash, role, nickname, email, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (username, password_hash, role, nickname or username, email, created_at))
        conn.commit()
        user_id = cursor.lastrowid
        conn.close()
        return user_id
    except sqlite3.IntegrityError:
        conn.close()
        return None


def verify_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    password_hash = hash_password(password)
    cursor.execute('''
        SELECT id, username, role, nickname, email, avatar, created_at 
        FROM users WHERE username = ? AND password_hash = ?
    ''', (username, password_hash))
    
    user = cursor.fetchone()
    if user:
        cursor.execute('''
            UPDATE users SET last_login = ? WHERE id = ?
        ''', (datetime.now().isoformat(), user[0]))
        conn.commit()
    
    conn.close()
    
    if user:
        return {
            'id': user[0],
            'username': user[1],
            'role': user[2],
            'nickname': user[3],
            'email': user[4],
            'avatar': user[5],
            'created_at': user[6]
        }
    return None


def update_user_profile(user_id, nickname=None, email=None, avatar=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    updates = []
    values = []
    
    if nickname is not None:
        updates.append('nickname = ?')
        values.append(nickname)
    if email is not None:
        updates.append('email = ?')
        values.append(email)
    if avatar is not None:
        updates.append('avatar = ?')
        values.append(avatar)
    
    if updates:
        values.append(user_id)
        cursor.execute(f'''
            UPDATE users SET {', '.join(updates)} WHERE id = ?
        ''', values)
        conn.commit()
    
    conn.close()
    return True


def get_user_by_id(user_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id, username, role, nickname, email, avatar, created_at, last_login
        FROM users WHERE id = ?
    ''', (user_id,))
    
    user = cursor.fetchone()
    conn.close()
    
    if user:
        return {
            'id': user[0],
            'username': user[1],
            'role': user[2],
            'nickname': user[3],
            'email': user[4],
            'avatar': user[5],
            'created_at': user[6],
            'last_login': user[7]
        }
    return None


def get_all_users():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id, username, role, nickname, email, created_at, last_login
        FROM users ORDER BY id
    ''')
    
    users = cursor.fetchall()
    conn.close()
    
    return [{
        'id': u[0],
        'username': u[1],
        'role': u[2],
        'nickname': u[3],
        'email': u[4],
        'created_at': u[5],
        'last_login': u[6]
    } for u in users]


def delete_user(user_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('DELETE FROM favorites WHERE user_id = ?', (user_id,))
    cursor.execute('DELETE FROM ratings WHERE user_id = ?', (user_id,))
    cursor.execute('DELETE FROM view_history WHERE user_id = ?', (user_id,))
    cursor.execute('DELETE FROM users WHERE id = ?', (user_id,))
    
    conn.commit()
    conn.close()
    return True


def get_all_movies():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id, title, year, region, score, num_of_ratings, summary
        FROM movies ORDER BY id
    ''')
    
    movies = cursor.fetchall()
    conn.close()
    
    return [{
        'id': m[0],
        'title': m[1],
        'year': m[2],
        'region': m[3],
        'score': m[4],
        'num_of_ratings': m[5],
        'summary': m[6]
    } for m in movies]


def get_movie_by_id(movie_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id, title, year, region, score, num_of_ratings, summary
        FROM movies WHERE id = ?
    ''', (movie_id,))
    
    movie = cursor.fetchone()
    conn.close()
    
    if movie:
        return {
            'id': movie[0],
            'title': movie[1],
            'year': movie[2],
            'region': movie[3],
            'score': movie[4],
            'num_of_ratings': movie[5],
            'summary': movie[6]
        }
    return None


def add_movie(title, year, region, score, num_of_ratings, summary):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO movies (title, year, region, score, num_of_ratings, summary)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (title, year, region, score, num_of_ratings, summary))
    
    conn.commit()
    movie_id = cursor.lastrowid
    conn.close()
    return movie_id


def update_movie(movie_id, title=None, year=None, region=None, score=None, num_of_ratings=None, summary=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    updates = []
    values = []
    
    if title is not None:
        updates.append('title = ?')
        values.append(title)
    if year is not None:
        updates.append('year = ?')
        values.append(year)
    if region is not None:
        updates.append('region = ?')
        values.append(region)
    if score is not None:
        updates.append('score = ?')
        values.append(score)
    if num_of_ratings is not None:
        updates.append('num_of_ratings = ?')
        values.append(num_of_ratings)
    if summary is not None:
        updates.append('summary = ?')
        values.append(summary)
    
    if updates:
        values.append(movie_id)
        cursor.execute(f'''
            UPDATE movies SET {', '.join(updates)} WHERE id = ?
        ''', values)
        conn.commit()
    
    conn.close()
    return True


def delete_movie(movie_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('DELETE FROM favorites WHERE movie_id = ?', (movie_id,))
    cursor.execute('DELETE FROM ratings WHERE movie_id = ?', (movie_id,))
    cursor.execute('DELETE FROM view_history WHERE movie_id = ?', (movie_id,))
    cursor.execute('DELETE FROM movies WHERE id = ?', (movie_id,))
    
    conn.commit()
    conn.close()
    return True


def add_to_favorites(user_id, movie_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            INSERT INTO favorites (user_id, movie_id, created_at)
            VALUES (?, ?, ?)
        ''', (user_id, movie_id, datetime.now().isoformat()))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False


def remove_from_favorites(user_id, movie_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        DELETE FROM favorites WHERE user_id = ? AND movie_id = ?
    ''', (user_id, movie_id))
    
    conn.commit()
    conn.close()
    return True


def is_favorite(user_id, movie_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id FROM favorites WHERE user_id = ? AND movie_id = ?
    ''', (user_id, movie_id))
    
    result = cursor.fetchone()
    conn.close()
    return result is not None


def get_user_favorites(user_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT m.id, m.title, m.year, m.region, m.score, m.num_of_ratings, m.summary, f.created_at
        FROM favorites f
        JOIN movies m ON f.movie_id = m.id
        WHERE f.user_id = ?
        ORDER BY f.created_at DESC
    ''', (user_id,))
    
    favorites = cursor.fetchall()
    conn.close()
    
    return [{
        'id': f[0],
        'title': f[1],
        'year': f[2],
        'region': f[3],
        'score': f[4],
        'num_of_ratings': f[5],
        'summary': f[6],
        'favorited_at': f[7]
    } for f in favorites]


def add_or_update_rating(user_id, movie_id, rating, comment=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    now = datetime.now().isoformat()
    
    cursor.execute('''
        SELECT id FROM ratings WHERE user_id = ? AND movie_id = ?
    ''', (user_id, movie_id))
    
    existing = cursor.fetchone()
    
    if existing:
        cursor.execute('''
            UPDATE ratings SET rating = ?, comment = ?, updated_at = ?
            WHERE user_id = ? AND movie_id = ?
        ''', (rating, comment, now, user_id, movie_id))
    else:
        cursor.execute('''
            INSERT INTO ratings (user_id, movie_id, rating, comment, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (user_id, movie_id, rating, comment, now, now))
    
    conn.commit()
    conn.close()
    return True


def get_user_rating(user_id, movie_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT rating, comment, created_at, updated_at
        FROM ratings WHERE user_id = ? AND movie_id = ?
    ''', (user_id, movie_id))
    
    result = cursor.fetchone()
    conn.close()
    
    if result:
        return {
            'rating': result[0],
            'comment': result[1],
            'created_at': result[2],
            'updated_at': result[3]
        }
    return None


def get_movie_ratings(movie_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT r.id, r.user_id, u.username, u.nickname, r.rating, r.comment, r.created_at
        FROM ratings r
        JOIN users u ON r.user_id = u.id
        WHERE r.movie_id = ?
        ORDER BY r.created_at DESC
    ''', (movie_id,))
    
    ratings = cursor.fetchall()
    conn.close()
    
    return [{
        'id': r[0],
        'user_id': r[1],
        'username': r[2],
        'nickname': r[3],
        'rating': r[4],
        'comment': r[5],
        'created_at': r[6]
    } for r in ratings]


def get_user_ratings(user_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT m.id, m.title, m.year, m.region, r.rating, r.comment, r.created_at
        FROM ratings r
        JOIN movies m ON r.movie_id = m.id
        WHERE r.user_id = ?
        ORDER BY r.created_at DESC
    ''', (user_id,))
    
    ratings = cursor.fetchall()
    conn.close()
    
    return [{
        'movie_id': r[0],
        'title': r[1],
        'year': r[2],
        'region': r[3],
        'rating': r[4],
        'comment': r[5],
        'rated_at': r[6]
    } for r in ratings]


def add_view_history(user_id, movie_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO view_history (user_id, movie_id, viewed_at)
        VALUES (?, ?, ?)
    ''', (user_id, movie_id, datetime.now().isoformat()))
    
    conn.commit()
    conn.close()
    return True


def get_user_view_history(user_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT DISTINCT m.id, m.title, m.year, m.region, m.score, m.num_of_ratings, m.summary, v.viewed_at
        FROM view_history v
        JOIN movies m ON v.movie_id = m.id
        WHERE v.user_id = ?
        ORDER BY v.viewed_at DESC
    ''', (user_id,))
    
    history = cursor.fetchall()
    conn.close()
    
    return [{
        'id': h[0],
        'title': h[1],
        'year': h[2],
        'region': h[3],
        'score': h[4],
        'num_of_ratings': h[5],
        'summary': h[6],
        'viewed_at': h[7]
    } for h in history]


def get_user_comments(user_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT m.id, m.title, m.year, m.region, r.rating, r.comment, r.created_at
        FROM ratings r
        JOIN movies m ON r.movie_id = m.id
        WHERE r.user_id = ? AND r.comment IS NOT NULL AND r.comment != ''
        ORDER BY r.created_at DESC
    ''', (user_id,))
    
    comments = cursor.fetchall()
    conn.close()
    
    return [{
        'movie_id': c[0],
        'title': c[1],
        'year': c[2],
        'region': c[3],
        'rating': c[4],
        'comment': c[5],
        'commented_at': c[6]
    } for c in comments]


def init_admin_user():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('SELECT id FROM users WHERE username = ?', ('admin',))
    if not cursor.fetchone():
        password_hash = hash_password('admin123')
        cursor.execute('''
            INSERT INTO users (username, password_hash, role, nickname, email, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', ('admin', password_hash, 'admin', '系统管理员', 'admin@example.com', datetime.now().isoformat()))
        conn.commit()
    
    conn.close()
