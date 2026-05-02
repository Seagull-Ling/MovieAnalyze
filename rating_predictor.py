import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import jieba
from database import get_all_movies, DB_PATH

DATA_DIR = "data"
MODEL_PATH = os.path.join(DATA_DIR, "rating_model.pkl")
VECTORIZER_PATH = os.path.join(DATA_DIR, "tfidf_vectorizer.pkl")
SCALER_PATH = os.path.join(DATA_DIR, "scaler.pkl")
REGION_ENCODER_PATH = os.path.join(DATA_DIR, "region_encoder.pkl")


def preprocess_text(text):
    if not text or pd.isna(text):
        return ""
    words = jieba.lcut(str(text))
    return " ".join(words)


def train_model():
    movies = get_all_movies()
    
    if not movies or len(movies) < 5:
        return None, "电影数据不足，无法训练模型"
    
    df = pd.DataFrame(movies)
    
    df['text_processed'] = df['summary'].apply(preprocess_text)
    
    tfidf = TfidfVectorizer(max_features=100, stop_words='english')
    text_features = tfidf.fit_transform(df['text_processed']).toarray()
    
    region_encoder = LabelEncoder()
    df['region_encoded'] = region_encoder.fit_transform(df['region'].fillna('未知'))
    
    numerical_features = df[['year', 'num_of_ratings', 'region_encoded']].values
    
    scaler = StandardScaler()
    numerical_scaled = scaler.fit_transform(numerical_features)
    
    X = np.hstack([numerical_scaled, text_features])
    y = df['score'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    
    os.makedirs(DATA_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(tfidf, VECTORIZER_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(region_encoder, REGION_ENCODER_PATH)
    
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    return model, f"模型训练完成！训练集R²: {train_score:.4f}, 测试集R²: {test_score:.4f}"


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None, None, None, "模型不存在，请先训练模型"
    
    try:
        model = joblib.load(MODEL_PATH)
        tfidf = joblib.load(VECTORIZER_PATH)
        scaler = joblib.load(SCALER_PATH)
        region_encoder = joblib.load(REGION_ENCODER_PATH)
        return model, tfidf, scaler, region_encoder, None
    except Exception as e:
        return None, None, None, None, f"加载模型失败: {str(e)}"


def predict_rating(year, region, num_of_ratings, summary):
    model, tfidf, scaler, region_encoder, error = load_model()
    
    if error:
        return None, error
    
    try:
        text_processed = preprocess_text(summary)
        text_features = tfidf.transform([text_processed]).toarray()
        
        if region in region_encoder.classes_:
            region_encoded = region_encoder.transform([region])[0]
        else:
            region_encoded = 0
        
        numerical_features = np.array([[year, num_of_ratings, region_encoded]])
        numerical_scaled = scaler.transform(numerical_features)
        
        X = np.hstack([numerical_scaled, text_features])
        prediction = model.predict(X)[0]
        
        prediction = max(0.0, min(10.0, prediction))
        
        return round(prediction, 1), None
    except Exception as e:
        return None, f"预测失败: {str(e)}"


def predict_by_movie(movie_id):
    from database import get_movie_by_id
    
    movie = get_movie_by_id(movie_id)
    if not movie:
        return None, "电影不存在"
    
    return predict_rating(
        year=movie['year'],
        region=movie['region'],
        num_of_ratings=movie['num_of_ratings'],
        summary=movie['summary']
    )
