import os
import re
import jieba
import numpy as np
from collections import Counter
from wordcloud import WordCloud, STOPWORDS
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QComboBox, QLabel, QTextEdit, QPushButton,
    QVBoxLayout, QHBoxLayout, QWidget, QListWidget, QListWidgetItem,
    QTabWidget, QGroupBox, QCheckBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QScrollArea, QFrame, QSplitter
)
from PyQt5.QtGui import QPixmap, QFont
from PyQt5.QtCore import Qt, QSize
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE_PATH = "data/MoviesData.csv"
FONT_PATH = "fonts/SimHei.ttf"

POSITIVE_WORDS = [
    '精彩', '好', '棒', '优秀', '出色', '完美', '感动', '震撼', '经典', '喜欢',
    '爱', '开心', '快乐', '高兴', '满意', '称赞', '赞美', '好评', '推荐',
    '动人', '感人', '温暖', '治愈', '励志', '积极', '正面', '美好', '美妙',
    '精彩绝伦', '扣人心弦', '跌宕起伏', '引人入胜', '回味无穷', '受益匪浅',
    '优秀', '杰出', '卓越', '非凡', '精彩', '出色', '完美', '极佳', '顶级',
    '一流', '上乘', '优质', '精彩', '好看', '耐看', '过瘾', '爽快', '刺激',
    '浪漫', '温馨', '甜蜜', '幸福', '美好', '欢乐', '愉快', '喜悦', '兴奋',
    '激动', '热血', '激昂', '振奋', '鼓舞', '励志', '积极', '向上', '阳光',
    '美丽', '漂亮', '优雅', '优雅', '华丽', '精美', '精致', '细腻', '流畅',
    '自然', '真实', '真诚', '诚恳', '热情', '热烈', '激情', '澎湃', '火爆',
    '酷炫', '帅气', '靓丽', '清新', '脱俗', '高雅', '典雅', '古朴', '怀旧'
]

NEGATIVE_WORDS = [
    '差', '烂', '糟', '坏', '差', '垃圾', '失望', '无聊', '乏味', '枯燥',
    '讨厌', '厌恶', '恶心', '烦人', '讨厌', '可恨', '可恶', '糟糕', '恶劣',
    '低劣', '平庸', '普通', '一般', '失望', '绝望', '悲伤', '痛苦', '难过',
    '伤心', '悲哀', '忧郁', '郁闷', '压抑', '沉重', '黑暗', '阴暗', '恐怖',
    '可怕', '惊悚', '吓人', '恶心', '反感', '讨厌', '厌恶', '憎恨', '仇恨',
    '无聊', '乏味', '空洞', '浅薄', '肤浅', '愚蠢', '弱智', '脑残', '傻逼',
    '垃圾', '废品', '破烂', '废物', '没用', '浪费', '可惜', '遗憾', '后悔',
    '失败', '失利', '挫折', '打击', '重创', '崩溃', '瓦解', '破灭', '毁灭',
    '糟糕', '差劲', '恶劣', '低劣', '劣质', '粗糙', '简陋', '寒酸', '破旧',
    '陈旧', '老化', '过时', '落伍', '落后', '衰退', '下降', '恶化', '堕落'
]


class SentimentAnalyzer:
    def __init__(self):
        self.positive_words = set(POSITIVE_WORDS)
        self.negative_words = set(NEGATIVE_WORDS)
    
    def analyze(self, text):
        words = jieba.lcut(text)
        positive_count = 0
        negative_count = 0
        
        for word in words:
            if word in self.positive_words:
                positive_count += 1
            elif word in self.negative_words:
                negative_count += 1
        
        total = positive_count + negative_count
        if total == 0:
            return {
                'sentiment': '中性',
                'positive_score': 0,
                'negative_score': 0,
                'positive_words': [],
                'negative_words': []
            }
        
        positive_words_found = [w for w in words if w in self.positive_words]
        negative_words_found = [w for w in words if w in self.negative_words]
        
        positive_score = positive_count / total
        negative_score = negative_count / total
        
        if positive_score > negative_score:
            sentiment = '积极'
        elif negative_score > positive_score:
            sentiment = '消极'
        else:
            sentiment = '中性'
        
        return {
            'sentiment': sentiment,
            'positive_score': round(positive_score, 2),
            'negative_score': round(negative_score, 2),
            'positive_words': positive_words_found,
            'negative_words': negative_words_found
        }


class MovieRecommender:
    def __init__(self, movies):
        self.movies = movies
        self.tfidf_vectorizer = TfidfVectorizer()
        self.similarity_matrix = None
        self._build_similarity_matrix()
    
    def _build_similarity_matrix(self):
        if not self.movies:
            return
        
        summaries = [movie['summary'] for movie in self.movies]
        regions = [movie['region'] for movie in self.movies]
        years = [str(movie['year']) for movie in self.movies]
        
        combined_features = [f"{summary} {region} {year}" 
                            for summary, region, year in zip(summaries, regions, years)]
        
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(combined_features)
        self.similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    def recommend(self, movie_title, top_n=5):
        if self.similarity_matrix is None:
            return []
        
        movie_index = None
        for i, movie in enumerate(self.movies):
            if movie['title'] == movie_title:
                movie_index = i
                break
        
        if movie_index is None:
            return []
        
        similar_scores = list(enumerate(self.similarity_matrix[movie_index]))
        similar_scores = sorted(similar_scores, key=lambda x: x[1], reverse=True)
        similar_scores = similar_scores[1:top_n + 1]
        
        recommendations = []
        for idx, score in similar_scores:
            recommendations.append({
                'movie': self.movies[idx],
                'similarity_score': round(score, 4)
            })
        
        return recommendations


class TimeSeriesAnalyzer:
    def __init__(self, movies):
        self.movies = movies
        self.df = pd.DataFrame(movies) if movies else pd.DataFrame()
    
    def movies_by_year(self):
        if self.df.empty:
            return pd.Series()
        return self.df.groupby('year').size().sort_index()
    
    def avg_score_by_year(self):
        if self.df.empty:
            return pd.Series()
        return self.df.groupby('year')['score'].mean().sort_index()
    
    def movies_by_decade(self):
        if self.df.empty:
            return pd.Series()
        
        def get_decade(year):
            try:
                year_int = int(year)
                return f"{(year_int // 10) * 10}年代"
            except:
                return '未知'
        
        self.df['decade'] = self.df['year'].apply(get_decade)
        return self.df.groupby('decade').size()
    
    def avg_score_by_decade(self):
        if self.df.empty:
            return pd.Series()
        
        def get_decade(year):
            try:
                year_int = int(year)
                return f"{(year_int // 10) * 10}年代"
            except:
                return '未知'
        
        self.df['decade'] = self.df['year'].apply(get_decade)
        return self.df.groupby('decade')['score'].mean()
    
    def region_distribution_by_decade(self):
        if self.df.empty:
            return pd.DataFrame()
        
        def get_decade(year):
            try:
                year_int = int(year)
                return f"{(year_int // 10) * 10}年代"
            except:
                return '未知'
        
        self.df['decade'] = self.df['year'].apply(get_decade)
        return pd.crosstab(self.df['decade'], self.df['region'])


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.movies = []
        self.current_movie = None
        self.sentiment_analyzer = SentimentAnalyzer()
        self.recommender = None
        self.time_analyzer = None
        self.selected_movies_for_compare = []
        
        self.setWindowTitle("影视作品分析系统")
        self.setGeometry(100, 100, 1400, 900)
        
        self.setup_ui()
        
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
    
    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        
        header_group = QGroupBox("电影选择")
        header_layout = QHBoxLayout(header_group)
        
        movie_label = QLabel("选择电影:")
        header_layout.addWidget(movie_label)
        
        self.combo_box = QComboBox()
        self.combo_box.currentIndexChanged.connect(self.on_movie_selected)
        self.combo_box.setMinimumWidth(300)
        header_layout.addWidget(self.combo_box)
        
        header_layout.addStretch()
        main_layout.addWidget(header_group)
        
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)
        
        self.tab_basic = QWidget()
        self.setup_basic_tab()
        self.tab_widget.addTab(self.tab_basic, "基本信息")
        
        self.tab_time_series = QWidget()
        self.setup_time_series_tab()
        self.tab_widget.addTab(self.tab_time_series, "时间序列分析")
        
        self.tab_compare = QWidget()
        self.setup_compare_tab()
        self.tab_widget.addTab(self.tab_compare, "多维度对比")
        
        self.tab_sentiment = QWidget()
        self.setup_sentiment_tab()
        self.tab_widget.addTab(self.tab_sentiment, "情感分析")
        
        self.tab_recommend = QWidget()
        self.setup_recommend_tab()
        self.tab_widget.addTab(self.tab_recommend, "电影推荐")
    
    def setup_basic_tab(self):
        layout = QVBoxLayout(self.tab_basic)
        
        info_group = QGroupBox("电影信息")
        info_layout = QVBoxLayout(info_group)
        
        self.text_reviews = QTextEdit()
        self.text_reviews.setReadOnly(True)
        self.text_reviews.setMinimumHeight(120)
        info_layout.addWidget(self.text_reviews)
        
        layout.addWidget(info_group)
        
        buttons_group = QGroupBox("可视化分析")
        buttons_layout = QHBoxLayout(buttons_group)
        
        self.button_wordcloud = QPushButton("显示词云图")
        self.button_wordcloud.clicked.connect(self.show_wordcloud)
        buttons_layout.addWidget(self.button_wordcloud)
        
        self.button_heatmap = QPushButton("显示热力图")
        self.button_heatmap.clicked.connect(self.show_heatmap)
        buttons_layout.addWidget(self.button_heatmap)
        
        self.button_pie_chart = QPushButton("显示评分分布")
        self.button_pie_chart.clicked.connect(self.show_pie_chart)
        buttons_layout.addWidget(self.button_pie_chart)
        
        layout.addWidget(buttons_group)
        
        viz_group = QGroupBox("可视化结果")
        viz_layout = QVBoxLayout(viz_group)
        
        self.label_visualization = QLabel()
        self.label_visualization.setAlignment(Qt.AlignCenter)
        self.label_visualization.setMinimumHeight(400)
        self.label_visualization.setStyleSheet("QLabel { background-color: #f0f0f0; border: 1px solid #ccc; }")
        viz_layout.addWidget(self.label_visualization)
        
        layout.addWidget(viz_group)
    
    def setup_time_series_tab(self):
        layout = QVBoxLayout(self.tab_time_series)
        
        buttons_group = QGroupBox("分析选项")
        buttons_layout = QHBoxLayout(buttons_group)
        
        self.btn_movies_by_year = QPushButton("按年份统计电影数量")
        self.btn_movies_by_year.clicked.connect(self.show_movies_by_year)
        buttons_layout.addWidget(self.btn_movies_by_year)
        
        self.btn_score_by_year = QPushButton("按年份查看评分趋势")
        self.btn_score_by_year.clicked.connect(self.show_score_by_year)
        buttons_layout.addWidget(self.btn_score_by_year)
        
        self.btn_movies_by_decade = QPushButton("按年代统计电影数量")
        self.btn_movies_by_decade.clicked.connect(self.show_movies_by_decade)
        buttons_layout.addWidget(self.btn_movies_by_decade)
        
        self.btn_score_by_decade = QPushButton("按年代查看评分变化")
        self.btn_score_by_decade.clicked.connect(self.show_score_by_decade)
        buttons_layout.addWidget(self.btn_score_by_decade)
        
        self.btn_region_by_decade = QPushButton("年代地区分布变化")
        self.btn_region_by_decade.clicked.connect(self.show_region_by_decade)
        buttons_layout.addWidget(self.btn_region_by_decade)
        
        layout.addWidget(buttons_group)
        
        viz_group = QGroupBox("分析结果")
        viz_layout = QVBoxLayout(viz_group)
        
        self.label_time_viz = QLabel()
        self.label_time_viz.setAlignment(Qt.AlignCenter)
        self.label_time_viz.setMinimumHeight(500)
        self.label_time_viz.setStyleSheet("QLabel { background-color: #f0f0f0; border: 1px solid #ccc; }")
        viz_layout.addWidget(self.label_time_viz)
        
        layout.addWidget(viz_group)
    
    def setup_compare_tab(self):
        layout = QVBoxLayout(self.tab_compare)
        
        select_group = QGroupBox("选择要对比的电影")
        select_layout = QHBoxLayout(select_group)
        
        self.list_movies = QListWidget()
        self.list_movies.setSelectionMode(QListWidget.MultiSelection)
        self.list_movies.setMinimumWidth(300)
        self.list_movies.setMinimumHeight(200)
        select_layout.addWidget(self.list_movies)
        
        buttons_v_layout = QVBoxLayout()
        
        self.btn_select_all = QPushButton("全选")
        self.btn_select_all.clicked.connect(self.select_all_movies)
        buttons_v_layout.addWidget(self.btn_select_all)
        
        self.btn_deselect_all = QPushButton("取消全选")
        self.btn_deselect_all.clicked.connect(self.deselect_all_movies)
        buttons_v_layout.addWidget(self.btn_deselect_all)
        
        buttons_v_layout.addStretch()
        select_layout.addLayout(buttons_v_layout)
        
        layout.addWidget(select_group)
        
        analyze_group = QGroupBox("对比分析")
        analyze_layout = QHBoxLayout(analyze_group)
        
        self.btn_compare_radar = QPushButton("雷达图对比")
        self.btn_compare_radar.clicked.connect(self.show_radar_chart)
        analyze_layout.addWidget(self.btn_compare_radar)
        
        self.btn_compare_bar = QPushButton("柱状图对比")
        self.btn_compare_bar.clicked.connect(self.show_compare_bar_chart)
        analyze_layout.addWidget(self.btn_compare_bar)
        
        self.btn_compare_table = QPushButton("对比表格")
        self.btn_compare_table.clicked.connect(self.show_compare_table)
        analyze_layout.addWidget(self.btn_compare_table)
        
        layout.addWidget(analyze_group)
        
        result_group = QGroupBox("对比结果")
        result_layout = QVBoxLayout(result_group)
        
        self.compare_stack = QWidget()
        self.compare_stack_layout = QVBoxLayout(self.compare_stack)
        
        self.label_compare_viz = QLabel()
        self.label_compare_viz.setAlignment(Qt.AlignCenter)
        self.label_compare_viz.setMinimumHeight(350)
        self.label_compare_viz.setStyleSheet("QLabel { background-color: #f0f0f0; border: 1px solid #ccc; }")
        self.compare_stack_layout.addWidget(self.label_compare_viz)
        
        self.table_compare = QTableWidget()
        self.table_compare.setVisible(False)
        self.compare_stack_layout.addWidget(self.table_compare)
        
        result_layout.addWidget(self.compare_stack)
        layout.addWidget(result_group)
    
    def setup_sentiment_tab(self):
        layout = QVBoxLayout(self.tab_sentiment)
        
        info_group = QGroupBox("当前电影简介")
        info_layout = QVBoxLayout(info_group)
        
        self.text_sentiment_summary = QTextEdit()
        self.text_sentiment_summary.setReadOnly(True)
        self.text_sentiment_summary.setMinimumHeight(100)
        info_layout.addWidget(self.text_sentiment_summary)
        
        layout.addWidget(info_group)
        
        buttons_group = QGroupBox("情感分析")
        buttons_layout = QHBoxLayout(buttons_group)
        
        self.btn_analyze_sentiment = QPushButton("分析情感倾向")
        self.btn_analyze_sentiment.clicked.connect(self.analyze_sentiment)
        buttons_layout.addWidget(self.btn_analyze_sentiment)
        
        layout.addWidget(buttons_group)
        
        result_group = QGroupBox("分析结果")
        result_layout = QVBoxLayout(result_group)
        
        self.text_sentiment_result = QTextEdit()
        self.text_sentiment_result.setReadOnly(True)
        self.text_sentiment_result.setMinimumHeight(150)
        result_layout.addWidget(self.text_sentiment_result)
        
        self.label_sentiment_viz = QLabel()
        self.label_sentiment_viz.setAlignment(Qt.AlignCenter)
        self.label_sentiment_viz.setMinimumHeight(300)
        self.label_sentiment_viz.setStyleSheet("QLabel { background-color: #f0f0f0; border: 1px solid #ccc; }")
        result_layout.addWidget(self.label_sentiment_viz)
        
        layout.addWidget(result_group)
    
    def setup_recommend_tab(self):
        layout = QVBoxLayout(self.tab_recommend)
        
        select_group = QGroupBox("选择电影")
        select_layout = QHBoxLayout(select_group)
        
        self.combo_recommend = QComboBox()
        self.combo_recommend.setMinimumWidth(300)
        select_layout.addWidget(self.combo_recommend)
        
        self.btn_get_recommendations = QPushButton("获取推荐")
        self.btn_get_recommendations.clicked.connect(self.get_recommendations)
        select_layout.addWidget(self.btn_get_recommendations)
        
        select_layout.addStretch()
        layout.addWidget(select_group)
        
        result_group = QGroupBox("推荐结果")
        result_layout = QVBoxLayout(result_group)
        
        self.table_recommendations = QTableWidget()
        self.table_recommendations.setMinimumHeight(200)
        result_layout.addWidget(self.table_recommendations)
        
        self.label_recommend_viz = QLabel()
        self.label_recommend_viz.setAlignment(Qt.AlignCenter)
        self.label_recommend_viz.setMinimumHeight(300)
        self.label_recommend_viz.setStyleSheet("QLabel { background-color: #f0f0f0; border: 1px solid #ccc; }")
        result_layout.addWidget(self.label_recommend_viz)
        
        layout.addWidget(result_group)
    
    def load_data(self):
        if not os.path.exists(DATA_FILE_PATH):
            print(f"数据文件不存在: {DATA_FILE_PATH}")
            return
        
        with open(DATA_FILE_PATH, "r", encoding="UTF-8") as file:
            data = file.readlines()
        
        for line in data[1:]:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(",")
            if len(parts) >= 6:
                try:
                    movie = {
                        "title": parts[0],
                        "year": parts[1],
                        "region": parts[2],
                        "score": float(parts[3]),
                        "num_of_ratings": int(parts[4]),
                        "summary": ",".join(parts[5:])
                    }
                    self.movies.append(movie)
                except Exception as e:
                    print(f"解析数据行出错: {line}, 错误: {e}")
        
        if self.movies:
            self.time_analyzer = TimeSeriesAnalyzer(self.movies)
            self.recommender = MovieRecommender(self.movies)
    
    def populate_combo_box(self):
        for movie in self.movies:
            self.combo_box.addItem(movie["title"])
            self.combo_recommend.addItem(movie["title"])
        
        for movie in self.movies:
            item = QListWidgetItem(movie["title"])
            self.list_movies.addItem(item)
    
    def on_movie_selected(self, index):
        if index >= 0 and index < len(self.movies):
            self.current_movie = self.movies[index]
            self.show_reviews()
            self.update_sentiment_tab()
            self.label_visualization.hide()
    
    def show_reviews(self):
        movie = self.current_movie
        review_text = f"电影名: {movie['title']}\n年份: {movie['year']}\n地区: {movie['region']}\n" \
                      f"评分: {movie['score']}\n评价人数: {movie['num_of_ratings']}\n\n电影简介: {movie['summary']}"
        self.text_reviews.setPlainText(review_text)
    
    def update_sentiment_tab(self):
        if self.current_movie:
            self.text_sentiment_summary.setPlainText(self.current_movie['summary'])
            self.text_sentiment_result.clear()
            self.label_sentiment_viz.clear()
    
    def show_wordcloud(self):
        if not self.current_movie:
            return
        
        movie = self.current_movie
        summary = movie["summary"]
        word_list = jieba.lcut(summary)
        
        wordcloud = WordCloud(
            font_path=FONT_PATH,
            width=800,
            height=500,
            background_color="white",
            stopwords=STOPWORDS,
            repeat=True,
            max_words=100
        ).generate(" ".join(word_list))
        
        folder_path = "output/wordcloud"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, f"{movie['title']}.png")
        wordcloud.to_file(file_path)
        
        self.show_image(file_path, self.label_visualization)
    
    def show_heatmap(self):
        if not self.movies:
            return
        
        df = pd.DataFrame(self.movies)
        df_numeric = df.drop(['title', 'region', 'summary'], axis=1)
        df_numeric = df_numeric.rename(columns={'year': '年份', 'score': '评分', 'num_of_ratings': '评价人数'})
        df_corr = df_numeric.corr()
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(df_corr, annot=True, cmap='coolwarm', fmt='.2f', square=True)
        plt.title('电影数据相关性矩阵热力图', fontsize=14, pad=20)
        plt.tight_layout()
        
        folder_path = "output/heatmap"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "heatmap.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.show_image(file_path, self.label_visualization)
    
    def show_pie_chart(self):
        if not self.movies:
            return
        
        rating_counts = {}
        for movie in self.movies:
            rating = movie['score']
            if rating in rating_counts:
                rating_counts[rating] += 1
            else:
                rating_counts[rating] = 1
        
        labels = list(rating_counts.keys())
        counts = list(rating_counts.values())
        
        plt.figure(figsize=(8, 8))
        colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
        plt.pie(counts, labels=labels, autopct='%1.1f%%', startangle=90, 
                pctdistance=0.85, colors=colors, textprops={'fontsize': 10})
        plt.title('电影评分分布', fontsize=14, pad=20)
        plt.tight_layout()
        
        folder_path = "output/pie_chart"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "pie_chart.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.show_image(file_path, self.label_visualization)
    
    def show_movies_by_year(self):
        if not self.time_analyzer:
            return
        
        movies_by_year = self.time_analyzer.movies_by_year()
        if movies_by_year.empty:
            return
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(movies_by_year.index.astype(str), movies_by_year.values, 
                       color='skyblue', edgecolor='navy')
        
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height)}', ha='center', va='bottom')
        
        plt.title('各年份电影数量统计', fontsize=14, pad=20)
        plt.xlabel('年份', fontsize=12)
        plt.ylabel('电影数量', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        folder_path = "output/time_series"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "movies_by_year.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.show_image(file_path, self.label_time_viz)
    
    def show_score_by_year(self):
        if not self.time_analyzer:
            return
        
        avg_score_by_year = self.time_analyzer.avg_score_by_year()
        if avg_score_by_year.empty:
            return
        
        plt.figure(figsize=(12, 6))
        plt.plot(avg_score_by_year.index.astype(str), avg_score_by_year.values, 
                 marker='o', linewidth=2, color='coral', markersize=8)
        
        for x, y in zip(avg_score_by_year.index.astype(str), avg_score_by_year.values):
            plt.text(x, y + 0.05, f'{y:.2f}', ha='center', va='bottom', fontsize=9)
        
        plt.title('各年份平均评分趋势', fontsize=14, pad=20)
        plt.xlabel('年份', fontsize=12)
        plt.ylabel('平均评分', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(alpha=0.3)
        plt.ylim(bottom=min(avg_score_by_year.values) - 0.5, 
                 top=max(avg_score_by_year.values) + 0.5)
        plt.tight_layout()
        
        folder_path = "output/time_series"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "score_by_year.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.show_image(file_path, self.label_time_viz)
    
    def show_movies_by_decade(self):
        if not self.time_analyzer:
            return
        
        movies_by_decade = self.time_analyzer.movies_by_decade()
        if movies_by_decade.empty:
            return
        
        plt.figure(figsize=(10, 6))
        colors = plt.cm.Pastel2(np.linspace(0, 1, len(movies_by_decade)))
        bars = plt.bar(movies_by_decade.index, movies_by_decade.values, 
                       color=colors, edgecolor='black')
        
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height)}', ha='center', va='bottom', fontsize=11)
        
        plt.title('各年代电影数量分布', fontsize=14, pad=20)
        plt.xlabel('年代', fontsize=12)
        plt.ylabel('电影数量', fontsize=12)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        folder_path = "output/time_series"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "movies_by_decade.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.show_image(file_path, self.label_time_viz)
    
    def show_score_by_decade(self):
        if not self.time_analyzer:
            return
        
        avg_score_by_decade = self.time_analyzer.avg_score_by_decade()
        if avg_score_by_decade.empty:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(avg_score_by_decade)))
        bars = ax1.bar(avg_score_by_decade.index, avg_score_by_decade.values, 
                       color=colors, edgecolor='black')
        
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.2f}', ha='center', va='bottom', fontsize=11)
        
        ax1.set_title('各年代平均评分对比', fontsize=14, pad=20)
        ax1.set_xlabel('年代', fontsize=12)
        ax1.set_ylabel('平均评分', fontsize=12)
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim(bottom=min(avg_score_by_decade.values) - 0.3, 
                     top=max(avg_score_by_decade.values) + 0.3)
        
        ax2.plot(avg_score_by_decade.index, avg_score_by_decade.values, 
                 marker='s', linewidth=3, color='darkgreen', markersize=10)
        
        for x, y in zip(avg_score_by_decade.index, avg_score_by_decade.values):
            ax2.text(x, y + 0.03, f'{y:.2f}', ha='center', va='bottom', fontsize=10)
        
        ax2.set_title('各年代平均评分趋势', fontsize=14, pad=20)
        ax2.set_xlabel('年代', fontsize=12)
        ax2.set_ylabel('平均评分', fontsize=12)
        ax2.grid(alpha=0.3)
        ax2.set_ylim(bottom=min(avg_score_by_decade.values) - 0.3, 
                     top=max(avg_score_by_decade.values) + 0.3)
        
        plt.tight_layout()
        
        folder_path = "output/time_series"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "score_by_decade.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.show_image(file_path, self.label_time_viz)
    
    def show_region_by_decade(self):
        if not self.time_analyzer:
            return
        
        region_dist = self.time_analyzer.region_distribution_by_decade()
        if region_dist.empty:
            return
        
        plt.figure(figsize=(14, 8))
        
        region_dist.plot(kind='bar', stacked=True, colormap='tab20', edgecolor='black')
        
        plt.title('各年代电影地区分布变化', fontsize=14, pad=20)
        plt.xlabel('年代', fontsize=12)
        plt.ylabel('电影数量', fontsize=12)
        plt.xticks(rotation=0)
        plt.legend(title='地区', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        folder_path = "output/time_series"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "region_by_decade.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.show_image(file_path, self.label_time_viz)
    
    def select_all_movies(self):
        for i in range(self.list_movies.count()):
            item = self.list_movies.item(i)
            item.setSelected(True)
    
    def deselect_all_movies(self):
        self.list_movies.clearSelection()
    
    def get_selected_movies(self):
        selected_items = self.list_movies.selectedItems()
        selected_titles = [item.text() for item in selected_items]
        
        selected_movies = []
        for title in selected_titles:
            for movie in self.movies:
                if movie['title'] == title:
                    selected_movies.append(movie)
                    break
        
        return selected_movies
    
    def show_radar_chart(self):
        selected_movies = self.get_selected_movies()
        if len(selected_movies) < 2:
            self.show_message("请至少选择2部电影进行对比", self.label_compare_viz)
            return
        
        categories = ['评分', '评价人数(标准化)', '年份(标准化)', '简介长度']
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        
        num_vars = len(categories)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(selected_movies)))
        
        all_scores = [m['score'] for m in selected_movies]
        all_ratings = [m['num_of_ratings'] for m in selected_movies]
        all_years = [int(m['year']) for m in selected_movies]
        all_summaries_len = [len(m['summary']) for m in selected_movies]
        
        for idx, movie in enumerate(selected_movies):
            score = (movie['score'] - min(all_scores)) / (max(all_scores) - min(all_scores) + 1) * 5
            ratings = (movie['num_of_ratings'] - min(all_ratings)) / (max(all_ratings) - min(all_ratings) + 1) * 5
            year = (int(movie['year']) - min(all_years)) / (max(all_years) - min(all_years) + 1) * 5
            summary_len = (len(movie['summary']) - min(all_summaries_len)) / (max(all_summaries_len) - min(all_summaries_len) + 1) * 5
            
            values = [score, ratings, year, summary_len]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=movie['title'], color=colors[idx])
            ax.fill(angles, values, alpha=0.25, color=colors[idx])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=12)
        ax.set_ylim(0, 5)
        ax.set_title('电影多维度对比雷达图', fontsize=16, pad=40)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        
        folder_path = "output/compare"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "radar_chart.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.table_compare.setVisible(False)
        self.label_compare_viz.setVisible(True)
        self.show_image(file_path, self.label_compare_viz)
    
    def show_compare_bar_chart(self):
        selected_movies = self.get_selected_movies()
        if len(selected_movies) < 2:
            self.show_message("请至少选择2部电影进行对比", self.label_compare_viz)
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        movie_titles = [m['title'][:10] + '...' if len(m['title']) > 10 else m['title'] 
                       for m in selected_movies]
        colors = plt.cm.tab10(np.linspace(0, 1, len(selected_movies)))
        
        ax1 = axes[0, 0]
        scores = [m['score'] for m in selected_movies]
        bars1 = ax1.bar(movie_titles, scores, color=colors, edgecolor='black')
        ax1.set_title('评分对比', fontsize=14, pad=15)
        ax1.set_ylabel('评分')
        ax1.tick_params(axis='x', rotation=45)
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.1f}', ha='center', va='bottom')
        ax1.set_ylim(0, 10)
        
        ax2 = axes[0, 1]
        ratings = [m['num_of_ratings'] for m in selected_movies]
        bars2 = ax2.bar(movie_titles, ratings, color=colors, edgecolor='black')
        ax2.set_title('评价人数对比', fontsize=14, pad=15)
        ax2.set_ylabel('评价人数')
        ax2.tick_params(axis='x', rotation=45)
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height)}', ha='center', va='bottom')
        
        ax3 = axes[1, 0]
        years = [int(m['year']) for m in selected_movies]
        bars3 = ax3.bar(movie_titles, years, color=colors, edgecolor='black')
        ax3.set_title('上映年份对比', fontsize=14, pad=15)
        ax3.set_ylabel('年份')
        ax3.tick_params(axis='x', rotation=45)
        for bar in bars3:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height)}', ha='center', va='bottom')
        ax3.set_ylim(min(years) - 10, max(years) + 10)
        
        ax4 = axes[1, 1]
        summary_lengths = [len(m['summary']) for m in selected_movies]
        bars4 = ax4.bar(movie_titles, summary_lengths, color=colors, edgecolor='black')
        ax4.set_title('简介长度对比', fontsize=14, pad=15)
        ax4.set_ylabel('字符数')
        ax4.tick_params(axis='x', rotation=45)
        for bar in bars4:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height)}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        folder_path = "output/compare"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "compare_bar_chart.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.table_compare.setVisible(False)
        self.label_compare_viz.setVisible(True)
        self.show_image(file_path, self.label_compare_viz)
    
    def show_compare_table(self):
        selected_movies = self.get_selected_movies()
        if len(selected_movies) < 1:
            self.show_message("请至少选择1部电影", self.label_compare_viz)
            return
        
        self.label_compare_viz.setVisible(False)
        self.table_compare.setVisible(True)
        
        headers = ['电影名', '年份', '地区', '评分', '评价人数', '简介长度']
        self.table_compare.setRowCount(len(selected_movies))
        self.table_compare.setColumnCount(len(headers))
        self.table_compare.setHorizontalHeaderLabels(headers)
        
        for row, movie in enumerate(selected_movies):
            self.table_compare.setItem(row, 0, QTableWidgetItem(movie['title']))
            self.table_compare.setItem(row, 1, QTableWidgetItem(str(movie['year'])))
            self.table_compare.setItem(row, 2, QTableWidgetItem(movie['region']))
            self.table_compare.setItem(row, 3, QTableWidgetItem(str(movie['score'])))
            self.table_compare.setItem(row, 4, QTableWidgetItem(str(movie['num_of_ratings'])))
            self.table_compare.setItem(row, 5, QTableWidgetItem(str(len(movie['summary']))))
        
        self.table_compare.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    
    def analyze_sentiment(self):
        if not self.current_movie:
            self.text_sentiment_result.setPlainText("请先选择一部电影")
            return
        
        summary = self.current_movie['summary']
        result = self.sentiment_analyzer.analyze(summary)
        
        result_text = f"情感分析结果:\n\n"
        result_text += f"情感倾向: {result['sentiment']}\n"
        result_text += f"积极分数: {result['positive_score']:.2f}\n"
        result_text += f"消极分数: {result['negative_score']:.2f}\n\n"
        
        if result['positive_words']:
            result_text += f"识别到的积极词汇: {', '.join(result['positive_words'])}\n"
        
        if result['negative_words']:
            result_text += f"识别到的消极词汇: {', '.join(result['negative_words'])}\n"
        
        if not result['positive_words'] and not result['negative_words']:
            result_text += "未识别到明显的情感词汇\n"
        
        self.text_sentiment_result.setPlainText(result_text)
        
        self.plot_sentiment_chart(result)
    
    def plot_sentiment_chart(self, result):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        labels = ['积极', '消极']
        sizes = [result['positive_score'], result['negative_score']]
        colors = ['#66bb6a', '#ef5350']
        
        total_size = sum(sizes)
        if total_size == 0:
            ax1.pie([1], labels=['未检测到情感词汇'], colors=['#9e9e9e'],
                    autopct='', startangle=90, textprops={'fontsize': 12})
            ax1.text(0, 0, '中性', ha='center', va='center', fontsize=16, fontweight='bold')
        else:
            ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                    startangle=90, textprops={'fontsize': 12})
        
        ax1.set_title(f"情感倾向分布 (整体: {result['sentiment']})", fontsize=14, pad=20)
        
        x_labels = ['积极词汇', '消极词汇']
        counts = [len(result['positive_words']), len(result['negative_words'])]
        
        bars = ax2.bar(x_labels, counts, color=colors, edgecolor='black', width=0.5)
        
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                     f'{int(height)}', ha='center', va='bottom', fontsize=12)
        
        ax2.set_title('情感词汇数量统计', fontsize=14, pad=20)
        ax2.set_ylabel('词汇数量', fontsize=12)
        ax2.grid(axis='y', alpha=0.3)
        ax2.set_ylim(bottom=0, top=max(counts) + 2 if max(counts) > 0 else 5)
        
        plt.tight_layout()
        
        folder_path = "output/sentiment"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "sentiment_analysis.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.show_image(file_path, self.label_sentiment_viz)
    
    def get_recommendations(self):
        if not self.recommender:
            return
        
        current_title = self.combo_recommend.currentText()
        if not current_title:
            return
        
        recommendations = self.recommender.recommend(current_title, top_n=5)
        
        if not recommendations:
            self.table_recommendations.setRowCount(0)
            self.label_recommend_viz.clear()
            return
        
        headers = ['排名', '电影名', '年份', '地区', '评分', '相似度']
        self.table_recommendations.setRowCount(len(recommendations))
        self.table_recommendations.setColumnCount(len(headers))
        self.table_recommendations.setHorizontalHeaderLabels(headers)
        
        for row, rec in enumerate(recommendations):
            movie = rec['movie']
            self.table_recommendations.setItem(row, 0, QTableWidgetItem(str(row + 1)))
            self.table_recommendations.setItem(row, 1, QTableWidgetItem(movie['title']))
            self.table_recommendations.setItem(row, 2, QTableWidgetItem(str(movie['year'])))
            self.table_recommendations.setItem(row, 3, QTableWidgetItem(movie['region']))
            self.table_recommendations.setItem(row, 4, QTableWidgetItem(str(movie['score'])))
            self.table_recommendations.setItem(row, 5, QTableWidgetItem(f"{rec['similarity_score']:.4f}"))
        
        self.table_recommendations.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        
        self.plot_recommendations(current_title, recommendations)
    
    def plot_recommendations(self, selected_title, recommendations):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        movie_titles = [r['movie']['title'][:12] + '...' if len(r['movie']['title']) > 12 else r['movie']['title'] 
                       for r in recommendations]
        similarities = [r['similarity_score'] for r in recommendations]
        colors = plt.cm.YlGnBu(np.linspace(0.4, 0.9, len(recommendations)))
        
        bars1 = ax1.barh(movie_titles, similarities, color=colors, edgecolor='black')
        ax1.set_xlabel('相似度', fontsize=12)
        ax1.set_title(f"基于 '{selected_title}' 的推荐电影相似度", fontsize=14, pad=20)
        ax1.invert_yaxis()
        
        for i, (bar, sim) in enumerate(zip(bars1, similarities)):
            ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                     f'{sim:.4f}', va='center', fontsize=10)
        
        scores = [r['movie']['score'] for r in recommendations]
        bars2 = ax2.bar(movie_titles, scores, color=plt.cm.RdYlGn(np.linspace(0.4, 0.9, len(recommendations))),
                        edgecolor='black')
        ax2.set_ylabel('评分', fontsize=12)
        ax2.set_title('推荐电影评分对比', fontsize=14, pad=20)
        ax2.tick_params(axis='x', rotation=45)
        ax2.set_ylim(0, 10)
        
        for bar, score in zip(bars2, scores):
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                     f'{score:.1f}', ha='center', fontsize=10)
        
        plt.tight_layout()
        
        folder_path = "output/recommend"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "recommendations.png")
        plt.savefig(file_path, dpi=150, bbox_inches='tight')
        plt.clf()
        plt.close()
        
        self.show_image(file_path, self.label_recommend_viz)
    
    def show_image(self, file_path, label):
        if os.path.exists(file_path):
            pixmap = QPixmap(file_path)
            label.setPixmap(pixmap.scaled(
                label.size(), 
                Qt.KeepAspectRatio, 
                Qt.SmoothTransformation
            ))
            label.setVisible(True)
        else:
            label.setText("无法加载图片")
            label.setVisible(True)
    
    def show_message(self, message, label):
        label.setText(message)
        label.setVisible(True)


if __name__ == "__main__":
    app = QApplication([])
    app.setStyle('Fusion')
    
    window = MainWindow()
    window.load_data()
    window.populate_combo_box()
    window.show()
    
    app.exec_()
