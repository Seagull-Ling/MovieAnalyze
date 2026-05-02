import os
import sys
import pandas as pd
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QTextEdit, QTableWidget,
    QTableWidgetItem, QTabWidget, QMessageBox, QDialog, QFormLayout,
    QGroupBox, QScrollArea, QSplitter, QHeaderView, QSpinBox, QDoubleSpinBox,
    QFileDialog, QCheckBox
)
from PyQt5.QtGui import QPixmap, QFont
from PyQt5.QtCore import Qt, QSize

import database
import rating_predictor
import jieba
from wordcloud import WordCloud, STOPWORDS
import seaborn as sns
import matplotlib.pyplot as plt

DATA_FILE_PATH = "data/MoviesData.csv"
FONT_PATH = "fonts/SimHei.ttf"

CURRENT_USER = None
ALL_MOVIES = []


class LoginDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("登录 - 影视分析系统")
        self.setFixedSize(400, 350)
        self.init_ui()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        title_label = QLabel("影视分析系统")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setFont(QFont("SimHei", 18, QFont.Bold))
        layout.addWidget(title_label)
        
        subtitle_label = QLabel("用户登录")
        subtitle_label.setAlignment(Qt.AlignCenter)
        subtitle_label.setFont(QFont("SimHei", 12))
        layout.addWidget(subtitle_label)
        
        layout.addSpacing(20)
        
        form_layout = QFormLayout()
        
        self.username_edit = QLineEdit()
        self.username_edit.setPlaceholderText("请输入用户名")
        self.username_edit.setMinimumHeight(35)
        form_layout.addRow("用户名:", self.username_edit)
        
        self.password_edit = QLineEdit()
        self.password_edit.setPlaceholderText("请输入密码")
        self.password_edit.setEchoMode(QLineEdit.Password)
        self.password_edit.setMinimumHeight(35)
        form_layout.addRow("密  码:", self.password_edit)
        
        layout.addLayout(form_layout)
        
        layout.addSpacing(20)
        
        btn_layout = QHBoxLayout()
        
        self.login_btn = QPushButton("登录")
        self.login_btn.setMinimumHeight(40)
        self.login_btn.clicked.connect(self.handle_login)
        btn_layout.addWidget(self.login_btn)
        
        self.register_btn = QPushButton("注册")
        self.register_btn.setMinimumHeight(40)
        self.register_btn.clicked.connect(self.open_register)
        btn_layout.addWidget(self.register_btn)
        
        layout.addLayout(btn_layout)
        
        layout.addSpacing(10)
        
        hint_label = QLabel("管理员账号: admin / admin123")
        hint_label.setAlignment(Qt.AlignCenter)
        hint_label.setStyleSheet("color: gray;")
        layout.addWidget(hint_label)
    
    def handle_login(self):
        username = self.username_edit.text().strip()
        password = self.password_edit.text().strip()
        
        if not username or not password:
            QMessageBox.warning(self, "提示", "请输入用户名和密码！")
            return
        
        user = database.verify_user(username, password)
        
        if user:
            global CURRENT_USER
            CURRENT_USER = user
            self.accept()
        else:
            QMessageBox.warning(self, "错误", "用户名或密码错误！")
    
    def open_register(self):
        register_dialog = RegisterDialog(self)
        if register_dialog.exec_() == QDialog.Accepted:
            QMessageBox.information(self, "成功", "注册成功！请使用新账号登录。")


class RegisterDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("注册 - 影视分析系统")
        self.setFixedSize(400, 400)
        self.init_ui()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        title_label = QLabel("用户注册")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setFont(QFont("SimHei", 16, QFont.Bold))
        layout.addWidget(title_label)
        
        layout.addSpacing(20)
        
        form_layout = QFormLayout()
        
        self.username_edit = QLineEdit()
        self.username_edit.setPlaceholderText("请输入用户名")
        self.username_edit.setMinimumHeight(35)
        form_layout.addRow("用户名:", self.username_edit)
        
        self.nickname_edit = QLineEdit()
        self.nickname_edit.setPlaceholderText("请输入昵称")
        self.nickname_edit.setMinimumHeight(35)
        form_layout.addRow("昵称:", self.nickname_edit)
        
        self.email_edit = QLineEdit()
        self.email_edit.setPlaceholderText("请输入邮箱")
        self.email_edit.setMinimumHeight(35)
        form_layout.addRow("邮箱:", self.email_edit)
        
        self.password_edit = QLineEdit()
        self.password_edit.setPlaceholderText("请输入密码")
        self.password_edit.setEchoMode(QLineEdit.Password)
        self.password_edit.setMinimumHeight(35)
        form_layout.addRow("密  码:", self.password_edit)
        
        self.confirm_edit = QLineEdit()
        self.confirm_edit.setPlaceholderText("请确认密码")
        self.confirm_edit.setEchoMode(QLineEdit.Password)
        self.confirm_edit.setMinimumHeight(35)
        form_layout.addRow("确认密码:", self.confirm_edit)
        
        layout.addLayout(form_layout)
        
        layout.addSpacing(20)
        
        btn_layout = QHBoxLayout()
        
        self.register_btn = QPushButton("注册")
        self.register_btn.setMinimumHeight(40)
        self.register_btn.clicked.connect(self.handle_register)
        btn_layout.addWidget(self.register_btn)
        
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setMinimumHeight(40)
        self.cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self.cancel_btn)
        
        layout.addLayout(btn_layout)
    
    def handle_register(self):
        username = self.username_edit.text().strip()
        nickname = self.nickname_edit.text().strip()
        email = self.email_edit.text().strip()
        password = self.password_edit.text().strip()
        confirm = self.confirm_edit.text().strip()
        
        if not username or not password:
            QMessageBox.warning(self, "提示", "用户名和密码不能为空！")
            return
        
        if password != confirm:
            QMessageBox.warning(self, "提示", "两次输入的密码不一致！")
            return
        
        if len(password) < 6:
            QMessageBox.warning(self, "提示", "密码长度至少6位！")
            return
        
        user_id = database.create_user(
            username=username,
            password=password,
            role='user',
            nickname=nickname or username,
            email=email
        )
        
        if user_id:
            self.accept()
        else:
            QMessageBox.warning(self, "错误", "用户名已存在！")


class UserMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.current_movie = None
        self.setWindowTitle(f"影视分析系统 - 欢迎 {CURRENT_USER['nickname']}")
        self.setGeometry(100, 100, 1200, 800)
        self.init_ui()
        self.load_movies()
    
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        header_layout = QHBoxLayout()
        
        user_info = QLabel(f"当前用户: {CURRENT_USER['nickname']} ({CURRENT_USER['role']})")
        user_info.setFont(QFont("SimHei", 10))
        header_layout.addWidget(user_info)
        
        header_layout.addStretch()
        
        if CURRENT_USER['role'] == 'admin':
            self.admin_btn = QPushButton("管理面板")
            self.admin_btn.clicked.connect(self.open_admin_panel)
            header_layout.addWidget(self.admin_btn)
        
        self.profile_btn = QPushButton("个人中心")
        self.profile_btn.clicked.connect(self.open_profile)
        header_layout.addWidget(self.profile_btn)
        
        self.logout_btn = QPushButton("退出登录")
        self.logout_btn.clicked.connect(self.handle_logout)
        header_layout.addWidget(self.logout_btn)
        
        main_layout.addLayout(header_layout)
        
        self.tabs = QTabWidget()
        
        self.browse_tab = QWidget()
        self.init_browse_tab()
        self.tabs.addTab(self.browse_tab, "电影浏览")
        
        self.favorites_tab = QWidget()
        self.init_favorites_tab()
        self.tabs.addTab(self.favorites_tab, "我的收藏")
        
        self.ratings_tab = QWidget()
        self.init_ratings_tab()
        self.tabs.addTab(self.ratings_tab, "我的评分")
        
        self.history_tab = QWidget()
        self.init_history_tab()
        self.tabs.addTab(self.history_tab, "观影历史")
        
        self.predict_tab = QWidget()
        self.init_predict_tab()
        self.tabs.addTab(self.predict_tab, "评分预测")
        
        main_layout.addWidget(self.tabs)
    
    def load_movies(self):
        global ALL_MOVIES
        ALL_MOVIES = database.get_all_movies()
        self.refresh_movie_list()
    
    def init_browse_tab(self):
        layout = QVBoxLayout(self.browse_tab)
        
        search_layout = QHBoxLayout()
        
        search_layout.addWidget(QLabel("选择电影:"))
        
        self.movie_combo = QComboBox()
        self.movie_combo.setMinimumWidth(300)
        self.movie_combo.currentIndexChanged.connect(self.on_movie_selected)
        search_layout.addWidget(self.movie_combo)
        
        search_layout.addWidget(QLabel("搜索:"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("输入电影名搜索...")
        self.search_edit.textChanged.connect(self.filter_movies)
        search_layout.addWidget(self.search_edit)
        
        layout.addLayout(search_layout)
        
        splitter = QSplitter(Qt.Horizontal)
        
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        
        info_group = QGroupBox("电影信息")
        info_layout = QVBoxLayout(info_group)
        
        self.movie_info_text = QTextEdit()
        self.movie_info_text.setReadOnly(True)
        self.movie_info_text.setMinimumHeight(150)
        info_layout.addWidget(self.movie_info_text)
        
        left_layout.addWidget(info_group)
        
        action_group = QGroupBox("操作")
        action_layout = QHBoxLayout(action_group)
        
        self.favorite_btn = QPushButton("加入收藏")
        self.favorite_btn.clicked.connect(self.toggle_favorite)
        self.favorite_btn.setEnabled(False)
        action_layout.addWidget(self.favorite_btn)
        
        self.rate_btn = QPushButton("评分/评论")
        self.rate_btn.clicked.connect(self.open_rate_dialog)
        self.rate_btn.setEnabled(False)
        action_layout.addWidget(self.rate_btn)
        
        left_layout.addWidget(action_group)
        
        viz_group = QGroupBox("数据可视化")
        viz_layout = QHBoxLayout(viz_group)
        
        self.heatmap_btn = QPushButton("显示热力图")
        self.heatmap_btn.clicked.connect(self.show_heatmap)
        viz_layout.addWidget(self.heatmap_btn)
        
        self.wordcloud_btn = QPushButton("显示词云图")
        self.wordcloud_btn.clicked.connect(self.show_wordcloud)
        self.wordcloud_btn.setEnabled(False)
        viz_layout.addWidget(self.wordcloud_btn)
        
        self.pie_btn = QPushButton("评分分布")
        self.pie_btn.clicked.connect(self.show_pie_chart)
        viz_layout.addWidget(self.pie_btn)
        
        left_layout.addWidget(viz_group)
        
        self.viz_label = QLabel("可视化区域")
        self.viz_label.setAlignment(Qt.AlignCenter)
        self.viz_label.setMinimumHeight(250)
        self.viz_label.setStyleSheet("border: 1px solid gray;")
        left_layout.addWidget(self.viz_label)
        
        splitter.addWidget(left_widget)
        
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        
        ratings_group = QGroupBox("用户评分与评论")
        ratings_layout = QVBoxLayout(ratings_group)
        
        self.ratings_table = QTableWidget()
        self.ratings_table.setColumnCount(5)
        self.ratings_table.setHorizontalHeaderLabels(["用户", "评分", "评论", "时间", ""])
        self.ratings_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        ratings_layout.addWidget(self.ratings_table)
        
        right_layout.addWidget(ratings_group)
        
        splitter.addWidget(right_widget)
        splitter.setSizes([600, 400])
        
        layout.addWidget(splitter)
    
    def init_favorites_tab(self):
        layout = QVBoxLayout(self.favorites_tab)
        
        toolbar_layout = QHBoxLayout()
        
        self.fav_search_edit = QLineEdit()
        self.fav_search_edit.setPlaceholderText("搜索收藏的电影...")
        self.fav_search_edit.textChanged.connect(self.filter_favorites)
        toolbar_layout.addWidget(self.fav_search_edit)
        
        self.export_fav_btn = QPushButton("导出收藏列表")
        self.export_fav_btn.clicked.connect(self.export_favorites)
        toolbar_layout.addWidget(self.export_fav_btn)
        
        self.refresh_fav_btn = QPushButton("刷新")
        self.refresh_fav_btn.clicked.connect(self.refresh_favorites)
        toolbar_layout.addWidget(self.refresh_fav_btn)
        
        layout.addLayout(toolbar_layout)
        
        self.favorites_table = QTableWidget()
        self.favorites_table.setColumnCount(7)
        self.favorites_table.setHorizontalHeaderLabels(
            ["电影名", "年份", "地区", "评分", "收藏时间", "操作", ""]
        )
        self.favorites_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.favorites_table)
    
    def init_ratings_tab(self):
        layout = QVBoxLayout(self.ratings_tab)
        
        toolbar_layout = QHBoxLayout()
        
        self.refresh_ratings_btn = QPushButton("刷新")
        self.refresh_ratings_btn.clicked.connect(self.refresh_user_ratings)
        toolbar_layout.addWidget(self.refresh_ratings_btn)
        
        toolbar_layout.addStretch()
        
        layout.addLayout(toolbar_layout)
        
        self.user_ratings_table = QTableWidget()
        self.user_ratings_table.setColumnCount(7)
        self.user_ratings_table.setHorizontalHeaderLabels(
            ["电影名", "年份", "我的评分", "评论", "评分时间", "操作", ""]
        )
        self.user_ratings_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.user_ratings_table)
    
    def init_history_tab(self):
        layout = QVBoxLayout(self.history_tab)
        
        toolbar_layout = QHBoxLayout()
        
        self.refresh_history_btn = QPushButton("刷新")
        self.refresh_history_btn.clicked.connect(self.refresh_history)
        toolbar_layout.addWidget(self.refresh_history_btn)
        
        toolbar_layout.addStretch()
        
        layout.addLayout(toolbar_layout)
        
        self.history_table = QTableWidget()
        self.history_table.setColumnCount(6)
        self.history_table.setHorizontalHeaderLabels(
            ["电影名", "年份", "地区", "评分", "浏览时间", "操作"]
        )
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.history_table)
    
    def init_predict_tab(self):
        layout = QVBoxLayout(self.predict_tab)
        
        train_group = QGroupBox("模型训练")
        train_layout = QHBoxLayout(train_group)
        
        self.train_btn = QPushButton("训练评分预测模型")
        self.train_btn.clicked.connect(self.train_prediction_model)
        train_layout.addWidget(self.train_btn)
        
        self.train_status = QLabel("状态: 未训练")
        train_layout.addWidget(self.train_status)
        
        train_layout.addStretch()
        
        layout.addWidget(train_group)
        
        predict_group = QGroupBox("评分预测")
        predict_layout = QFormLayout(predict_group)
        
        self.predict_mode = QComboBox()
        self.predict_mode.addItems(["选择现有电影预测", "输入特征预测"])
        self.predict_mode.currentIndexChanged.connect(self.switch_predict_mode)
        predict_layout.addRow("预测模式:", self.predict_mode)
        
        self.predict_movie_combo = QComboBox()
        self.predict_movie_combo.setMinimumWidth(300)
        predict_layout.addRow("选择电影:", self.predict_movie_combo)
        
        self.year_spin = QSpinBox()
        self.year_spin.setRange(1900, 2030)
        self.year_spin.setValue(2020)
        self.year_spin.setEnabled(False)
        predict_layout.addRow("年份:", self.year_spin)
        
        self.region_combo = QComboBox()
        self.region_combo.addItems(["中国大陆", "中国香港", "中国台湾", "美国", "日本", "韩国", "英国", "法国", "其他"])
        self.region_combo.setEnabled(False)
        predict_layout.addRow("地区:", self.region_combo)
        
        self.ratings_spin = QSpinBox()
        self.ratings_spin.setRange(0, 1000000)
        self.ratings_spin.setValue(10000)
        self.ratings_spin.setEnabled(False)
        predict_layout.addRow("评价人数:", self.ratings_spin)
        
        self.summary_edit = QTextEdit()
        self.summary_edit.setPlaceholderText("输入电影简介...")
        self.summary_edit.setMaximumHeight(100)
        self.summary_edit.setEnabled(False)
        predict_layout.addRow("电影简介:", self.summary_edit)
        
        btn_layout = QHBoxLayout()
        
        self.do_predict_btn = QPushButton("开始预测")
        self.do_predict_btn.clicked.connect(self.do_prediction)
        btn_layout.addWidget(self.do_predict_btn)
        
        predict_layout.addRow(btn_layout)
        
        self.predict_result = QLabel("预测结果: --")
        self.predict_result.setFont(QFont("SimHei", 14, QFont.Bold))
        self.predict_result.setStyleSheet("color: blue;")
        predict_layout.addRow(self.predict_result)
        
        layout.addWidget(predict_group)
        
        info_group = QGroupBox("模型说明")
        info_layout = QVBoxLayout(info_group)
        
        info_text = QLabel('''
        <b>评分预测模型说明:</b><br><br>
        1. 使用 <b>随机森林回归(Random Forest Regression)</b> 算法<br>
        2. 特征包括: 年份、地区、评价人数、简介文本特征(TF-IDF)<br>
        3. 需先点击"训练评分预测模型"按钮训练模型<br>
        4. 支持两种预测模式: 选择现有电影或手动输入特征
        ''')
        info_text.setTextFormat(Qt.RichText)
        info_layout.addWidget(info_text)
        
        layout.addWidget(info_group)
        layout.addStretch()
        
        self.update_predict_movies()
    
    def refresh_movie_list(self):
        self.movie_combo.clear()
        for movie in ALL_MOVIES:
            self.movie_combo.addItem(f"{movie['title']} ({movie['year']})", movie)
        
        self.filter_movies("")
    
    def filter_movies(self, text):
        search_text = text.lower()
        current_index = self.movie_combo.currentIndex()
        
        self.movie_combo.clear()
        for movie in ALL_MOVIES:
            if search_text in movie['title'].lower():
                self.movie_combo.addItem(f"{movie['title']} ({movie['year']})", movie)
    
    def on_movie_selected(self, index):
        if index < 0:
            return
        
        movie = self.movie_combo.currentData()
        if not movie:
            return
        
        self.current_movie = movie
        
        database.add_view_history(CURRENT_USER['id'], movie['id'])
        
        info_text = f"""
电影名: {movie['title']}
年份: {movie['year']}
地区: {movie['region']}
评分: {movie['score']}
评价人数: {movie['num_of_ratings']}

电影简介:
{movie['summary']}
        """
        self.movie_info_text.setPlainText(info_text.strip())
        
        self.update_favorite_button()
        
        self.wordcloud_btn.setEnabled(True)
        self.rate_btn.setEnabled(True)
        self.favorite_btn.setEnabled(True)
        
        self.refresh_movie_ratings()
    
    def update_favorite_button(self):
        if not self.current_movie:
            return
        
        is_fav = database.is_favorite(CURRENT_USER['id'], self.current_movie['id'])
        self.favorite_btn.setText("取消收藏" if is_fav else "加入收藏")
    
    def toggle_favorite(self):
        if not self.current_movie:
            return
        
        is_fav = database.is_favorite(CURRENT_USER['id'], self.current_movie['id'])
        
        if is_fav:
            database.remove_from_favorites(CURRENT_USER['id'], self.current_movie['id'])
            QMessageBox.information(self, "成功", "已取消收藏！")
        else:
            database.add_to_favorites(CURRENT_USER['id'], self.current_movie['id'])
            QMessageBox.information(self, "成功", "已加入收藏！")
        
        self.update_favorite_button()
    
    def open_rate_dialog(self):
        if not self.current_movie:
            return
        
        dialog = RateDialog(self.current_movie, self)
        if dialog.exec_() == QDialog.Accepted:
            self.refresh_movie_ratings()
    
    def refresh_movie_ratings(self):
        if not self.current_movie:
            return
        
        ratings = database.get_movie_ratings(self.current_movie['id'])
        
        self.ratings_table.setRowCount(len(ratings))
        
        for row, rating in enumerate(ratings):
            self.ratings_table.setItem(row, 0, QTableWidgetItem(rating['nickname']))
            self.ratings_table.setItem(row, 1, QTableWidgetItem(f"{rating['rating']}"))
            
            comment = rating['comment'] or ""
            self.ratings_table.setItem(row, 2, QTableWidgetItem(comment[:30] + "..." if len(comment) > 30 else comment))
            
            try:
                dt = datetime.fromisoformat(rating['created_at'])
                time_str = dt.strftime("%Y-%m-%d %H:%M")
            except:
                time_str = rating['created_at']
            self.ratings_table.setItem(row, 3, QTableWidgetItem(time_str))
    
    def show_heatmap(self):
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        plt.figure(figsize=(4, 4))
        
        df = pd.DataFrame(ALL_MOVIES)
        df_numeric = df.drop(['title', 'region', 'summary'], axis=1, errors='ignore')
        df_numeric = df_numeric.rename(columns={'year': '年份', 'score': '评分', 'num_of_ratings': '评价人数'})
        df_corr = df_numeric.corr()
        
        sns.heatmap(df_corr, annot=True, cmap='coolwarm')
        plt.title('相关性矩阵热力图')
        
        folder_path = "heatmap"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "heatmap.png")
        plt.savefig(file_path)
        plt.clf()
        plt.close()
        
        pixmap = QPixmap(file_path)
        self.viz_label.setPixmap(pixmap.scaled(self.viz_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def show_wordcloud(self):
        if not self.current_movie:
            return
        
        import jieba
        from wordcloud import WordCloud, STOPWORDS
        
        movie = self.current_movie
        summary = movie['summary']
        word_list = jieba.lcut(summary)
        
        wordcloud = WordCloud(
            font_path=FONT_PATH,
            width=600,
            height=400,
            background_color="white",
            stopwords=STOPWORDS,
            repeat=True,
            max_words=32
        ).generate(" ".join(word_list))
        
        folder_path = "wordcloud"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, f"{movie['title']}.png")
        wordcloud.to_file(file_path)
        
        pixmap = QPixmap(file_path)
        self.viz_label.setPixmap(pixmap.scaled(self.viz_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def show_pie_chart(self):
        import matplotlib.pyplot as plt
        
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        rating_counts = {}
        for movie in ALL_MOVIES:
            rating = movie['score']
            if rating in rating_counts:
                rating_counts[rating] += 1
            else:
                rating_counts[rating] = 1
        
        labels = list(rating_counts.keys())
        counts = list(rating_counts.values())
        
        plt.figure(figsize=(4, 4))
        plt.pie(counts, labels=labels, autopct='%1.1f%%', startangle=90, pctdistance=0.85)
        plt.title('评分分布')
        
        folder_path = "pie_chart"
        os.makedirs(folder_path, exist_ok=True)
        file_path = os.path.join(folder_path, "pie_chart.png")
        plt.savefig(file_path)
        plt.clf()
        plt.close()
        
        pixmap = QPixmap(file_path)
        self.viz_label.setPixmap(pixmap.scaled(self.viz_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def refresh_favorites(self):
        favorites = database.get_user_favorites(CURRENT_USER['id'])
        
        self.favorites_table.setRowCount(len(favorites))
        
        for row, fav in enumerate(favorites):
            self.favorites_table.setItem(row, 0, QTableWidgetItem(fav['title']))
            self.favorites_table.setItem(row, 1, QTableWidgetItem(str(fav['year'])))
            self.favorites_table.setItem(row, 2, QTableWidgetItem(fav['region']))
            self.favorites_table.setItem(row, 3, QTableWidgetItem(f"{fav['score']}"))
            
            try:
                dt = datetime.fromisoformat(fav['favorited_at'])
                time_str = dt.strftime("%Y-%m-%d %H:%M")
            except:
                time_str = fav['favorited_at']
            self.favorites_table.setItem(row, 4, QTableWidgetItem(time_str))
            
            remove_btn = QPushButton("取消收藏")
            remove_btn.clicked.connect(lambda checked, fid=fav['id']: self.remove_favorite(fid))
            self.favorites_table.setCellWidget(row, 5, remove_btn)
    
    def filter_favorites(self, text):
        search_text = text.lower()
        favorites = database.get_user_favorites(CURRENT_USER['id'])
        
        filtered = [f for f in favorites if search_text in f['title'].lower()]
        
        self.favorites_table.setRowCount(len(filtered))
        
        for row, fav in enumerate(filtered):
            self.favorites_table.setItem(row, 0, QTableWidgetItem(fav['title']))
            self.favorites_table.setItem(row, 1, QTableWidgetItem(str(fav['year'])))
            self.favorites_table.setItem(row, 2, QTableWidgetItem(fav['region']))
            self.favorites_table.setItem(row, 3, QTableWidgetItem(f"{fav['score']}"))
            
            try:
                dt = datetime.fromisoformat(fav['favorited_at'])
                time_str = dt.strftime("%Y-%m-%d %H:%M")
            except:
                time_str = fav['favorited_at']
            self.favorites_table.setItem(row, 4, QTableWidgetItem(time_str))
            
            remove_btn = QPushButton("取消收藏")
            remove_btn.clicked.connect(lambda checked, fid=fav['id']: self.remove_favorite(fid))
            self.favorites_table.setCellWidget(row, 5, remove_btn)
    
    def remove_favorite(self, movie_id):
        database.remove_from_favorites(CURRENT_USER['id'], movie_id)
        self.refresh_favorites()
        QMessageBox.information(self, "成功", "已取消收藏！")
    
    def export_favorites(self):
        favorites = database.get_user_favorites(CURRENT_USER['id'])
        
        if not favorites:
            QMessageBox.warning(self, "提示", "收藏列表为空！")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出收藏列表", "", "Excel文件 (*.xlsx);;CSV文件 (*.csv)"
        )
        
        if not file_path:
            return
        
        df = pd.DataFrame(favorites)
        df = df.rename(columns={
            'title': '电影名',
            'year': '年份',
            'region': '地区',
            'score': '评分',
            'num_of_ratings': '评价人数',
            'summary': '简介',
            'favorited_at': '收藏时间'
        })
        
        if file_path.endswith('.xlsx'):
            df.to_excel(file_path, index=False)
        else:
            df.to_csv(file_path, index=False, encoding='utf-8-sig')
        
        QMessageBox.information(self, "成功", f"导出成功！\n文件: {file_path}")
    
    def refresh_user_ratings(self):
        ratings = database.get_user_ratings(CURRENT_USER['id'])
        
        self.user_ratings_table.setRowCount(len(ratings))
        
        for row, rating in enumerate(ratings):
            self.user_ratings_table.setItem(row, 0, QTableWidgetItem(rating['title']))
            self.user_ratings_table.setItem(row, 1, QTableWidgetItem(str(rating['year'])))
            self.user_ratings_table.setItem(row, 2, QTableWidgetItem(f"{rating['rating']}"))
            
            comment = rating['comment'] or ""
            self.user_ratings_table.setItem(row, 3, QTableWidgetItem(comment[:30] + "..." if len(comment) > 30 else comment))
            
            try:
                dt = datetime.fromisoformat(rating['rated_at'])
                time_str = dt.strftime("%Y-%m-%d %H:%M")
            except:
                time_str = rating['rated_at']
            self.user_ratings_table.setItem(row, 4, QTableWidgetItem(time_str))
            
            edit_btn = QPushButton("编辑")
            edit_btn.clicked.connect(lambda checked, mid=rating['movie_id']: self.edit_rating(mid))
            self.user_ratings_table.setCellWidget(row, 5, edit_btn)
    
    def edit_rating(self, movie_id):
        movie = database.get_movie_by_id(movie_id)
        if movie:
            dialog = RateDialog(movie, self)
            if dialog.exec_() == QDialog.Accepted:
                self.refresh_user_ratings()
    
    def refresh_history(self):
        history = database.get_user_view_history(CURRENT_USER['id'])
        
        self.history_table.setRowCount(len(history))
        
        for row, item in enumerate(history):
            self.history_table.setItem(row, 0, QTableWidgetItem(item['title']))
            self.history_table.setItem(row, 1, QTableWidgetItem(str(item['year'])))
            self.history_table.setItem(row, 2, QTableWidgetItem(item['region']))
            self.history_table.setItem(row, 3, QTableWidgetItem(f"{item['score']}"))
            
            try:
                dt = datetime.fromisoformat(item['viewed_at'])
                time_str = dt.strftime("%Y-%m-%d %H:%M")
            except:
                time_str = item['viewed_at']
            self.history_table.setItem(row, 4, QTableWidgetItem(time_str))
            
            view_btn = QPushButton("查看详情")
            view_btn.clicked.connect(lambda checked, mid=item['id']: self.jump_to_movie(mid))
            self.history_table.setCellWidget(row, 5, view_btn)
    
    def jump_to_movie(self, movie_id):
        for i in range(self.movie_combo.count()):
            movie = self.movie_combo.itemData(i)
            if movie and movie['id'] == movie_id:
                self.movie_combo.setCurrentIndex(i)
                self.tabs.setCurrentIndex(0)
                break
    
    def update_predict_movies(self):
        self.predict_movie_combo.clear()
        for movie in ALL_MOVIES:
            self.predict_movie_combo.addItem(f"{movie['title']} ({movie['year']})", movie)
    
    def switch_predict_mode(self, index):
        is_movie_mode = (index == 0)
        
        self.predict_movie_combo.setEnabled(is_movie_mode)
        self.year_spin.setEnabled(not is_movie_mode)
        self.region_combo.setEnabled(not is_movie_mode)
        self.ratings_spin.setEnabled(not is_movie_mode)
        self.summary_edit.setEnabled(not is_movie_mode)
    
    def train_prediction_model(self):
        self.train_status.setText("状态: 正在训练...")
        self.train_btn.setEnabled(False)
        QApplication.processEvents()
        
        model, message = rating_predictor.train_model()
        
        if model:
            self.train_status.setText(f"状态: {message}")
            QMessageBox.information(self, "成功", message)
        else:
            self.train_status.setText(f"状态: 训练失败 - {message}")
            QMessageBox.warning(self, "失败", message)
        
        self.train_btn.setEnabled(True)
    
    def do_prediction(self):
        if self.predict_mode.currentIndex() == 0:
            movie = self.predict_movie_combo.currentData()
            if not movie:
                QMessageBox.warning(self, "提示", "请选择一部电影！")
                return
            
            prediction, error = rating_predictor.predict_by_movie(movie['id'])
        else:
            year = self.year_spin.value()
            region = self.region_combo.currentText()
            num_ratings = self.ratings_spin.value()
            summary = self.summary_edit.toPlainText()
            
            if not summary:
                QMessageBox.warning(self, "提示", "请输入电影简介！")
                return
            
            prediction, error = rating_predictor.predict_rating(year, region, num_ratings, summary)
        
        if error:
            QMessageBox.warning(self, "错误", error)
            self.predict_result.setText("预测结果: 错误")
            return
        
        self.predict_result.setText(f"预测评分: {prediction} 分")
        QMessageBox.information(self, "预测结果", f"预测评分为: {prediction} 分")
    
    def open_profile(self):
        dialog = ProfileDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            global CURRENT_USER
            CURRENT_USER = database.get_user_by_id(CURRENT_USER['id'])
            self.setWindowTitle(f"影视分析系统 - 欢迎 {CURRENT_USER['nickname']}")
    
    def open_admin_panel(self):
        dialog = AdminPanelDialog(self)
        dialog.exec_()
        self.load_movies()
    
    def handle_logout(self):
        global CURRENT_USER
        CURRENT_USER = None
        self.close()


class RateDialog(QDialog):
    def __init__(self, movie, parent=None):
        super().__init__(parent)
        self.movie = movie
        self.setWindowTitle(f"评分 - {movie['title']}")
        self.setFixedSize(400, 350)
        self.init_ui()
        self.load_existing_rating()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        info_label = QLabel(f"电影: {self.movie['title']} ({self.movie['year']})")
        info_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(info_label)
        
        form_layout = QFormLayout()
        
        self.rating_spin = QDoubleSpinBox()
        self.rating_spin.setRange(0, 10)
        self.rating_spin.setSingleStep(0.5)
        self.rating_spin.setValue(5.0)
        self.rating_spin.setDecimals(1)
        form_layout.addRow("评分 (0-10):", self.rating_spin)
        
        self.comment_edit = QTextEdit()
        self.comment_edit.setPlaceholderText("输入你的评论...")
        self.comment_edit.setMaximumHeight(120)
        form_layout.addRow("评论:", self.comment_edit)
        
        layout.addLayout(form_layout)
        
        btn_layout = QHBoxLayout()
        
        self.save_btn = QPushButton("保存")
        self.save_btn.setMinimumHeight(40)
        self.save_btn.clicked.connect(self.save_rating)
        btn_layout.addWidget(self.save_btn)
        
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setMinimumHeight(40)
        self.cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self.cancel_btn)
        
        layout.addLayout(btn_layout)
    
    def load_existing_rating(self):
        existing = database.get_user_rating(CURRENT_USER['id'], self.movie['id'])
        if existing:
            self.rating_spin.setValue(existing['rating'])
            if existing['comment']:
                self.comment_edit.setPlainText(existing['comment'])
    
    def save_rating(self):
        rating = self.rating_spin.value()
        comment = self.comment_edit.toPlainText().strip()
        
        if rating < 0 or rating > 10:
            QMessageBox.warning(self, "提示", "评分必须在0-10之间！")
            return
        
        database.add_or_update_rating(
            CURRENT_USER['id'],
            self.movie['id'],
            rating,
            comment if comment else None
        )
        
        QMessageBox.information(self, "成功", "评分保存成功！")
        self.accept()


class ProfileDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("个人中心")
        self.setMinimumSize(500, 400)
        self.init_ui()
        self.load_profile()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        self.tabs = QTabWidget()
        
        profile_tab = QWidget()
        profile_layout = QFormLayout(profile_tab)
        
        self.username_label = QLabel()
        profile_layout.addRow("用户名:", self.username_label)
        
        self.role_label = QLabel()
        profile_layout.addRow("角色:", self.role_label)
        
        self.nickname_edit = QLineEdit()
        profile_layout.addRow("昵称:", self.nickname_edit)
        
        self.email_edit = QLineEdit()
        profile_layout.addRow("邮箱:", self.email_edit)
        
        self.created_label = QLabel()
        profile_layout.addRow("注册时间:", self.created_label)
        
        self.last_login_label = QLabel()
        profile_layout.addRow("最后登录:", self.last_login_label)
        
        save_btn = QPushButton("保存修改")
        save_btn.clicked.connect(self.save_profile)
        profile_layout.addRow(save_btn)
        
        self.tabs.addTab(profile_tab, "个人资料")
        
        stats_tab = QWidget()
        stats_layout = QVBoxLayout(stats_tab)
        
        stats_group = QGroupBox("数据统计")
        stats_form = QFormLayout(stats_group)
        
        self.fav_count_label = QLabel()
        stats_form.addRow("收藏电影数:", self.fav_count_label)
        
        self.rating_count_label = QLabel()
        stats_form.addRow("评分电影数:", self.rating_count_label)
        
        self.history_count_label = QLabel()
        stats_form.addRow("观影历史数:", self.history_count_label)
        
        stats_layout.addWidget(stats_group)
        
        recent_group = QGroupBox("最近活动")
        recent_layout = QVBoxLayout(recent_group)
        
        self.recent_text = QTextEdit()
        self.recent_text.setReadOnly(True)
        recent_layout.addWidget(self.recent_text)
        
        stats_layout.addWidget(recent_group)
        
        self.tabs.addTab(stats_tab, "数据统计")
        
        layout.addWidget(self.tabs)
        
        btn_layout = QHBoxLayout()
        
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)
        
        layout.addLayout(btn_layout)
    
    def load_profile(self):
        user = database.get_user_by_id(CURRENT_USER['id'])
        
        if user:
            self.username_label.setText(user['username'])
            self.role_label.setText("管理员" if user['role'] == 'admin' else "普通用户")
            self.nickname_edit.setText(user['nickname'] or "")
            self.email_edit.setText(user['email'] or "")
            
            try:
                created = datetime.fromisoformat(user['created_at'])
                self.created_label.setText(created.strftime("%Y-%m-%d %H:%M"))
            except:
                self.created_label.setText(user['created_at'] or "")
            
            if user['last_login']:
                try:
                    last = datetime.fromisoformat(user['last_login'])
                    self.last_login_label.setText(last.strftime("%Y-%m-%d %H:%M"))
                except:
                    self.last_login_label.setText(user['last_login'])
            else:
                self.last_login_label.setText("首次登录")
        
        favorites = database.get_user_favorites(CURRENT_USER['id'])
        ratings = database.get_user_ratings(CURRENT_USER['id'])
        history = database.get_user_view_history(CURRENT_USER['id'])
        
        self.fav_count_label.setText(str(len(favorites)))
        self.rating_count_label.setText(str(len(ratings)))
        self.history_count_label.setText(str(len(history)))
        
        recent_items = []
        
        for item in history[:3]:
            recent_items.append(f"[浏览] {item['title']} ({item['viewed_at'][:10]})")
        
        for item in ratings[:3]:
            recent_items.append(f"[评分] {item['title']} - {item['rating']}分 ({item['rated_at'][:10]})")
        
        for item in favorites[:3]:
            recent_items.append(f"[收藏] {item['title']} ({item['favorited_at'][:10]})")
        
        self.recent_text.setPlainText("\n".join(recent_items) if recent_items else "暂无活动记录")
    
    def save_profile(self):
        nickname = self.nickname_edit.text().strip()
        email = self.email_edit.text().strip()
        
        database.update_user_profile(
            CURRENT_USER['id'],
            nickname=nickname if nickname else None,
            email=email if email else None
        )
        
        QMessageBox.information(self, "成功", "资料更新成功！")
        self.accept()


class AdminPanelDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("管理面板")
        self.setMinimumSize(800, 600)
        self.init_ui()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        self.tabs = QTabWidget()
        
        users_tab = QWidget()
        users_layout = QVBoxLayout(users_tab)
        
        users_toolbar = QHBoxLayout()
        
        refresh_users_btn = QPushButton("刷新")
        refresh_users_btn.clicked.connect(self.refresh_users)
        users_toolbar.addWidget(refresh_users_btn)
        
        users_toolbar.addStretch()
        
        users_layout.addLayout(users_toolbar)
        
        self.users_table = QTableWidget()
        self.users_table.setColumnCount(7)
        self.users_table.setHorizontalHeaderLabels(
            ["ID", "用户名", "昵称", "角色", "邮箱", "注册时间", "操作"]
        )
        self.users_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        users_layout.addWidget(self.users_table)
        
        self.tabs.addTab(users_tab, "用户管理")
        
        movies_tab = QWidget()
        movies_layout = QVBoxLayout(movies_tab)
        
        movies_toolbar = QHBoxLayout()
        
        add_movie_btn = QPushButton("添加电影")
        add_movie_btn.clicked.connect(self.add_movie_dialog)
        movies_toolbar.addWidget(add_movie_btn)
        
        refresh_movies_btn = QPushButton("刷新")
        refresh_movies_btn.clicked.connect(self.refresh_movies_table)
        movies_toolbar.addWidget(refresh_movies_btn)
        
        movies_toolbar.addStretch()
        
        movies_layout.addLayout(movies_toolbar)
        
        self.movies_admin_table = QTableWidget()
        self.movies_admin_table.setColumnCount(8)
        self.movies_admin_table.setHorizontalHeaderLabels(
            ["ID", "电影名", "年份", "地区", "评分", "评价人数", "简介", "操作"]
        )
        self.movies_admin_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        movies_layout.addWidget(self.movies_admin_table)
        
        self.tabs.addTab(movies_tab, "电影管理")
        
        layout.addWidget(self.tabs)
        
        btn_layout = QHBoxLayout()
        
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)
        
        layout.addLayout(btn_layout)
        
        self.refresh_users()
        self.refresh_movies_table()
    
    def refresh_users(self):
        users = database.get_all_users()
        
        self.users_table.setRowCount(len(users))
        
        for row, user in enumerate(users):
            self.users_table.setItem(row, 0, QTableWidgetItem(str(user['id'])))
            self.users_table.setItem(row, 1, QTableWidgetItem(user['username']))
            self.users_table.setItem(row, 2, QTableWidgetItem(user['nickname'] or ""))
            self.users_table.setItem(row, 3, QTableWidgetItem("管理员" if user['role'] == 'admin' else "普通用户"))
            self.users_table.setItem(row, 4, QTableWidgetItem(user['email'] or ""))
            
            try:
                created = datetime.fromisoformat(user['created_at'])
                time_str = created.strftime("%Y-%m-%d")
            except:
                time_str = user['created_at'] or ""
            self.users_table.setItem(row, 5, QTableWidgetItem(time_str))
            
            if user['role'] != 'admin':
                delete_btn = QPushButton("删除")
                delete_btn.clicked.connect(lambda checked, uid=user['id']: self.delete_user(uid))
                self.users_table.setCellWidget(row, 6, delete_btn)
    
    def delete_user(self, user_id):
        reply = QMessageBox.question(
            self, "确认", "确定要删除该用户吗？此操作不可恢复！",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            database.delete_user(user_id)
            self.refresh_users()
            QMessageBox.information(self, "成功", "用户已删除！")
    
    def refresh_movies_table(self):
        movies = database.get_all_movies()
        
        self.movies_admin_table.setRowCount(len(movies))
        
        for row, movie in enumerate(movies):
            self.movies_admin_table.setItem(row, 0, QTableWidgetItem(str(movie['id'])))
            self.movies_admin_table.setItem(row, 1, QTableWidgetItem(movie['title']))
            self.movies_admin_table.setItem(row, 2, QTableWidgetItem(str(movie['year'])))
            self.movies_admin_table.setItem(row, 3, QTableWidgetItem(movie['region']))
            self.movies_admin_table.setItem(row, 4, QTableWidgetItem(f"{movie['score']}"))
            self.movies_admin_table.setItem(row, 5, QTableWidgetItem(str(movie['num_of_ratings'])))
            
            summary = movie['summary'] or ""
            self.movies_admin_table.setItem(row, 6, QTableWidgetItem(summary[:20] + "..." if len(summary) > 20 else summary))
            
            btn_widget = QWidget()
            btn_layout = QHBoxLayout(btn_widget)
            btn_layout.setContentsMargins(0, 0, 0, 0)
            
            edit_btn = QPushButton("编辑")
            edit_btn.clicked.connect(lambda checked, mid=movie['id']: self.edit_movie_dialog(mid))
            btn_layout.addWidget(edit_btn)
            
            delete_btn = QPushButton("删除")
            delete_btn.clicked.connect(lambda checked, mid=movie['id']: self.delete_movie(mid))
            btn_layout.addWidget(delete_btn)
            
            self.movies_admin_table.setCellWidget(row, 7, btn_widget)
    
    def add_movie_dialog(self):
        dialog = MovieEditDialog(None, self)
        if dialog.exec_() == QDialog.Accepted:
            self.refresh_movies_table()
    
    def edit_movie_dialog(self, movie_id):
        movie = database.get_movie_by_id(movie_id)
        if movie:
            dialog = MovieEditDialog(movie, self)
            if dialog.exec_() == QDialog.Accepted:
                self.refresh_movies_table()
    
    def delete_movie(self, movie_id):
        reply = QMessageBox.question(
            self, "确认", "确定要删除该电影吗？",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            database.delete_movie(movie_id)
            self.refresh_movies_table()
            QMessageBox.information(self, "成功", "电影已删除！")


class MovieEditDialog(QDialog):
    def __init__(self, movie=None, parent=None):
        super().__init__(parent)
        self.movie = movie
        self.setWindowTitle("编辑电影" if movie else "添加电影")
        self.setFixedSize(450, 400)
        self.init_ui()
    
    def init_ui(self):
        layout = QFormLayout(self)
        
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("电影名")
        layout.addRow("电影名:", self.title_edit)
        
        self.year_spin = QSpinBox()
        self.year_spin.setRange(1900, 2030)
        self.year_spin.setValue(2020)
        layout.addRow("年份:", self.year_spin)
        
        self.region_edit = QLineEdit()
        self.region_edit.setPlaceholderText("地区")
        layout.addRow("地区:", self.region_edit)
        
        self.score_spin = QDoubleSpinBox()
        self.score_spin.setRange(0, 10)
        self.score_spin.setSingleStep(0.1)
        self.score_spin.setValue(7.0)
        layout.addRow("评分:", self.score_spin)
        
        self.ratings_spin = QSpinBox()
        self.ratings_spin.setRange(0, 1000000)
        self.ratings_spin.setValue(1000)
        layout.addRow("评价人数:", self.ratings_spin)
        
        self.summary_edit = QTextEdit()
        self.summary_edit.setPlaceholderText("电影简介")
        self.summary_edit.setMaximumHeight(100)
        layout.addRow("简介:", self.summary_edit)
        
        btn_layout = QHBoxLayout()
        
        save_btn = QPushButton("保存")
        save_btn.clicked.connect(self.save_movie)
        btn_layout.addWidget(save_btn)
        
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        
        layout.addRow(btn_layout)
        
        if self.movie:
            self.title_edit.setText(self.movie['title'])
            self.year_spin.setValue(self.movie['year'])
            self.region_edit.setText(self.movie['region'])
            self.score_spin.setValue(self.movie['score'])
            self.ratings_spin.setValue(self.movie['num_of_ratings'])
            self.summary_edit.setPlainText(self.movie['summary'] or "")
    
    def save_movie(self):
        title = self.title_edit.text().strip()
        year = self.year_spin.value()
        region = self.region_edit.text().strip()
        score = self.score_spin.value()
        num_ratings = self.ratings_spin.value()
        summary = self.summary_edit.toPlainText().strip()
        
        if not title:
            QMessageBox.warning(self, "提示", "电影名不能为空！")
            return
        
        if self.movie:
            database.update_movie(
                self.movie['id'],
                title=title,
                year=year,
                region=region,
                score=score,
                num_of_ratings=num_ratings,
                summary=summary
            )
        else:
            database.add_movie(title, year, region, score, num_ratings, summary)
        
        QMessageBox.information(self, "成功", "电影保存成功！")
        self.accept()


def generate_sample_data():
    sample_movies = [
        ("肖申克的救赎", 1994, "美国", 9.7, 2345678, "一个被冤枉的银行家在肖申克监狱中寻找希望与救赎的故事。"),
        ("霸王别姬", 1993, "中国大陆", 9.6, 1234567, "讲述了两个京剧演员跨越半个世纪的悲欢离合。"),
        ("阿甘正传", 1994, "美国", 9.5, 1876543, "一个智商只有75的男人，却经历了美国历史上最重要的时刻。"),
        ("泰坦尼克号", 1997, "美国", 9.4, 1567890, "在注定沉没的巨轮上，一段跨越阶级的爱情故事。"),
        ("千与千寻", 2001, "日本", 9.4, 1456789, "少女千寻意外进入神灵世界，为了救父母开始了奇幻冒险。"),
        ("星际穿越", 2014, "美国", 9.4, 1345678, "在未来地球即将毁灭之际，一队探险家穿越虫洞寻找人类新家园。"),
        ("盗梦空间", 2010, "美国", 9.3, 1678901, "道姆·柯布是一位经验老道的窃贼，他在梦境中偷取别人的秘密。"),
        ("楚门的世界", 1998, "美国", 9.3, 1123456, "楚门从出生起就生活在一个巨大的真人秀节目中，直到他开始怀疑。"),
        ("辛德勒的名单", 1993, "美国", 9.5, 987654, "德国商人奥斯卡·辛德勒在二战中拯救了一千多名犹太人的生命。"),
        ("美丽人生", 1997, "意大利", 9.5, 1098765, "犹太父亲用美丽的谎言保护儿子在纳粹集中营中度过童年。")
    ]
    
    existing_movies = database.get_all_movies()
    if len(existing_movies) < 5:
        for movie_data in sample_movies:
            database.add_movie(*movie_data)
    
    sample_users = [
        ("张三", "123456", "user", "张小明", "zhangsan@example.com"),
        ("李四", "123456", "user", "李华", "lisi@example.com"),
        ("王五", "123456", "user", "王小明", "wangwu@example.com"),
        ("赵六", "123456", "user", "赵小红", "zhaoliu@example.com")
    ]
    
    for username, password, role, nickname, email in sample_users:
        user = database.verify_user(username, password)
        if not user:
            database.create_user(username, password, role, nickname, email)
    
    movies = database.get_all_movies()
    users = [u for u in database.get_all_users() if u['role'] == 'user']
    
    if users and movies:
        import random
        from datetime import datetime, timedelta
        
        for i, user in enumerate(users[:4]):
            user_id = user['id']
            user_movies = random.sample(movies, min(5, len(movies)))
            
            for j, movie in enumerate(user_movies):
                days_ago = random.randint(1, 30)
                view_time = (datetime.now() - timedelta(days=days_ago)).isoformat()
                
                conn = database.sqlite3.connect(database.DB_PATH)
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO view_history (user_id, movie_id, viewed_at)
                    VALUES (?, ?, ?)
                ''', (user_id, movie['id'], view_time))
                conn.commit()
                conn.close()
            
            fav_movies = random.sample(user_movies, min(3, len(user_movies)))
            for movie in fav_movies:
                database.add_to_favorites(user_id, movie['id'])
            
            rate_movies = random.sample(user_movies, min(3, len(user_movies)))
            for movie in rate_movies:
                rating = round(random.uniform(6.0, 10.0), 1)
                comments = [
                    "非常棒的电影，推荐！",
                    "剧情很精彩，演员演技在线。",
                    "值得一看的好片。",
                    "画面精美，配乐动人。",
                    "故事感人，引人深思。"
                ]
                comment = random.choice(comments) if random.random() > 0.3 else None
                database.add_or_update_rating(user_id, movie['id'], rating, comment)


def main():
    database.init_database()
    database.init_admin_user()
    
    if not os.path.exists(database.CSV_PATH):
        sample_csv = """电影名,年份,地区,评分,评价人数,电影简介
肖申克的救赎,1994,美国,9.7,2345678,一个被冤枉的银行家在肖申克监狱中寻找希望与救赎的故事。
霸王别姬,1993,中国大陆,9.6,1234567,讲述了两个京剧演员跨越半个世纪的悲欢离合。
阿甘正传,1994,美国,9.5,1876543,一个智商只有75的男人，却经历了美国历史上最重要的时刻。
泰坦尼克号,1997,美国,9.4,1567890,在注定沉没的巨轮上，一段跨越阶级的爱情故事。
千与千寻,2001,日本,9.4,1456789,少女千寻意外进入神灵世界，为了救父母开始了奇幻冒险。
星际穿越,2014,美国,9.4,1345678,在未来地球即将毁灭之际，一队探险家穿越虫洞寻找人类新家园。
盗梦空间,2010,美国,9.3,1678901,道姆·柯布是一位经验老道的窃贼，他在梦境中偷取别人的秘密。
楚门的世界,1998,美国,9.3,1123456,楚门从出生起就生活在一个巨大的真人秀节目中，直到他开始怀疑。
辛德勒的名单,1993,美国,9.5,987654,德国商人奥斯卡·辛德勒在二战中拯救了一千多名犹太人的生命。
美丽人生,1997,意大利,9.5,1098765,犹太父亲用美丽的谎言保护儿子在纳粹集中营中度过童年。"""
        
        os.makedirs(database.DATA_DIR, exist_ok=True)
        with open(database.CSV_PATH, 'w', encoding='UTF-8') as f:
            f.write(sample_csv)
    
    database.import_movies_from_csv()
    
    generate_sample_data()
    
    app = QApplication(sys.argv)
    
    global CURRENT_USER
    
    while True:
        login_dialog = LoginDialog()
        if login_dialog.exec_() == QDialog.Accepted:
            main_window = UserMainWindow()
            main_window.show()
            app.exec_()
        else:
            break
    
    sys.exit(0)


if __name__ == "__main__":
    main()
