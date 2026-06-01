import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix


class ResultVisualizer:
    def __init__(self, style='seaborn-v0_8'):
        plt.style.use(style)
        sns.set_palette("husl")

    def plot_sentiment_distribution(self, labels: list, save_path=None):
        """绘制情感分布图"""
        counts = pd.Series(labels).value_counts()
        colors = ['#FF6B6B', '#4ECDC4']
        labels_map = {0: '负面', 1: '正面'}

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # 饼图
        ax1.pie(counts.values, labels=[labels_map.get(i, str(i)) for i in counts.index],
                autopct='%1.1f%%', colors=colors, startangle=90)
        ax1.set_title('Sentiment Distribution (Pie)')

        # 柱状图
        ax2.bar([labels_map.get(i, str(i)) for i in counts.index], counts.values, color=colors)
        ax2.set_title('Sentiment Distribution (Bar)')
        ax2.set_ylabel('Count')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """绘制混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['负面', '正面'],
                    yticklabels=['负面', '正面'])
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title('Confusion Matrix')
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def generate_wordcloud(self, texts, save_path=None, title='词云'):
        """生成词云"""
        text = ' '.join(texts)
        wc = WordCloud(
            font_path='simhei.ttf',  # 中文字体
            width=1000,
            height=800,
            background_color='white',
            max_words=200
        ).generate(text)

        plt.figure(figsize=(12, 8))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title(title)
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    def plot_model_comparison(self, results_dict, save_path=None):
        """绘制模型准确率对比柱状图"""
        models = list(results_dict.keys())
        values = list(results_dict.values())
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, values, color=colors[:len(models)])
        plt.ylabel('准确率')
        plt.title('模型性能对比')
        plt.ylim(0.7, 1.0)
        for bar, acc in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.4f}', ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()