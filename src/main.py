import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.classifier import TraditionalClassifier, LSTMClassifier
from src.visualizer import ResultVisualizer
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings('ignore')

# 设置环境变量，减少TensorFlow日志输出
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


def ensure_dirs():
    """确保必要的目录存在"""
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)


def main():
    ensure_dirs()
    viz = ResultVisualizer()

    # ==================== 1. 加载数据 ====================
    print("=" * 50)
    print("1. 正在加载数据...")
    data_path = r'E:\OneDrive\桌面\PY大数据\weibo emotional analyse\data\weibo_senti.csv'
    if not os.path.exists(data_path):
        print(f"错误：数据集文件 {data_path} 不存在！")
        print("请先运行 python download_data.py 下载数据集。")
        return
    df = pd.read_csv(data_path, encoding='utf-8')
    print(f"数据集大小: {len(df)}")

    # ==================== 2. 数据预处理 ====================
    print("\n" + "=" * 50)
    print("2. 正在进行文本预处理...")
    processor = TextPreprocessor('data/stopwords.txt')
    df['cleaned'] = df['review'].apply(processor.preprocess)
    # 过滤掉预处理后为空的样本
    df = df[df['cleaned'].str.len() > 0]
    print(f"预处理后样本数: {len(df)}")

    # 查看预处理样例
    print("\n预处理样例：")
    for i in range(min(3, len(df))):
        print(f"原始: {df.iloc[i]['review']}")
        print(f"处理后: {df.iloc[i]['cleaned']}\n")

    # ==================== 3. 划分训练集和测试集 ====================
    print("=" * 50)
    print("3. 划分训练集/测试集...")
    # 转换为 numpy 数组，避免 ArrowDtype 导致的索引错误
    X = df['cleaned'].to_numpy()  # 或 np.array(df['cleaned'])
    y = df['label'].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")

    # ==================== 4. 特征提取 (TF-IDF) ====================
    print("\n" + "=" * 50)
    print("4. 提取TF-IDF特征...")
    fe = FeatureExtractor(method='tfidf', max_features=5000)
    fe.fit_tfidf(X_train)
    X_train_tfidf = fe.transform_tfidf(X_train)
    X_test_tfidf = fe.transform_tfidf(X_test)
    print(f"特征维度: {X_train_tfidf.shape[1]}")

    # ==================== 5. 训练传统机器学习模型 ====================
    results = {}

    # 朴素贝叶斯
    print("\n" + "=" * 50)
    print("5.1 训练朴素贝叶斯模型...")
    nb = TraditionalClassifier('nb')
    nb.train(X_train_tfidf, y_train)
    acc_nb, _ = nb.evaluate(X_test_tfidf, y_test)
    results['朴素贝叶斯'] = acc_nb
    nb.save('models/nb_model.pkl')

    # 逻辑回归
    print("\n" + "=" * 50)
    print("5.2 训练逻辑回归模型...")
    lr = TraditionalClassifier('lr')
    lr.train(X_train_tfidf, y_train)
    acc_lr, _ = lr.evaluate(X_test_tfidf, y_test)
    results['逻辑回归'] = acc_lr
    lr.save('models/lr_model.pkl')

    # SVM
    print("\n" + "=" * 50)
    print("5.3 训练SVM模型...")
    svm = TraditionalClassifier('svm')
    svm.train(X_train_tfidf, y_train)
    acc_svm, y_pred_svm = svm.evaluate(X_test_tfidf, y_test)
    results['SVM'] = acc_svm
    svm.save('models/svm_model.pkl')

    # ==================== 6. 训练LSTM模型 ====================
    print("\n" + "=" * 50)
    print("6. 训练LSTM深度学习模型...")
    train_lstm = input("是否训练LSTM模型？(y/n，默认为y): ").strip().lower()
    if train_lstm != 'n':
        lstm = LSTMClassifier(max_words=10000, max_len=100)
        lstm.fit_tokenizer(X_train)  # 注意这里用的是清洗后但未向量化的文本
        X_train_seq = lstm.prepare_text(X_train)
        X_test_seq = lstm.prepare_text(X_test)
        lstm.build_model()
        lstm.train(X_train_seq, y_train, X_test_seq, y_test, epochs=15, batch_size=64)
        acc_lstm, y_pred_lstm = lstm.evaluate(X_test_seq, y_test)
        results['LSTM'] = acc_lstm
        lstm.save('models/lstm_model.h5')
    else:
        print("已跳过LSTM训练。")
        y_pred_lstm = None

    # ==================== 7. 模型性能对比可视化 ====================
    print("\n" + "=" * 50)
    print("7. 模型性能对比")
    for name, acc in results.items():
        print(f"{name}: {acc:.4f}")

    viz.plot_model_comparison(results, save_path='results/model_comparison.png')

    # 混淆矩阵（以SVM为例）
    print("\n生成SVM混淆矩阵...")
    viz.plot_confusion_matrix(y_test, y_pred_svm, save_path='results/svm_confusion.png')

    # 情感分布
    print("生成情感分布图...")
    viz.plot_sentiment_distribution(y, save_path='results/sentiment_distribution.png')

    # 词云（分别展示正面和负面）
    print("生成词云...")
    positive_texts = df[df['label'] == 1]['cleaned'].tolist()
    negative_texts = df[df['label'] == 0]['cleaned'].tolist()
    viz.generate_wordcloud(positive_texts, save_path='results/positive_wordcloud.png', title='正面评论词云')
    viz.generate_wordcloud(negative_texts, save_path='results/negative_wordcloud.png', title='负面评论词云')

    # ==================== 8. 交互式预测 ====================
    print("\n" + "=" * 50)
    print("8. 交互式预测模式")
    print("使用SVM模型进行单条评论预测（输入 'quit' 退出）")
    while True:
        comment = input("\n请输入评论: ").strip()
        if comment.lower() == 'quit':
            break
        if not comment:
            continue
        cleaned = processor.preprocess(comment)
        vec = fe.transform_tfidf([cleaned])
        pred = svm.model.predict(vec)[0]
        sentiment = "正面" if pred == 1 else "负面"
        # 尝试获取概率（如果模型支持）
        if hasattr(svm.model, 'predict_proba'):
            proba = svm.model.predict_proba(vec)[0]
            confidence = proba[pred]
        else:
            # SVM决策函数
            decision = svm.model.decision_function(vec)[0]
            confidence = 1 / (1 + np.exp(-decision))  # Sigmoid近似概率
        print(f"预测结果: {sentiment} (置信度: {confidence:.2f})")

    print("\n系统运行结束，所有结果已保存至 results/ 目录。")


if __name__ == "__main__":
    main()