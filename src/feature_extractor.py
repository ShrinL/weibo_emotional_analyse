from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec
import numpy as np
import pickle
from typing import List


class FeatureExtractor:
    def __init__(self, method='tfidf', max_features=5000):
        self.method = method
        self.max_features = max_features
        self.vectorizer = None  # TF-IDF向量器
        self.w2v_model = None  # Word2Vec模型

    def fit_tfidf(self, texts: List[str]):
        """训练TF-IDF向量器"""
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),  # 一元词和二元词
            min_df=2,  # 忽略出现次数少于2的词
            max_df=0.95,  # 忽略出现在95%以上文档的词
            sublinear_tf=True  # 使用1+log(tf)
        )
        self.vectorizer.fit(texts)
        return self

    def transform_tfidf(self, texts: List[str]):
        """将文本转换为TF-IDF特征矩阵"""
        if self.vectorizer is None:
            raise ValueError("TF-IDF vectorizer not fitted yet")
        return self.vectorizer.transform(texts)

    def fit_word2vec(self, tokenized_texts: List[List[str]], vector_size=100):
        """训练Word2Vec模型（输入为分词后的列表）"""
        self.w2v_model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=vector_size,
            window=5,
            min_count=3,
            workers=4,
            sg=1,  # Skip-gram
            epochs=10
        )
        return self

    def transform_word2vec(self, tokenized_texts: List[List[str]]) -> np.ndarray:
        """使用Word2Vec生成文档向量（词向量平均）"""
        if self.w2v_model is None:
            raise ValueError("Word2Vec model not fitted yet")

        vectors = []
        for words in tokenized_texts:
            word_vecs = [self.w2v_model.wv[w] for w in words if w in self.w2v_model.wv]
            if len(word_vecs) == 0:
                vec = np.zeros(self.w2v_model.vector_size)
            else:
                vec = np.mean(word_vecs, axis=0)
            vectors.append(vec)
        return np.array(vectors)

    def save(self, path: str):
        """保存特征提取器对象"""
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str):
        """加载特征提取器对象"""
        with open(path, 'rb') as f:
            return pickle.load(f)