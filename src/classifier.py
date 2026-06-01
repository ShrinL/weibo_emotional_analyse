from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import numpy as np
import pickle
from typing import Tuple


class TraditionalClassifier:
    """传统机器学习分类器（朴素贝叶斯、SVM、逻辑回归）"""

    def __init__(self, model_type='svm'):
        self.model_type = model_type
        self.model = None
        self.param_grid = {
            'svm': {'C': [0.1, 1, 10]},
            'nb': {'alpha': [0.1, 1.0, 10.0]},
            'lr': {'C': [0.1, 1, 10], 'max_iter': [1000]}
        }

    def build_model(self):
        """构建基础模型（默认参数）"""
        if self.model_type == 'svm':
            self.model = LinearSVC(C=1, max_iter=5000, random_state=42)
        elif self.model_type == 'nb':
            self.model = MultinomialNB(alpha=1.0)
        elif self.model_type == 'lr':
            self.model = LogisticRegression(C=1, max_iter=1000, solver='lbfgs')
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        return self

    def tune_hyperparams(self, X, y, cv=5):
        """使用网格搜索进行超参数调优"""
        base_model = {
            'svm': LinearSVC(max_iter=5000, random_state=42),
            'nb': MultinomialNB(),
            'lr': LogisticRegression(max_iter=1000, solver='lbfgs')
        }[self.model_type]

        grid = GridSearchCV(
            base_model,
            self.param_grid[self.model_type],
            cv=cv,
            scoring='f1',
            n_jobs=-1
        )
        grid.fit(X, y)
        self.model = grid.best_estimator_
        print(f"最佳参数: {grid.best_params_}")
        return self

    def train(self, X_train, y_train):
        """训练模型"""
        if self.model is None:
            self.build_model()
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X):
        """返回预测类别"""
        return self.model.predict(X)

    def predict_proba(self, X):
        """返回预测概率（部分模型不支持）"""
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            # SVM默认输出决策函数，可转换为概率估算
            from sklearn.calibration import CalibratedClassifierCV
            print("当前模型不支持概率输出，将使用校准后的概率。")
            calibrated = CalibratedClassifierCV(self.model, cv=5)
            calibrated.fit(X, self.model._label)  # 仅用于演示
            return calibrated.predict_proba(X)

    def evaluate(self, X_test, y_test):
        """评估模型并打印报告"""
        y_pred = self.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"准确率: {acc:.4f}")
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=['负面', '正面']))
        print("\n混淆矩阵:")
        print(confusion_matrix(y_test, y_pred))
        return acc, y_pred

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)

    def load(self, path: str):
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
        return self


class LSTMClassifier:
    """基于双向LSTM的深度学习分类器"""

    def __init__(self, max_words=10000, max_len=100, embedding_dim=128):
        self.max_words = max_words
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
        self.model = None

    def prepare_text(self, texts: list):
        """文本序列化并填充"""
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded = pad_sequences(sequences, maxlen=self.max_len, padding='post', truncating='post')
        return padded

    def fit_tokenizer(self, texts: list):
        """训练分词器"""
        self.tokenizer.fit_on_texts(texts)
        return self

    def build_model(self, embedding_matrix=None):
        """构建双向LSTM网络"""
        model = Sequential([
            Embedding(
                input_dim=self.max_words,
                output_dim=self.embedding_dim,
                input_length=self.max_len,
                weights=[embedding_matrix] if embedding_matrix is not None else None,
                trainable=False if embedding_matrix is not None else True
            ),
            Bidirectional(LSTM(128, return_sequences=True)),
            Dropout(0.5),
            Bidirectional(LSTM(64)),
            Dropout(0.5),
            Dense(32, activation='relu'),
            Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        self.model = model
        return self

    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=20, batch_size=64):
        """训练模型（包含早停和模型保存）"""
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            ModelCheckpoint('best_lstm.h5', monitor='val_loss', save_best_only=True)
        ]

        validation_data = (X_val, y_val) if X_val is not None else None

        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        return history

    def predict(self, X):
        """返回预测类别（0或1）"""
        probs = self.model.predict(X)
        return (probs > 0.5).astype(int).flatten()

    def predict_proba(self, X):
        """返回预测概率"""
        return self.model.predict(X).flatten()

    def evaluate(self, X_test, y_test):
        """评估模型并打印报告"""
        loss, acc = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"测试损失: {loss:.4f}, 准确率: {acc:.4f}")
        y_pred = self.predict(X_test)
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=['负面', '正面']))
        return acc, y_pred

    def save(self, path: str):
        """保存模型和分词器"""
        self.model.save(path)
        with open(path.replace('.h5', '_tokenizer.pkl'), 'wb') as f:
            pickle.dump(self.tokenizer, f)

    def load(self, path: str):
        """加载模型和分词器"""
        self.model = tf.keras.models.load_model(path)
        with open(path.replace('.h5', '_tokenizer.pkl'), 'rb') as f:
            self.tokenizer = pickle.load(f)
        return self