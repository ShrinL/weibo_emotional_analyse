import re
import jieba
import pandas as pd
from typing import List


class TextPreprocessor:
    def __init__(self, stopwords_path: str):
        """初始化预处理器，加载停用词表"""
        self.stopwords = self._load_stopwords(stopwords_path)
        jieba.initialize()

    def _load_stopwords(self, path: str) -> set:
        """从文件加载停用词表，每行一个词"""
        with open(path, 'r', encoding='utf-8') as f:
            return set(line.strip() for line in f if line.strip())

    def clean_text(self, text: str) -> str:
        """文本清洗：去除URL、特殊字符、规范化重复字符等"""
        if not isinstance(text, str):
            return ""
        # 去除URL
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        # 去除Email
        text = re.sub(r'\S+@\S+', '', text)
        # 去除HTML标签
        text = re.sub(r'<[^>]+>', '', text)
        # 保留@用户，统一替换为特殊标记
        text = re.sub(r'@[\w\-]+', '[AT_USER]', text)
        # 保留表情符号 [xxx]
        # 移除标点及其他特殊字符，保留中文、英文、数字和基本标点
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？、；：""''（）【】《》]', ' ', text)
        # 归一化空白字符
        text = re.sub(r'\s+', ' ', text).strip()
        # 归一化连续重复字符（如"！！！！" -> "!!!"）
        text = re.sub(r'(.)\1{3,}', r'\1\1\1', text)
        return text

    def segment(self, text: str) -> List[str]:
        """分词并过滤停用词和单字词"""
        words = jieba.lcut(text)
        # 过滤停用词及长度小于2的词
        return [w for w in words if w not in self.stopwords and len(w) > 1]

    def preprocess(self, text: str) -> str:
        """完整预处理流程：清洗 -> 分词 -> 去停用词 -> 拼接为字符串"""
        cleaned = self.clean_text(text)
        words = self.segment(cleaned)
        return ' '.join(words)


if __name__ == "__main__":
    processor = TextPreprocessor('../data/stopwords.txt')
    sample = "这部电影真的太棒了！！！强烈推荐@好友 来看[开心] https://t.cn/xxx"
    result = processor.preprocess(sample)
    print(f"原始: {sample}")
    print(f"处理后: {result}")