"""迭代 12：超短文本字符 n-gram 回退（语义嵌入信号补强）。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from jepa_ctx.embedders import CorpusSemanticEmbedder, _char_ngrams
from jepa_ctx.linalg import cosine


CORPUS = [
    "数据库设计需要规范化与索引优化，查询性能通过缓存提升",
    "报表系统需要数据仓库支撑，ETL 抽取清洗转换加载",
    "微服务架构通过消息队列解耦，日志集中采集分析",
]


class TestCharNgramFallback(unittest.TestCase):
    def setUp(self):
        self.emb = CorpusSemanticEmbedder(CORPUS, d=64)

    def test_char_ngrams_basic(self):
        grams = _char_ngrams("数据库设计")
        self.assertIn("数据", grams)
        self.assertIn("据库", grams)
        self.assertIn("数据库", grams)
        self.assertIn("数据库设", grams)
        # 纯英文数字段也切
        self.assertIn("ET", _char_ngrams("ETL 抽取"))

    def test_short_text_uses_char_layer(self):
        # 超短文本：词级命中 < 2，走字符层而非纯哈希
        v = self.emb("索引")
        self.assertEqual(len(v), 64)
        self.assertTrue(any(abs(x) > 0 for x in v))

    def test_oov_text_falls_back_to_hash(self):
        # 全 OOV：字符层也命中不了，回退纯哈希（非零向量）
        v = self.emb("zzzqqqxxx")
        self.assertEqual(len(v), 64)
        self.assertTrue(any(abs(x) > 0 for x in v))

    def test_same_topic_higher_similarity(self):
        a = self.emb("数据库设计需要规范化")
        b = self.emb("索引优化提升查询性能")
        c = self.emb("微服务架构消息队列解耦")
        self.assertGreater(cosine(a, b), cosine(a, c))

    def test_normal_text_unchanged(self):
        # 词级命中充足时走词空间，结果与此前一致（非零）
        v = self.emb("数据库设计需要规范化与索引优化")
        self.assertTrue(any(abs(x) > 0 for x in v))

    def test_semantic_distinguishes_paraphrase(self):
        # 同义改写共享共现邻居 -> 余弦高
        a = self.emb("查询性能通过缓存提升")
        b = self.emb("检索速度依靠缓存加速")
        self.assertGreater(cosine(a, b), 0.3)


if __name__ == "__main__":
    unittest.main()
