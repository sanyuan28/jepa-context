"""迭代 18：CLI stdin 通道（宿主内嵌接入用）。

背景
----
螣蛇（AegisAgent）内核把 jepa-context 当上下文守卫用：每轮把会话设定切块后，
通过管道喂给 `jepa_ctx.cli pack --items -`，读回 JSON 做硬约束保护 + 去重。
`--items` 原本只接受文件路径，每次调用都要落一个临时文件 —— 内核里是热路径，
所以补了 `-` = stdin。

本组测试锁住三件事：
  1. `_load_lines("-")` 从 stdin 读、按行去空；
  2. `pack --items -` 端到端可用，且 selected_ids 与文件模式一致；
  3. 空 stdin 不炸（返回空选中集，由桥接层判定「无可压内容」原样下发）。
"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jepa_ctx.cli import _load_lines  # noqa: E402

BLOCKS = [
    "你是螣蛇，全场景 AI 职场智能体。必须用中文回答。",
    "长期记忆 1：用户偏好简体中文输出。",
    "长期记忆 2：用户偏好简体中文输出。",
    "长期记忆 3：用户是电力行业工程师，关注电能质量治理。",
    "长期记忆 4：报告必须给出结论与建议两部分。",
]


def _run_pack(blocks, goal="写电能质量测试报告结论", budget=3):
    """按宿主内核的方式调用：cwd=仓库根，--items -，items 走 stdin。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return subprocess.run(
        [sys.executable, "-m", "jepa_ctx.cli", "pack", "--goal", goal,
         "--items", "-", "--budget", str(budget), "--json"],
        input="\n".join(blocks), capture_output=True, text=True, encoding="utf-8",
        cwd=root, timeout=120,
    )


class TestLoadLinesStdin(unittest.TestCase):
    def test_dash_reads_stdin(self):
        old = sys.stdin
        try:
            sys.stdin = io.StringIO("第一项\n\n  第二项  \n第三项\n")
            self.assertEqual(_load_lines("-"), ["第一项", "第二项", "第三项"])
        finally:
            sys.stdin = old

    def test_dash_empty_stdin(self):
        old = sys.stdin
        try:
            sys.stdin = io.StringIO("\n\n  \n")
            self.assertEqual(_load_lines("-"), [])
        finally:
            sys.stdin = old

    def test_file_path_still_works(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
            fh.write("甲\n乙\n")
            name = fh.name
        try:
            self.assertEqual(_load_lines(name), ["甲", "乙"])
        finally:
            os.unlink(name)


class TestPackViaStdin(unittest.TestCase):
    def test_stdin_matches_file_mode(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
            fh.write("\n".join(BLOCKS))
            name = fh.name
        try:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            file_proc = subprocess.run(
                [sys.executable, "-m", "jepa_ctx.cli", "pack", "--goal", "写电能质量测试报告结论",
                 "--items", name, "--budget", "3", "--json"],
                capture_output=True, text=True, encoding="utf-8", cwd=root, timeout=120,
            )
        finally:
            os.unlink(name)
        self.assertEqual(file_proc.returncode, 0, file_proc.stderr)

        stdin_proc = _run_pack(BLOCKS)
        self.assertEqual(stdin_proc.returncode, 0, stdin_proc.stderr)
        a = json.loads(file_proc.stdout)
        b = json.loads(stdin_proc.stdout)
        self.assertEqual(a["selected_ids"], b["selected_ids"])
        self.assertEqual(a["tokens_before"], b["tokens_before"])

    def test_stdin_output_is_valid_json(self):
        proc = _run_pack(BLOCKS)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        for key in ("selected_ids", "dropped_ids", "tokens_before", "tokens_after"):
            self.assertIn(key, data)

    def test_empty_stdin_is_graceful(self):
        # 内核切块后可能一块都不剩（设定只有空白）：不崩、返回合法 JSON、选中集为空，
        # 由桥接层据此判定「无可压内容」并原样下发。
        proc = _run_pack([])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["selected_ids"], [])
        self.assertEqual(data["tokens_before"], 0)


if __name__ == "__main__":
    unittest.main()
