"""轻量 token 估算：让 jepa-context 的预算口径与 WorkBuddy 上下文用量（token）对齐。

启发式（无需 tokenizer）：
- CJK 字符：约 1 token / 字
- 其余字符：约 4 字符 / token
- 每项另加 4 token 的角色/结构开销
"""

from __future__ import annotations

import math
import re
from typing import Sequence

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_ITEM_OVERHEAD = 4


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return int(math.ceil(cjk * 1.0 + other / 4.0)) + _ITEM_OVERHEAD


def estimate_items_tokens(texts: Sequence[str]) -> int:
    return sum(estimate_tokens(t) for t in texts)
