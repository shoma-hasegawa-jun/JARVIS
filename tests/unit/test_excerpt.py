"""Excerpts start where the answer is and do not stop at a heading or a lead-in (held-out set 4 review)."""

from __future__ import annotations

import unittest

from jarvis.memory.recall import _excerpt

NOTE = """## 文具の候補

架空の店には文具がいくつもあります。次の二つが例です。

---

- みほんノート：方眼つき、全部で80ページ。
- 見本ペン サンプル号：黒と青の2色、替え芯つき。

## 保管

使い終わったら棚の二段目に戻します。"""


class ExcerptTests(unittest.TestCase):
    def test_lead_in_is_followed_by_the_content_and_separators_are_skipped(self) -> None:
        text = _excerpt(NOTE, "例に挙がった文具はどれ？")
        self.assertIn("みほんノート", text)
        self.assertIn("見本ペン サンプル号", text)
        self.assertNotIn("---", text)

    def test_starts_at_the_anchor_but_keeps_the_question_heading_just_before_it(self) -> None:
        body = ("### 質問2 青い箱に入れる道具はどれ？\n\n"
                "- 定規：青い箱の上段に入れる。\n\n"
                "- はさみ：赤い箱に入れる。青い箱ではない。")
        text = _excerpt(body, "青い箱に入れる道具はどれ？", anchor="- はさみ：赤い箱に入れる。青い箱ではない。")
        self.assertTrue(text.startswith("### 質問2"))
        self.assertIn("定規：青い箱", text)

    def test_far_anchor_is_used_as_the_start(self) -> None:
        body = "道具箱の概要。\n\n" + "\n\n".join(f"段落{i}。" * 3 for i in range(6)) + "\n\n定規は青い箱に入れる。"
        self.assertTrue(_excerpt(body, "道具箱", anchor="定規は青い箱に入れる。").startswith("定規は青い箱に入れる。"))

    def test_a_long_section_ends_at_the_next_heading_and_the_limit_holds(self) -> None:
        body = "## A\n\n" + "あ" * 250 + "\n\n## B\n\n別の話題。"
        text = _excerpt(body, "A")
        self.assertNotIn("別の話題", text)
        self.assertLessEqual(len(_excerpt("x " * 1000, "x")), 400)


if __name__ == "__main__":
    unittest.main()
