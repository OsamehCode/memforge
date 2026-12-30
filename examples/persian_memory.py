"""Persian memory with Arabic-script orthographic normalization.

Persian text typed on different keyboard layouts mixes Arabic ي/ك with
Persian ی/ک, uses ZWNJ inside words (می‌خواهم), and drops diacritics
inconsistently. memforge normalizes these variants before tokenizing, so a
memory stored with one spelling is recalled by a query typed with another.
Persian stopwords are dropped too. (Normalization is orthographic, not
translation: an English query will not match Persian content.)

Run:  python examples/persian_memory.py
"""

from __future__ import annotations

from memforge import MemoryStore, normalize_text, tokenize


def main() -> None:
    print("normalize:", normalize_text("مي‌خواهم كتاب را بخوانم"))
    print("tokens:   ", tokenize("كاربر تم تیره را در همه رابط‌ها ترجیح می‌دهد"))

    with MemoryStore(":memory:") as memory:
        # Stored with Arabic-script letters (ي، ك) as typed on some layouts.
        memory.remember(
            "كاربر تم تيره را در همه رابط‌هاي كاربري ترجيح مي‌دهد",
            tags=["ترجیح", "رابط"],
            importance=0.9,
            source="example",
        )
        memory.remember(
            "جلسه تیم هر دوشنبه ساعت نه و نیم برگزار می‌شود",
            tags=["جلسه"],
            importance=0.5,
            source="example",
        )
        memory.remember(
            "نسخه پشتیبان پایگاه داده هر شب گرفته می‌شود",
            tags=["پشتیبان"],
            importance=0.7,
            source="example",
        )

        # Queried with Persian letters (ی، ک) — normalization bridges them.
        print("\nrecall('ترجیح تم تیره کاربر'):")
        for result in memory.recall("ترجیح تم تیره کاربر", k=3):
            print(f"  [{result.score:.2f}] {result.memory.content}")


if __name__ == "__main__":
    main()
