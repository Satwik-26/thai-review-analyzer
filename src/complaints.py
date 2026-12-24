"""Keyword-based complaint tagger for Thai restaurant reviews.

shortcut: plain substring match on hand-picked Thai phrases, so it misses paraphrases and
negations other than a directly preceding ไม่ / ไม่ต้อง / ไม่ได้. Upgrade to an LLM or a fine-tuned aspect model once there are hand labels to check it against.
"""

ASPECTS = {
    "food": ["ไม่อร่อย", "รสชาติแย่", "จืดมาก", "จืดไป", "เค็มไป", "เค็มมาก", "หวานไป", "หวานเกิน", "เหม็นคาว", "คาวมาก", "ไม่สด", "เหนียวมาก", "ไหม้", "อร่อยน้อย"],
    "service": ["บริการแย่", "บริการไม่ดี", "บริการช้า", "ไม่สุภาพ", "หน้าบึ้ง", "หน้างอ", "ไม่ใส่ใจ", "พูดจาไม่ดี", "เหวี่ยง", "ลืมออเดอร์", "เสิร์ฟผิด", "ไม่สนใจลูกค้า"],
    "price": ["แพง", "ไม่คุ้ม", "ราคาสูง", "ไม่สมราคา"],
    "wait": ["รอนาน", "ช้ามาก", "รอคิวนาน", "คิวยาว", "ได้ช้า", "รอนานมาก"],
    "cleanliness": ["สกปรก", "ไม่สะอาด", "แมลงสาบ", "แมลงวัน", "เส้นผม", "กลิ่นเหม็น", "มีมด"],
    "portion": ["ปริมาณน้อย", "ให้น้อย", "น้อยไป", "น้อยมาก"],
}


# A match right after one of these is negated: ไม่แพง "not expensive", ไม่ต้องรอนาน "no need to wait long"
NEGATIONS = ["ไม่", "ไม่ต้อง", "ไม่ได้"]


def _hit(text, word):
    i = text.find(word)
    while i != -1:
        if not any(text[:i].endswith(n) for n in NEGATIONS):
            return True
        i = text.find(word, i + 1)
    return False


def tag(text):
    """Return the sorted list of complaint aspects mentioned in a review."""
    return sorted(a for a, words in ASPECTS.items() if any(_hit(text, w) for w in words))


if __name__ == "__main__":
    assert tag("อาหารไม่อร่อย รอนานมาก") == ["food", "wait"]
    assert tag("อร่อยมาก บรรยากาศดี") == []
    assert tag("ราคาไม่แพง ปลาดิบสด") == []
    assert tag("ไม่ต้องรอนาน ไม่เหม็นคาว อาหารคาวหวาน") == []
    import pandas as pd
    from baseline import load
    train, val, test = load()
    df = pd.concat([train, val, test])
    df["tags"] = df.text.map(tag)
    print("Share of reviews with at least one complaint tag, by star rating:")
    print(df.groupby("rating").tags.apply(lambda t: round((t.str.len() > 0).mean(), 3)).to_string())
    print("\nMost common complaints in 1-2 star reviews:")
    print(df[df.rating <= 2].tags.explode().value_counts().to_string())
