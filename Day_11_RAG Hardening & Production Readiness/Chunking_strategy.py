from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter
)


text = """
The detective entered the abandoned house just before midnight. The rooms were silent, and the windows were covered with dust. On the table, he found a bloodstained knife and an old diary.

The man who did the crime was John. Nobody in the village trusted him, but he had disappeared three days before the murder. The detective immediately realized that John's absence was not a coincidence.

The next morning, the detective returned to the house. Behind a loose brick, he discovered a photograph of John standing beside the victim. This finally connected John to the crime.
"""


# ============================================================
# 1. FIXED-SIZE CHUNKING
# ============================================================

fixed = CharacterTextSplitter(
    separator="",
    chunk_size=100,
    chunk_overlap=0
)

print("\n========== FIXED SIZE ==========")

for i, chunk in enumerate(fixed.split_text(text), 1):
    print(f"\nChunk {i}:")
    print(chunk)
    print("--------------------")


# ============================================================
# 2. PARAGRAPH CHUNKING
# ============================================================

paragraph = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=250,
    chunk_overlap=0
)

print("\n========== PARAGRAPH ==========")

for i, chunk in enumerate(paragraph.split_text(text), 1):
    print(f"\nChunk {i}:")
    print(chunk)
    print("--------------------")


# ============================================================
# 3. SENTENCE CHUNKING
# ============================================================

sentence = CharacterTextSplitter(
    separator=r"(?<=\.)\s+",
    is_separator_regex=True,
    keep_separator="end",
    chunk_size=100,
    chunk_overlap=0
)

print("\n========== SENTENCE ==========")

for i, chunk in enumerate(sentence.split_text(text), 1):
    print(f"\nChunk {i}:")
    print(chunk)
    print("--------------------")


# ============================================================
# 4. RECURSIVE CHUNKING
# ============================================================

recursive = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ". ", " ", ""],
    chunk_size=150,
    chunk_overlap=20,
    keep_separator="end"
)

print("\n========== RECURSIVE ==========")

for i, chunk in enumerate(recursive.split_text(text), 1):
    print(f"\nChunk {i}:")
    print(chunk)
    print("--------------------")