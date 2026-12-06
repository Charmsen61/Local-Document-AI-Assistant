import re
import math
from pathlib import Path
import pypdf


class LocalRAGEngine:
    def __init__(self, file_path):
        self.file_path = Path(file_path)
        self.chunks = []

        self.stop_words = {
            'the', 'and', 'is', 'of', 'to', 'in', 'a', 'that', 'it', 'for',
            'on', 'with', 'as', 'this', 'was', 'at', 'by', 'an', 'be', 'are',
            'from', 'or', 'have', 'which', 'but', 'not', 'they', 'their'
        }

    def extract_and_chunk(self, chunk_size_words=100):

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Could not locate target file at: {self.file_path}"
            )

        raw_text = ""

        with open(self.file_path, "rb") as f:
            reader = pypdf.PdfReader(f)

            for page in reader.pages:
                raw_text += (page.extract_text() or "") + " "

        words = raw_text.split()

        if not words:
            return

        for i in range(0, len(words), chunk_size_words // 2):
            chunk = " ".join(words[i:i + chunk_size_words])

            if len(chunk.strip()) > 20:
                self.chunks.append(chunk)

    def generate_trigrams(self, text):

        clean_text = re.sub(r'[^\w\s]', '', text.lower())
        words = clean_text.split()

        meaningful_words = [
            w for w in words
            if w not in self.stop_words
        ]

        return [
            " ".join(meaningful_words[i:i + 3])
            for i in range(len(meaningful_words) - 2)
        ]

    def build_vector(self, text, global_vocabulary):

        text_trigrams = self.generate_trigrams(text)

        text_words = re.findall(
            r'\b\w+\b',
            text.lower()
        )

        meaningful_words = [
            w for w in text_words
            if w not in self.stop_words
        ]

        tokens = meaningful_words + text_trigrams

        return [
            tokens.count(token)
            for token in global_vocabulary
        ]

    def cosine_similarity(self, vec1, vec2):

        dot_product = sum(
            a * b
            for a, b in zip(vec1, vec2)
        )

        magnitude1 = math.sqrt(
            sum(a * a for a in vec1)
        )

        magnitude2 = math.sqrt(
            sum(a * a for a in vec2)
        )

        if not magnitude1 or not magnitude2:
            return 0.0

        return dot_product / (magnitude1 * magnitude2)

    def query_document(self, user_query, max_sentences=3):

        if not self.chunks:
            return []

        global_vocab = set()

        for chunk in self.chunks:

            global_vocab.update(
                [
                    w
                    for w in re.findall(
                        r'\b\w+\b',
                        chunk.lower()
                    )
                    if w not in self.stop_words
                ]
            )

            global_vocab.update(
                self.generate_trigrams(chunk)
            )

        if not global_vocab:
            return []

        query_vector = self.build_vector(
            user_query,
            global_vocab
        )

        best_similarity = -1.0
        best_chunk = None

        for chunk in self.chunks:

            chunk_vector = self.build_vector(
                chunk,
                global_vocab
            )

            similarity = self.cosine_similarity(
                query_vector,
                chunk_vector
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_chunk = chunk

        if best_similarity <= 0.0 or not best_chunk:
            return []

        raw_sentences = re.split(
            r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s',
            best_chunk
        )

        sentences = [
            s.strip()
            for s in raw_sentences
            if len(s.strip()) > 5
        ]

        sentence_scores = []

        for sentence in sentences:

            sentence_vector = self.build_vector(
                sentence,
                global_vocab
            )

            score = self.cosine_similarity(
                query_vector,
                sentence_vector
            )

            sentence_scores.append(
                (score, sentence)
            )

        ranked_sentences = sorted(
            sentence_scores,
            key=lambda x: x[0],
            reverse=True
        )[:max_sentences]

        return [
            sentence
            for score, sentence
            in ranked_sentences
            if score > 0.0
        ]


def run_interactive_pdf_chat():

    print("=" * 60)
    print("         BUSINESS DOCUMENT AI ASSISTANT")
    print("=" * 60)

    target_file = input(
        "Enter path to your PDF file > "
    ).strip()

    target_file = target_file.strip("'\"")

    try:

        rag = LocalRAGEngine(target_file)

        print(
            "\n[Processing] Parsing PDF and creating index..."
        )

        rag.extract_and_chunk()

        if not rag.chunks:
            print(
                "\n[Error] PDF is empty or unreadable."
            )
            return

        print(
            f"\n[Success] Loaded {len(rag.chunks)} chunks."
        )

        print(
            "\nAsk questions about the document."
        )

        print(
            "Type 'exit' to quit.\n"
        )

        while True:

            user_query = input(
                "\nAsk a question > "
            )

            if user_query.lower() in (
                "exit",
                "quit"
            ):
                print(
                    "\n[System] Shutting down."
                )
                break

            if not user_query.strip():
                continue

            print(
                "\nSearching document..."
            )

            matches = rag.query_document(
                user_query,
                max_sentences=3
            )

            if not matches:

                print(
                    "\nNo relevant document content found."
                )

                continue

            print("\nAnswer:")

            for sentence in matches:
                print(f"• {sentence}")

    except Exception as e:

        print(
            f"\nAn error occurred: {e}"
        )


if __name__ == "__main__":
    run_interactive_pdf_chat()