from pathlib import Path
import argparse
import re
from typing import List, Dict, Tuple, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer

DATA_DIR = Path('data')
REPO_DIR = DATA_DIR / 'repository'
PLAGIARIZED_FILE = DATA_DIR / 'plagiarized.txt'
DEFAULT_MODEL = 'all-MiniLM-L6-v2'
DEFAULT_THRESHOLD = 0.70

STOPWORDS = {
    'a', 'an', 'and', 'the', 'is', 'in', 'on', 'for', 'to', 'of', 'that', 'this', 'with', 'as', 'by', 'from',
    'be', 'it', 'are', 'or', 'was', 'were', 'has', 'have', 'which', 'such', 'also', 'their', 'these', 'its',
    'but', 'at', 'we', 'can', 'will', 'may', 'not', 'from'
}

SAMPLE_DOCUMENTS = [
    "Artificial intelligence is changing many industries by enabling machines to perform tasks that previously required human intelligence.",
    "Natural language processing helps computers understand and generate human language.",
    "Machine learning models learn patterns from data and improve their predictions over time.",
    "Deep learning uses neural networks with many layers to model complex patterns in text and images.",
    "Academic integrity requires students to submit original work and avoid copying from other sources.",
    "Plagiarism detection tools compare new text against existing documents to find copied or paraphrased passages.",
    "Semantic similarity measures the meaning of text and can identify paraphrased content.",
    "Feature engineering converts raw text into numeric features such as word overlap, length difference, and similarity scores.",
    "Logistic regression is a classification algorithm that can separate two classes based on input features.",
    "Evaluation metrics like accuracy, precision, recall, and F1-score help measure model performance."
]

SAMPLE_PLAGIARIZED = [
    "AI systems can learn from data and improve their performance over time.",
    "Text comparison tools detect copied and paraphrased content by matching sentences against known documents.",
    "Semantic similarity allows systems to identify meaning even when the wording changes.",
    "Preprocessing removes special characters, stopwords, and extra whitespace before analysis.",
    "Logistic regression classifies text pairs as plagiarized or non-plagiarized using engineered features.",
    "Accuracy, precision, recall, and F1-score are useful metrics for evaluating detection models."
]


def normalize_text(text: str) -> str:
    cleaned = text.lower()
    cleaned = re.sub(r'[^a-z0-9\s]', ' ', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def tokenize_sentences(text: str) -> List[str]:
    parts = re.split(r'[.!?]+\s*', text)
    return [sentence.strip() for sentence in parts if sentence.strip()]


def tokenize_words(text: str) -> List[str]:
    normalized = normalize_text(text)
    tokens = normalized.split()
    return [token for token in tokens if token.isalpha() and token not in STOPWORDS]


def ensure_sample_data() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    REPO_DIR.mkdir(parents=True, exist_ok=True)

    existing_repo_files = list(REPO_DIR.glob('*.txt'))
    if not existing_repo_files:
        for index, content in enumerate(SAMPLE_DOCUMENTS, start=1):
            file_path = REPO_DIR / f'doc_{index:02}.txt'
            file_path.write_text(content + '\n', encoding='utf-8')
        print(f'Created {len(SAMPLE_DOCUMENTS)} sample repository documents.')
    else:
        print(f'Found {len(existing_repo_files)} repository documents in {REPO_DIR}.')

    if not PLAGIARIZED_FILE.exists():
        PLAGIARIZED_FILE.write_text('\n'.join(SAMPLE_PLAGIARIZED) + '\n', encoding='utf-8')
        print('Created sample plagiarized query file.')
    else:
        print(f'Found existing query file at {PLAGIARIZED_FILE}.')


def load_repository_sentences(repo_dir: Path) -> Dict[str, List[str]]:
    repository: Dict[str, List[str]] = {}
    for file_path in sorted(repo_dir.glob('*.txt')):
        content = file_path.read_text(encoding='utf-8')
        sentences = tokenize_sentences(content)
        repository[file_path.name] = sentences
    return repository


def load_query_sentences(query_file: Path) -> List[str]:
    content = query_file.read_text(encoding='utf-8')
    return tokenize_sentences(content)


def build_embeddings(sentences: List[str], model: SentenceTransformer) -> np.ndarray:
    if not sentences:
        return np.zeros((0, model.get_sentence_embedding_dimension()), dtype=float)
    return model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    score = float(np.dot(vec1, vec2))
    return max(min(score, 1.0), -1.0)


def word_overlap_score(text1: str, text2: str) -> float:
    tokens1 = set(tokenize_words(text1))
    tokens2 = set(tokenize_words(text2))
    if not tokens1 or not tokens2:
        return 0.0
    return len(tokens1 & tokens2) / len(tokens1 | tokens2)


def length_difference(text1: str, text2: str) -> int:
    return abs(len(tokenize_words(text1)) - len(tokenize_words(text2)))


def feature_vector(plag_sentence: str, repo_sentence: str, similarity: float) -> List[float]:
    return [
        similarity,
        length_difference(plag_sentence, repo_sentence),
        word_overlap_score(plag_sentence, repo_sentence),
    ]


def create_training_data(
    query_sentences: List[str],
    repository: Dict[str, List[str]],
    repo_embeddings: Dict[str, np.ndarray],
    model: SentenceTransformer,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    features: List[List[float]] = []
    labels: List[int] = []

    all_repo_sentences: List[str] = []
    all_repo_embeddings: List[np.ndarray] = []
    for file_name, sentences in repository.items():
        embeddings = repo_embeddings[file_name]
        all_repo_sentences.extend(sentences)
        all_repo_embeddings.extend(list(embeddings))

    if not all_repo_sentences:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=int)

    all_repo_embeddings_np = np.vstack(all_repo_embeddings)

    for query_sentence in query_sentences:
        query_embedding = model.encode([query_sentence], convert_to_numpy=True, normalize_embeddings=True)[0]
        for repo_sentence, repo_embedding in zip(all_repo_sentences, all_repo_embeddings_np):
            similarity = cosine_similarity(query_embedding, repo_embedding)
            features.append(feature_vector(query_sentence, repo_sentence, similarity))
            labels.append(1 if similarity >= threshold else 0)

    return np.array(features, dtype=float), np.array(labels, dtype=int)


def can_train_classifier(labels: np.ndarray) -> bool:
    return len(labels) >= 20 and len(set(labels.tolist())) > 1


def train_classifier(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(X, y)
    return classifier


def evaluate_classifier(classifier: LogisticRegression, X: np.ndarray, y: np.ndarray) -> None:
    y_pred = classifier.predict(X)
    print('Evaluation results:')
    print('Accuracy:', accuracy_score(y, y_pred))
    print('Precision:', precision_score(y, y_pred, zero_division=0))
    print('Recall:', recall_score(y, y_pred, zero_division=0))
    print('F1 score:', f1_score(y, y_pred, zero_division=0))
    print(classification_report(y, y_pred, zero_division=0))


def detect_plagiarism(
    query_sentences: List[str],
    repository: Dict[str, List[str]],
    repo_embeddings: Dict[str, np.ndarray],
    model: SentenceTransformer,
    threshold: float,
    classifier: Optional[LogisticRegression] = None,
) -> Tuple[List[Dict[str, object]], float]:
    results: List[Dict[str, object]] = []
    detected_count = 0

    for query_sentence in query_sentences:
        query_embedding = model.encode([query_sentence], convert_to_numpy=True, normalize_embeddings=True)[0]
        best_match: Optional[Dict[str, object]] = None
        for file_name, sentences in repository.items():
            embeddings = repo_embeddings[file_name]
            for repo_sentence, repo_embedding in zip(sentences, embeddings):
                similarity = cosine_similarity(query_embedding, repo_embedding)
                feature = np.array([feature_vector(query_sentence, repo_sentence, similarity)], dtype=float)
                predicted = classifier.predict(feature)[0] if classifier is not None else 0
                is_plagiarized = (classifier is not None and predicted == 1) or similarity >= threshold
                if is_plagiarized:
                    detected_count += 1
                    best_match = {
                        'plagiarized_sentence': query_sentence,
                        'source_file': file_name,
                        'source_sentence': repo_sentence,
                        'similarity': similarity,
                        'length_difference': length_difference(query_sentence, repo_sentence),
                        'word_overlap': word_overlap_score(query_sentence, repo_sentence),
                    }
                    break
            if best_match:
                break

        if best_match is None:
            results.append({
                'plagiarized_sentence': query_sentence,
                'source_file': None,
                'source_sentence': None,
                'similarity': 0.0,
                'length_difference': 0,
                'word_overlap': 0.0,
                'plagiarized': False,
            })
        else:
            best_match['plagiarized'] = True
            results.append(best_match)

    plagiarism_percent = 100.0 * detected_count / len(query_sentences) if query_sentences else 0.0
    return results, plagiarism_percent


def print_report(results: List[Dict[str, object]], plagiarism_percent: float) -> None:
    print(f'Overall plagiarism detected: {plagiarism_percent:.1f}%')
    print('\nDetailed Plagiarism Report:')
    for item in results:
        if item['plagiarized']:
            print(f"- Query: {item['plagiarized_sentence']}")
            print(f"  Source file: {item['source_file']}")
            print(f"  Source sentence: {item['source_sentence']}")
            print(f"  Similarity: {item['similarity']:.3f}")
            print(f"  Word overlap: {item['word_overlap']:.2f}")
            print(f"  Length difference: {item['length_difference']}")
        else:
            print(f"- Query: {item['plagiarized_sentence']}")
            print('  No plagiarism detected.')
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='AI/ML Plagiarism Detector and Analyzer')
    parser.add_argument('--repo-dir', type=Path, default=REPO_DIR, help='Repository folder with text files')
    parser.add_argument('--query-file', type=Path, default=PLAGIARIZED_FILE, help='Text file containing plagiarized sentences')
    parser.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD, help='Cosine similarity threshold')
    parser.add_argument('--model-name', type=str, default=DEFAULT_MODEL, help='SentenceTransformer model name')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_sample_data()

    repository = load_repository_sentences(args.repo_dir)
    query_sentences = load_query_sentences(args.query_file)

    print(f'Loaded {len(repository)} repository documents and {len(query_sentences)} query sentences.')
    print('Using model:', args.model_name)
    print(f'Similarity threshold: {args.threshold:.2f}')

    model = SentenceTransformer(args.model_name)
    repo_embeddings = {file_name: build_embeddings(sentences, model) for file_name, sentences in repository.items()}

    X, y = create_training_data(query_sentences, repository, repo_embeddings, model, args.threshold)
    print('Training dataset shape:', X.shape, 'Labels distribution:', np.bincount(y) if y.size else 'none')

    classifier: Optional[LogisticRegression] = None
    if can_train_classifier(y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3, random_state=42)
        classifier = train_classifier(X_train, y_train)
        evaluate_classifier(classifier, X_test, y_test)
    else:
        print('Skipping classifier training: not enough labeled examples.')

    results, plagiarism_percent = detect_plagiarism(query_sentences, repository, repo_embeddings, model, args.threshold, classifier)
    print_report(results, plagiarism_percent)


if __name__ == '__main__':
    main()
