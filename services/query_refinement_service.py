
import re
from difflib import get_close_matches
from pathlib import Path
from typing import Dict, List, Set, Tuple

import joblib

try:
    from nltk.corpus import wordnet as wn
except Exception:
    wn = None

from services.preprocessing_service import PreprocessingService


class QueryRefinementService:
    def __init__(
        self,
        use_wordnet: bool = False,
        enable_spelling_correction: bool = True,
        max_wordnet_synonyms_per_token: int = 2,
        spelling_cutoff: float = 0.90,
        vocabulary_path: str = "models/tfidf_vectorizer.joblib"
    ):
        """
        Query Refinement Service.

        Pipeline:
        1. Normalize user query.
        2. Correct spelling mistakes.
        3. Apply project preprocessing and POS-aware lemmatization.
        4. Apply domain-specific manual expansion rules.
        5. Optionally apply limited WordNet expansion.
        """

        self.preprocessor = PreprocessingService(use_stemming=False)

        self.use_wordnet = use_wordnet
        self.enable_spelling_correction = enable_spelling_correction
        self.max_wordnet_synonyms_per_token = max_wordnet_synonyms_per_token
        self.spelling_cutoff = spelling_cutoff
        self.vocabulary_path = Path(vocabulary_path)

        self.manual_expansion_dictionary: Dict[str, List[str]] = {
            "invest": ["investment", "finance", "market", "money"],
            "investment": ["invest", "finance", "market", "money"],
            "stock": ["stocks", "market", "trading", "shares"],
            "stocks": ["stock", "market", "trading", "shares"],
            "money": ["finance", "investment", "cash", "income"],
            "finance": ["money", "investment", "market"],

            "learn": ["study", "understand", "education", "course"],
            "study": ["learn", "education", "course", "training"],
            "python": ["programming", "coding", "software", "language"],
            "program": ["programming", "coding", "software", "development"],
            "programming": ["coding", "software", "development", "python"],

            "job": ["career", "work", "employment", "salary"],
            "career": ["job", "work", "employment", "profession"],

            "india": ["indian"],
            "indian": ["india"],

            "kohinoor": ["diamond", "india", "britain"],
            "diamond": ["gem", "jewel", "kohinoor"],
            "story": ["history", "origin", "background"],

            "best": ["top", "better", "recommended"],
            "way": ["method", "approach", "process"],
            "question": ["query", "ask", "answer"],
            "quora": ["question", "answer", "community"],

            "retrieval": ["search", "information", "ranking"],
            "information": ["data", "knowledge", "retrieval"],
            "search": ["retrieval", "query", "ranking"]
        }

        # Extra Quora-style question expansions.
        # Kept manual and small to avoid noisy query expansion.
        self.manual_expansion_dictionary.update({
            "app": ["application", "mobile", "software", "android"],
            "apps": ["app", "applications", "mobile", "software"],
            "application": ["app", "software", "program", "mobile"],
            "android": ["mobile", "phone", "app", "google"],
            "iphone": ["ios", "apple", "phone", "mobile"],
            "mobile": ["phone", "android", "iphone", "app"],
            "phone": ["mobile", "android", "iphone", "device"],

            "website": ["web", "internet", "site", "online"],
            "web": ["website", "internet", "online", "site"],
            "internet": ["web", "online", "website", "network"],
            "google": ["search", "internet", "company", "android"],
            "facebook": ["social", "network", "profile", "friends"],

            "health": ["medical", "doctor", "disease", "treatment"],
            "medical": ["health", "doctor", "disease", "treatment"],
            "disease": ["health", "symptom", "treatment", "medical"],
            "symptom": ["disease", "health", "pain", "treatment"],
            "treatment": ["health", "medical", "doctor", "medicine"],
            "doctor": ["medical", "health", "treatment", "medicine"],

            "education": ["learn", "study", "school", "college"],
            "school": ["education", "student", "teacher", "learn"],
            "college": ["university", "education", "student", "degree"],
            "university": ["college", "education", "degree", "student"],
            "exam": ["test", "study", "score", "preparation"],
            "test": ["exam", "question", "score", "study"],

            "interview": ["job", "career", "questions", "answer"],
            "salary": ["job", "income", "career", "money"],
            "work": ["job", "career", "employment", "profession"],
            "employment": ["job", "career", "work", "salary"],

            "travel": ["trip", "tourism", "country", "visa"],
            "trip": ["travel", "tourism", "country", "visit"],
            "visa": ["travel", "immigration", "passport", "country"],
            "country": ["nation", "travel", "government", "population"],
            "city": ["place", "travel", "location", "country"],

            "movie": ["film", "cinema", "actor", "story"],
            "film": ["movie", "cinema", "actor", "story"],
            "book": ["read", "author", "novel", "study"],
            "music": ["song", "artist", "sound", "listen"],

            "science": ["research", "knowledge", "theory", "experiment"],
            "physics": ["science", "energy", "force", "matter"],
            "math": ["mathematics", "calculation", "algebra", "number"],
            "mathematics": ["math", "calculation", "algebra", "number"],
            "algorithm": ["programming", "computer", "method", "data"],
            "data": ["information", "dataset", "database", "knowledge"],
            "database": ["data", "sql", "query", "table"],
            "sql": ["database", "query", "data", "table"],
            "machine": ["learning", "algorithm", "computer", "model"],
            "learning": ["machine", "study", "education", "training"],

            "business": ["company", "startup", "market", "money"],
            "startup": ["business", "company", "entrepreneur", "investment"],
            "company": ["business", "startup", "market", "job"],

            "language": ["english", "grammar", "translation", "learn"],
            "english": ["language", "grammar", "word", "learn"],
            "grammar": ["english", "language", "word", "writing"],
            "meaning": ["definition", "word", "explanation", "sense"],
            "definition": ["meaning", "word", "explanation", "concept"],
            "difference": ["compare", "comparison", "versus", "between"],
            "compare": ["difference", "comparison", "versus", "better"],
            "comparison": ["compare", "difference", "versus", "better"],
            "benefit": ["advantage", "positive", "useful", "value"],
            "advantage": ["benefit", "positive", "useful", "value"],
            "cause": ["reason", "why", "effect", "problem"],
            "reason": ["cause", "why", "explanation", "effect"],
            "problem": ["issue", "solution", "error", "fix"],
            "solution": ["answer", "fix", "method", "problem"],
            "error": ["problem", "fix", "issue", "solution"],
            "fix": ["solution", "repair", "problem", "error"],

            "computer": ["software", "hardware", "programming", "technology"],
            "technology": ["computer", "software", "internet", "innovation"],
            "software": ["program", "application", "computer", "technology"],
            "hardware": ["computer", "device", "technology", "machine"],
            "windows": ["microsoft", "computer", "software", "operating"],
            "linux": ["operating", "system", "computer", "software"],
        })

        self.manual_spelling_corrections: Dict[str, str] = {
            # Stock / investment domain
            "stck": "stock",
            "stcok": "stock",
            "stok": "stock",
            "stoks": "stocks",
            "stcoks": "stocks",
            "stockk": "stock",

            "invesment": "investment",
            "ivestmant": "investment",
            "ivestment": "investment",
            "invsetment": "investment",
            "investmant": "investment",
            "investement": "investment",

            "finace": "finance",
            "financ": "finance",
            "finanse": "finance",
            "moneey": "money",
            "mony": "money",

            # Python / programming domain
            "pyhton": "python",
            "pyton": "python",
            "phyton": "python",
            "pyhton": "python",
            "progamming": "programming",
            "programing": "programming",
            "programmin": "programming",
            "programmng": "programming",
            "progaming": "programming",
            "progrming": "programming",

            # Question / Quora
            "qusetion": "question",
            "quesion": "question",
            "queston": "question",
            "quora": "quora",

            # Kohinoor / diamond domain
            "kohinor": "kohinoor",
            "kohinooor": "kohinoor",
            "kohinoor": "kohinoor",
            "diamnd": "diamond",
            "daimond": "diamond",
            "dimond": "diamond",
            "dimaond": "diamond",

            "stor": "story",
            "stroy": "story",

            "indai": "india",
            "inda": "india",
            "brtain": "britain",
            "britan": "britain",

            # IR domain
            "retrival": "retrieval",
            "retreival": "retrieval",
            "retrievel": "retrieval",
            "informaton": "information",
            "informtion": "information",
            "serach": "search",
            "seach": "search",
            "qurey": "query",
            "qeury": "query"
        }

        # Extra spelling corrections for common Quora-style queries.
        self.manual_spelling_corrections.update({
            "aplication": "application",
            "aplications": "applications",
            "apllication": "application",
            "andriod": "android",
            "anroid": "android",
            "iphon": "iphone",
            "iphonee": "iphone",
            "moblie": "mobile",
            "mobil": "mobile",
            "webiste": "website",
            "webstie": "website",
            "intenet": "internet",
            "googel": "google",
            "gogle": "google",
            "facbook": "facebook",
            "facebok": "facebook",

            "medecine": "medicine",
            "medicin": "medicine",
            "desease": "disease",
            "diease": "disease",
            "symtom": "symptom",
            "symtoms": "symptoms",
            "treatement": "treatment",
            "tretment": "treatment",

            "eduction": "education",
            "educaton": "education",
            "collage": "college",
            "colleg": "college",
            "universty": "university",
            "universaty": "university",
            "exame": "exam",
            "preperation": "preparation",

            "interviw": "interview",
            "intervew": "interview",
            "salery": "salary",
            "employement": "employment",
            "buisness": "business",
            "busines": "business",
            "bussiness": "business",
            "compny": "company",

            "travle": "travel",
            "tarvel": "travel",
            "tourisim": "tourism",
            "pasport": "passport",
            "contry": "country",
            "cuntry": "country",

            "moive": "movie",
            "cinima": "cinema",
            "autor": "author",
            "noval": "novel",
            "musci": "music",

            "scince": "science",
            "phisics": "physics",
            "physic": "physics",
            "mathematic": "mathematics",
            "algoritm": "algorithm",
            "algorithim": "algorithm",
            "databse": "database",
            "machin": "machine",
            "lerning": "learning",

            "langauge": "language",
            "lenguage": "language",
            "englis": "english",
            "grammer": "grammar",
            "translaton": "translation",
            "defination": "definition",
            "defenition": "definition",
            "diffrence": "difference",
            "differnce": "difference",
            "comparision": "comparison",
            "comparsion": "comparison",
            "benifit": "benefit",
            "advantge": "advantage",
            "reson": "reason",
            "probleme": "problem",
            "sloution": "solution",
            "soluton": "solution",
            "eror": "error",

            "computr": "computer",
            "tecnology": "technology",
            "technolgy": "technology",
            "sofware": "software",
            "hardwear": "hardware",
            "windos": "windows",
        })

        self.do_not_correct: Set[str] = {
            "what", "why", "how", "when", "where", "who",
            "can", "could", "should", "would", "will",
            "between", "from", "to", "with", "without", "about",
            "is", "are", "am", "was", "were",
            "best", "top", "vs", "and", "or", "not",
            "india", "quora", "python", "kohinoor"
        }

        self.vocabulary_terms = self.load_project_vocabulary()
        self.vocabulary_list = sorted(self.vocabulary_terms)

        self.domain_terms = self.build_domain_terms()
        self.domain_terms_list = sorted(self.domain_terms)

        print("Query Refinement Service loaded.")
        print("Spelling correction:", self.enable_spelling_correction)
        print("WordNet expansion:", self.use_wordnet)
        print("Vocabulary terms loaded:", len(self.vocabulary_terms))
        print("Domain terms loaded:", len(self.domain_terms))

    def build_domain_terms(self) -> Set[str]:
        domain_terms: Set[str] = set()

        for key, values in self.manual_expansion_dictionary.items():
            domain_terms.add(key)
            domain_terms.update(values)

        for wrong_word, corrected_word in self.manual_spelling_corrections.items():
            domain_terms.add(wrong_word)
            domain_terms.add(corrected_word)

        return {
            term.lower().strip()
            for term in domain_terms
            if term and term.isalpha()
        }

    def load_project_vocabulary(self) -> Set[str]:
        if not self.vocabulary_path.exists():
            return set()

        try:
            vectorizer = joblib.load(self.vocabulary_path)

            if hasattr(vectorizer, "vocabulary_"):
                return set(vectorizer.vocabulary_.keys())

            return set()

        except Exception:
            return set()

    def normalize_query(self, query: str) -> str:
        if query is None:
            return ""

        query = query.strip().lower()
        query = re.sub(r"\s+", " ", query)
        query = re.sub(r"[^\w\s?]", " ", query)
        query = re.sub(r"\s+", " ", query)

        return query.strip()

    def remove_duplicate_terms(self, terms: List[str]) -> List[str]:
        seen: Set[str] = set()
        unique_terms: List[str] = []

        for term in terms:
            term = term.strip().lower()

            if not term:
                continue

            if term not in seen:
                seen.add(term)
                unique_terms.append(term)

        return unique_terms

    def correct_token_spelling(self, token: str) -> Tuple[str, bool]:
        token = token.strip().lower()

        if not token:
            return token, False

        if token.isdigit():
            return token, False

        # Manual corrections must be checked before length and vocabulary checks.
        if token in self.manual_spelling_corrections:
            corrected = self.manual_spelling_corrections[token]
            return corrected, corrected != token

        if len(token) < 4:
            return token, False

        if token in self.do_not_correct:
            return token, False

        if token in self.vocabulary_terms:
            return token, False

        if token in self.manual_expansion_dictionary:
            return token, False

        # First, try safer project/domain terms.
        domain_matches = get_close_matches(
            word=token,
            possibilities=self.domain_terms_list,
            n=1,
            cutoff=0.78
        )

        if domain_matches:
            corrected = domain_matches[0]

            if corrected != token:
                return corrected, True

        # Then try the full TF-IDF vocabulary with a higher cutoff to avoid bad corrections.
        if not self.vocabulary_list:
            return token, False

        vocabulary_matches = get_close_matches(
            word=token,
            possibilities=self.vocabulary_list,
            n=1,
            cutoff=self.spelling_cutoff
        )

        if vocabulary_matches:
            corrected = vocabulary_matches[0]

            if corrected != token:
                return corrected, True

        return token, False

    def correct_query_spelling(self, normalized_query: str) -> Tuple[str, Dict[str, str]]:
        if not self.enable_spelling_correction:
            return normalized_query, {}

        tokens = normalized_query.split()

        corrected_tokens: List[str] = []
        corrections: Dict[str, str] = {}

        for token in tokens:
            clean_token = re.sub(r"[^\w]", "", token)

            corrected_token, was_corrected = self.correct_token_spelling(clean_token)

            corrected_tokens.append(corrected_token)

            if was_corrected:
                corrections[clean_token] = corrected_token

        corrected_query = " ".join(corrected_tokens)

        return corrected_query, corrections

    def get_manual_expansions(self, tokens: List[str]) -> List[str]:
        expansions: List[str] = []

        for token in tokens:
            if token in self.manual_expansion_dictionary:
                expansions.extend(self.manual_expansion_dictionary[token])

        return self.remove_duplicate_terms(expansions)

    def get_wordnet_expansions(self, tokens: List[str]) -> List[str]:
        if not self.use_wordnet or wn is None:
            return []

        expansions: List[str] = []

        for token in tokens:
            token_expansions: List[str] = []

            try:
                synsets = wn.synsets(token)
            except LookupError:
                return []

            for synset in synsets[:2]:
                for lemma in synset.lemmas():
                    synonym = lemma.name().replace("_", " ").lower()

                    if synonym != token and synonym.isalpha():
                        token_expansions.append(synonym)

                    if len(token_expansions) >= self.max_wordnet_synonyms_per_token:
                        break

                if len(token_expansions) >= self.max_wordnet_synonyms_per_token:
                    break

            expansions.extend(token_expansions)

        return self.remove_duplicate_terms(expansions)

    def refine(self, query: str) -> Dict:
        original_query = query
        normalized_query = self.normalize_query(query)

        corrected_query, spelling_corrections = self.correct_query_spelling(
            normalized_query
        )

        processed_query = self.preprocessor.preprocess(corrected_query)

        processed_tokens = [
            token for token in processed_query.split()
            if token.strip()
        ]

        manual_expansions = self.get_manual_expansions(processed_tokens)
        wordnet_expansions = self.get_wordnet_expansions(processed_tokens)

        all_expansions = self.remove_duplicate_terms(
            manual_expansions + wordnet_expansions
        )

        expanded_terms = self.remove_duplicate_terms(
            processed_tokens + all_expansions
        )

        base_refined_query = " ".join(processed_tokens)
        expanded_query = " ".join(expanded_terms)
        refined_query = expanded_query if all_expansions else base_refined_query

        return {
            "original_query": original_query,
            "normalized_query": normalized_query,
            "corrected_query": corrected_query,
            "spelling_corrections": spelling_corrections,
            "processed_tokens": processed_tokens,
            "base_refined_query": base_refined_query,
            "manual_expansions": manual_expansions,
            "wordnet_expansions": wordnet_expansions,
            "refined_query": refined_query,
            "expanded_query": expanded_query
        }
