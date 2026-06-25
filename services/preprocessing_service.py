import re
import string
from typing import List

from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer


class PreprocessingService:
    def __init__(self, use_stemming: bool = False):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        self.use_stemming = use_stemming

    def normalize_text(self, text: str) -> str:
        if text is None:
            return ""

        text = text.lower()
        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"\d+", " ", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        return word_tokenize(text)

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        return [
            token
            for token in tokens
            if token.isalpha() and token not in self.stop_words
        ]

    def get_wordnet_pos(self, nltk_tag: str):
        tag = nltk_tag[0].upper()

        tag_dict = {
            "J": wordnet.ADJ,
            "N": wordnet.NOUN,
            "V": wordnet.VERB,
            "R": wordnet.ADV,
        }

        return tag_dict.get(tag, wordnet.NOUN)

    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        tagged_tokens = pos_tag(tokens)

        return [
            self.lemmatizer.lemmatize(
                word,
                pos=self.get_wordnet_pos(tag)
            )
            for word, tag in tagged_tokens
        ]

    def stem_tokens(self, tokens: List[str]) -> List[str]:
        return [self.stemmer.stem(token) for token in tokens]

    def preprocess_tokens(self, text: str) -> List[str]:
        text = self.normalize_text(text)
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)

        if self.use_stemming:
            tokens = self.stem_tokens(tokens)
        else:
            tokens = self.lemmatize_tokens(tokens)

        return tokens

    def preprocess(self, text: str) -> str:
        tokens = self.preprocess_tokens(text)
        return " ".join(tokens)