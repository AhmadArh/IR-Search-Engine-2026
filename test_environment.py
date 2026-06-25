import nltk
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

print("NLTK OK")
print("spaCy OK")
print("VADER OK")
print("Transformers OK")
print("BM25 OK")
print("TF-IDF OK")

nlp = spacy.load("en_core_web_sm")
print("spaCy Model Loaded Successfully")