from pathlib import Path
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "minilm_model"

print("Loading MiniLM...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Saving MiniLM locally...")

model.save(str(MODEL_PATH))

print(f"Saved to: {MODEL_PATH}")