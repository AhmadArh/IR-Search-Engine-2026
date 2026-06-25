# SOA Architecture Description

## Overview

The Information Retrieval System was designed using a service-oriented structure. The system is divided into independent services, where each service is responsible for a specific task such as preprocessing, indexing, retrieval, ranking, evaluation, query refinement, and user interface interaction.

## Main Services

### 1. Presentation Layer / UI Gateway

The Gradio Web UI acts as the presentation layer and API Gateway-like entry point. It receives the user query, dataset selection, execution mode, model choice, and search parameters from the user. The UI does not implement retrieval logic directly; instead, it calls the appropriate backend service.

### 2. Preprocessing Service

The preprocessing service applies the same preprocessing pipeline to documents and queries, including normalization, tokenization, stopword removal, and lemmatization. This ensures compatibility between query representation and document representation.

### 3. Indexing Services

Several indexes were created depending on the representation model:

- TF-IDF index for Vector Space Model search.
- BM25 index for probabilistic retrieval.
- FAISS embedding index for semantic retrieval.
- Explicit inverted index for fast term lookup, Boolean search, candidate generation, and explainability.

### 4. Retrieval Services

The retrieval layer contains multiple independent services:

- TF-IDF Search Service.
- BM25 Search Service.
- Embedding Search Service.
- Parallel Hybrid Search Service.
- Weighted Hybrid Search Service.
- Serial Hybrid Search Service.
- Inverted Index Search Service.

Each service loads its own saved model or index and returns ranked document IDs with scores.

### 5. Query Refinement Service

The Query Refinement Service improves noisy user queries using normalization, spelling correction, preprocessing, and manual expansion. It is optional from the UI and can be enabled or disabled before search execution.

### 6. Ranking and Evaluation Service

The Evaluation Service computes standard IR metrics such as Precision@10, Recall@10, F1@10, MAP@10, MRR@10, and nDCG@10. These metrics were used to compare the system before and after applying extra features.

### 7. Database Layer

SQLite is used to store the original raw documents, queries, qrels, processed documents, processed queries, and retrieval cache. The final displayed result always fetches the original raw document text from the database by doc_id, which satisfies the project requirement.

## Communication Between Services

The current implementation uses in-process Python service calls. The Gradio UI calls Python service classes directly. This approach keeps the system lightweight and suitable for local demonstration, while still preserving clear separation of responsibilities. The architecture can later be extended to REST APIs using FastAPI if deployment as distributed services is required.

## SOA Benefits

The architecture improves:

- Clean Architecture: Each service has a clear responsibility.
- Maintainability: Services can be modified independently.
- Reusability: Retrieval and evaluation services can be reused by scripts, tests, and the UI.
- Loose Coupling: The UI depends on service interfaces instead of implementing retrieval logic.
- Scalability: The system can later move heavy services, such as embedding search or evaluation, to separate APIs or machines.

## Arabic Summary

تم تصميم النظام وفق بنية خدمية Service-Oriented Architecture حيث تم تقسيم المشروع إلى خدمات مستقلة مثل خدمة المعالجة المسبقة، خدمة الفهرسة، خدمات البحث والاسترجاع، خدمة تحسين الاستعلامات، خدمة التقييم، وخدمة الواجهة. تقوم واجهة Gradio باستقبال استعلام المستخدم واختيار النموذج والمعاملات ثم تستدعي الخدمة المناسبة. كل خدمة مسؤولة عن مهمة محددة وتقوم بتحميل النموذج أو الفهرس الخاص بها. كما يتم جلب النص الأصلي raw_text من قاعدة بيانات SQLite باستخدام doc_id عند عرض النتائج النهائية.
