import ir_datasets

DATASET_NAME = "beir/quora/test"

dataset = ir_datasets.load(DATASET_NAME)

print("Dataset:", DATASET_NAME)
print("Documents count:", dataset.docs_count())
print("Queries count:", dataset.queries_count())
print("Qrels count:", dataset.qrels_count())

print("\nSample document:")
for doc in dataset.docs_iter():
    print(doc)
    break

print("\nSample query:")
for query in dataset.queries_iter():
    print(query)
    break

print("\nSample qrel:")
for qrel in dataset.qrels_iter():
    print(qrel)
    break

print("\nDataset check completed successfully.")