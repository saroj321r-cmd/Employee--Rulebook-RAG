from cross_encoder import rerank_documents

# Test questions based on our Employee Policy PDF
test_dataset = [
    {
        "question": "How many annual leave days are employees allowed?",
        "relevant_text": "18 days of paid annual leave"
    },
    {
        "question": "How many sick leave days are provided?",
        "relevant_text": "8 days of paid sick leave"
    },
    {
        "question": "How many casual leave days are provided?",
        "relevant_text": "6 days of paid casual leave"
    },
    {
        "question": "How much is the learning allowance?",
        "relevant_text": "INR 12,000"
    },
    {
        "question": "When is the monthly salary paid?",
        "relevant_text": "last working day"
    }
]


def hit_rate_at_k(dataset, k=5):

    if not dataset:
        print("Test dataset is empty.")
        return

    for item in dataset:

        question = item["question"]
        relevant_text = item["relevant_text"].casefold()

        # Retrieve and rerank documents
        results = rerank_documents(
            question,
            top_k=k,
            fetch_k=10
        )

        # Check whether relevant text exists in top K
        found = any(
            relevant_text in result["text"].casefold()
            for result in results
        )

        hit = int(found)

        print("Question:", question)
        print(f"Hit@{k}: {hit}")
        print("------------------------------")


if __name__ == "__main__":
    hit_rate_at_k(test_dataset, k=5)
