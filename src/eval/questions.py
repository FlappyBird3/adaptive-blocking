import yaml


def load_questions(path):
    """Return the free-form EM questions, skipping the JSON and template variants."""
    with open(path, encoding="utf-8") as f:
        items = yaml.safe_load(f)

    questions = []
    for item in items:
        if "paraphrases" not in item:
            continue
        if "json" in item["id"] or "template" in item["id"]:
            continue
        for text in item["paraphrases"]:
            questions.append({"id": item["id"], "text": text})
    return questions