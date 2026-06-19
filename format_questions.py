import json
import re

with open("raw_questions.txt", "r", encoding="utf-8") as f:
    text = f.read()

questions = []
# split by \n\d+\.
chunks = re.split(r'\n(?=\d+\.)', '\n' + text)
chunks = [c.strip() for c in chunks if c.strip()]

for i, chunk in enumerate(chunks):
    lines = [L.strip() for L in chunk.split('\n') if L.strip()]
    q_text = lines[0]
    # remove the "1. " part
    q_text = re.sub(r'^\d+\.\s+', '', q_text)
    
    # some tricky questions might not be real docs
    expected = "Extracted Answer"
    is_out_of_domain = "moon" in q_text.lower() or "mona lisa" in q_text.lower() or "australia" in q_text.lower() or "planet" in q_text.lower()
    
    q_type = "factual"
    if i >= 20: q_type = "applied"
    if i >= 40: q_type = "reasoning"

    q_data = {
        "id": f"q_{i+1}",
        "question": q_text,
        "question_type": q_type,
        "expected_answer": "This information is not available in the provided document(s)." if is_out_of_domain else expected,
        "relevant_documents": [] if is_out_of_domain else ["manual.pdf"]
    }
    questions.append(q_data)

with open("evaluation/questions.json", "w", encoding="utf-8") as f:
    json.dump({"questions": questions}, f, indent=4)
print(f"Parsed {len(questions)} questions")
