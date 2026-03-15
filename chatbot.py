import json
import random
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load AI model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load intents
with open("intents.json") as file:
    data = json.load(file)

# Store patterns and tags
patterns = []
tags = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(intent["tag"])

# Convert patterns to embeddings
pattern_embeddings = model.encode(patterns)

def get_response(user_input):
    user_embedding = model.encode([user_input])
    similarities = cosine_similarity(user_embedding, pattern_embeddings)

    best_match_index = np.argmax(similarities)
    best_score = similarities[0][best_match_index]

    if best_score < 0.5:
        return "Sorry, I didn't understand that."

    tag = tags[best_match_index]

    for intent in data["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

print("Chatbot is running. Type 'quit' to stop.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "quit":
        print("Bot: Goodbye!")
        break

    response = get_response(user_input)
    print("Bot:", response)