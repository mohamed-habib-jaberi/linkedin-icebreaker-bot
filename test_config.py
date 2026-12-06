"""Print configuration without invoking remote models."""
import config

if __name__ == "__main__":
    print("Initial Facts Template defined:", bool(config.INITIAL_FACTS_TEMPLATE))
    print("User Question Template defined:", bool(config.USER_QUESTION_TEMPLATE))
    print("Chunk Size:", config.CHUNK_SIZE)
    print("Similarity Top K:", config.SIMILARITY_TOP_K)
