import pickle
import numpy as np
import argparse
from face_recognition.utils import load_model, get_embedding

def identify_face(image_path, gallery_path='../gallery.pkl', threshold=0.4):
    """
    Identifies a face from a given image path.
    """
    model = load_model()
    
    with open(gallery_path, 'rb') as f:
        gallery_embeddings = pickle.load(f)
        
    if not gallery_embeddings:
        print("Gallery is empty. Please run extract.py first.")
        return

    test_embedding = get_embedding(image_path, model)
    if test_embedding is None:
        print(f"No face found or could not process image: {image_path}")
        return "unknown"

    best_match_name = "unknown"
    best_similarity = -1

    gallery_names = list(gallery_embeddings.keys())
    gallery_vectors = np.array(list(gallery_embeddings.values()))

    # Cosine similarity (dot product of L2-normalized vectors)
    similarities = np.dot(gallery_vectors, test_embedding)
    
    best_similarity_index = np.argmax(similarities)
    best_similarity = similarities[best_similarity_index]

    if best_similarity >= threshold:
        best_match_name = gallery_names[best_similarity_index]
        
    print(f"Image: {image_path}")
    print(f"Best match: {best_match_name} with similarity: {best_similarity:.4f}")
    
    return best_match_name

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Identify a face from an image.')
    parser.add_argument('image_path', type=str, help='Path to the image for identification.')
    args = parser.parse_args()
    
    identify_face(args.image_path)
