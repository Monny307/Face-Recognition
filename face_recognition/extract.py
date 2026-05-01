import os
import numpy as np
import pickle
from sklearn.preprocessing import normalize
from face_recognition.utils import load_model, get_embedding

def extract_gallery_embeddings(gallery_path='D:\PP\dataset\gallery'):
    """
    Extracts and saves embeddings for all gallery images.
    """
    model = load_model()
    gallery_embeddings = {}
    
    person_names = [d for d in os.listdir(gallery_path) if os.path.isdir(os.path.join(gallery_path, d))]
    
    for person_name in person_names:
        person_dir = os.path.join(gallery_path, person_name)
        person_embeddings = []
        for image_name in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_name)
            embedding = get_embedding(image_path, model)
            if embedding is not None:
                person_embeddings.append(embedding)
        
        if person_embeddings:
            # Calculate the mean of the normed embeddings
            mean_embedding = np.mean(person_embeddings, axis=0)
            # Re-normalize the mean embedding
            normalized_mean_embedding = normalize(mean_embedding.reshape(1, -1)).flatten()
            gallery_embeddings[person_name] = normalized_mean_embedding
            print(f"Processed gallery for {person_name}")

    with open('../gallery.pkl', 'wb') as f:
        pickle.dump(gallery_embeddings, f)
    print("Gallery embeddings saved to gallery.pkl")

if __name__ == '__main__':
    extract_gallery_embeddings()
