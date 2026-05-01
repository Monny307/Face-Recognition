import os
import pickle
import numpy as np
from face_recognition.utils import load_model, get_embedding

def evaluate_recognition(test_path='D:\PP\dataset\gallery', gallery_path='../gallery.pkl', threshold=0.4):
    """
    Evaluates the face recognition system on the test dataset.
    """
    model = load_model()

    with open(gallery_path, 'rb') as f:
        gallery_embeddings = pickle.load(f)

    if not gallery_embeddings:
        print("Gallery is empty. Please run extract.py first.")
        return

    gallery_names = list(gallery_embeddings.keys())
    gallery_vectors = np.array(list(gallery_embeddings.values()))

    total_tests = 0
    total_correct = 0
    per_person_results = {name: {'correct': 0, 'total': 0} for name in gallery_names}
    per_person_results["unknown"] = {'correct': 0, 'total': 0}


    print("Starting evaluation...")
    person_names = [d for d in os.listdir(test_path) if os.path.isdir(os.path.join(test_path, d))]

    for person_name in person_names:
        person_dir = os.path.join(test_path, person_name)
        if person_name not in per_person_results:
             per_person_results[person_name] = {'correct': 0, 'total': 0}

        for image_name in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_name)
            
            ground_truth_name = person_name
            per_person_results[ground_truth_name]['total'] += 1
            total_tests += 1

            test_embedding = get_embedding(image_path, model)
            if test_embedding is None:
                print(f"Could not process image: {image_path}")
                predicted_name = "unknown"
            else:
                similarities = np.dot(gallery_vectors, test_embedding)
                best_similarity_index = np.argmax(similarities)
                best_similarity = similarities[best_similarity_index]

                if best_similarity >= threshold:
                    predicted_name = gallery_names[best_similarity_index]
                else:
                    predicted_name = "unknown"

            if predicted_name == ground_truth_name:
                total_correct += 1
                per_person_results[ground_truth_name]['correct'] += 1
            
            print(f"Test: {image_path}, Ground Truth: {ground_truth_name}, Predicted: {predicted_name}")

    print("\n--- Evaluation Results ---")
    for name, results in per_person_results.items():
        if results['total'] > 0:
            accuracy = (results['correct'] / results['total']) * 100
            print(f"Accuracy for {name}: {accuracy:.2f}% ({results['correct']}/{results['total']})")

    overall_accuracy = (total_correct / total_tests) * 100 if total_tests > 0 else 0
    print(f"\nOverall Accuracy: {overall_accuracy:.2f}% ({total_correct}/{total_tests})")

if __name__ == '__main__':
    evaluate_recognition()
