import insightface
import cv2
import numpy as np

def load_model():
    """
    Loads the ArcFace model for face analysis.
    """
    # For CPU usage
    model = insightface.app.FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    # For GPU usage, comment the line above and uncomment the line below
    # model = insightface.app.FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider'], provider_options=[{'device_id': 0}])
    model.prepare(ctx_id=-1)  # Use -1 for CPU, 0 for GPU
    return model

def get_embedding(image_path, model):
    """
    Gets the face embedding for a single image.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None
    faces = model.get(img)
    if not faces:
        return None
    # Assuming one face per image for simplicity
    embedding = faces[0].normed_embedding
    return embedding
