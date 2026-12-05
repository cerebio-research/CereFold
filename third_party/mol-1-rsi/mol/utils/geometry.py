import numpy as np
from scipy.spatial.transform import Rotation

def angle_3p(a, b, c):
    a = np.asarray(a)
    b = np.asarray(b)
    c = np.asarray(c)
    ab = b - a
    bc = c - b
    dot_product = np.dot(ab, bc)
    norm_ab = np.linalg.norm(ab)
    norm_bc = np.linalg.norm(bc)
    cos_theta = np.clip(dot_product / (norm_ab * norm_bc + 0.0001), -1, 1)
    theta_radians = np.arccos(cos_theta)
    theta_degrees = np.degrees(theta_radians)
    return theta_degrees

def random_transform(points, max_translation=1.0, apply_augmentation=False, centralize=True) -> np.ndarray:
    if centralize:
        points = points - points.mean(axis=0)
    if not apply_augmentation:
        return points
    translation = np.random.uniform(-max_translation, max_translation, size=3)
    R = Rotation.random().as_matrix()
    transformed_points = np.dot(points + translation, R.T)
    return transformed_points
