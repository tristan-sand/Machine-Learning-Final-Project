from pathlib import Path
import hashlib
import json
import time
import warnings

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tqdm.auto import tqdm
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

from softmax_gd import (SoftmaxClassifier, cross_validate_lambda, blocked_folds,
                        plot_training, accuracy, precision)

DEBUG = False
SEED = 42
rng = np.random.default_rng(SEED)

DATA = Path("Data")
TRAIN = DATA / "train"
TEST = DATA / "test"
MODEL_PATH = Path("asl_model.joblib")

# Set QUICK=True for fast training (good for debugging)
QUICK = False
STATIC_ONLY = False
PER_CLASS_TRAIN = 60 if QUICK else 1000
PER_CLASS_TEST = 30 if QUICK else 250

# Sets the range of saturations to attempt to get exactly 21 components
RED_S_MIN_CANDIDATES = (190, 200, 180, 210, 220, 230)
RED_V_MIN = 35
MIN_COMPONENT_AREA = 5
EXPECTED_NODES = 21

# Cache settings
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_VERSION = "nodes_v1"

# Require enough successfully extracted examples for cross-validation. 
# Classes below this count are excluded with a report.
MIN_PER_CLASS = 10 if QUICK else 20

SAMPLE_IMAGE = Path("ASL_sample_reference.jpg")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SKIP = {"J", "Z"} if STATIC_ONLY else set()

def list_images(root, per_class=None, seed=SEED):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found {root.resolve()}\n"
                                "Expected Data/train/<letter>/ and Data/test/<letter>/.")
        
    local_rng = np.random.default_rng(seed)
    paths, labels = [], []
    
    # iterate through all (included) letters
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    for class_dir in class_dirs:
        label = class_dir.name.upper()
        if label in SKIP:
            continue
        files = sorted(file for file in class_dir.iterdir())
        if not files:
            continue
        
        # choose fraction of full data set
        if per_class is not None and len(files) > per_class:
            chosen = local_rng.choice(len(files), size=per_class, replace=False)
            files = [files[i] for i in sorted(chosen)]
        
        # append to returns
        paths.extend(files)
        labels.extend([label] * len(files))
        
        if not paths:
            raise ValueError(f"No images found under {root.resolve()}")
        
    return paths, np.asarray(labels, dtype=str)



def red_mask_hsv(image_bgr, saturation_min=190, value_min=RED_V_MIN):
    # convert to hsv color scheme
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # define color regions that the nodes lie in
    lower_red_1 = np.array([0, saturation_min, value_min], dtype=np.uint8)
    upper_red_1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_red_2 = np.array([170, saturation_min, value_min], dtype=np.uint8)
    upper_red_2 = np.array([179, 255, 255], dtype=np.uint8)
    
    # define both image masks and combine
    mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
    mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
    return cv2.bitwise_or(mask1, mask2)


def connected_red_components(image_bgr, saturation_min, min_area=MIN_COMPONENT_AREA):
    # mask out all red regions (nodes)
    mask = red_mask_hsv(image_bgr, saturation_min=saturation_min)
    # finds the center and boundary region of each node in the image
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    h, w = image_bgr.shape[:2]
    max_area = max(100, int(0.01*h*w))
    components = []
    
    for component_id in range(1, count): # 0 is the background
        x, y, bw, bh, area = stats[component_id]
        # if area of node is within allowable range
        # save the node's position and area
        if min_area <= area <= max_area:
            cx, cy = centroids[component_id]
            components.append({
                "x": float(cx),
                "y": float(cy),
                "area": int(area),
                "bbox": (int(x), int(y), int(bw), int(bh))
            })
        # sort by positions and return all nodes
        components.sort(key=lambda p: (p["y"], p["x"]))
        points_xy = np.asarray([(p["x"], p["y"]) for p in components], dtype=np.float32)
    return mask, points_xy, components
    

def extract_nodes(image_path, exepcted_nodes=EXPECTED_NODES):
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Count not read image: {image_path}")
    attempts = []
    for saturation_min in RED_S_MIN_CANDIDATES:
        # find all nodes for a given saturation
        mask, points_xy, components = connected_red_components(image_bgr, saturation_min=saturation_min)
        attempts.append((saturation_min, len(components)))
        
        if len(components) == exepcted_nodes:
            return points_xy, {
                "image_bgr": image_bgr,
                "red_mask": mask,
                "components:": components,
                "saturation_min": saturation_min
            }
            
    raise ValueError(
        f"Expected {exepcted_nodes} red nodes, but no tested threshold produced that count...\n"
        f"Attempts: {attempts}"
    )
        
def make_light_stroke_diagnostic(image_bgr, saturation_max=120, top_hat_threshold=12):
    # convert to hsv and grayscale
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    k = max(9, int(round(min(gray.shape[:2]) * 0.07)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    mask = ((top_hat >= top_hat_threshold)
        & (gray >= 130)
        & (hsv[:, :, 1] <= saturation_max)).astype(np.uint8) * 255
    return mask
        
        
def preview_nodes(image_path):
    points_xy, info = extract_nodes(image_path)
    image = info["image_bgr"]
    overlay = image.copy()
    
    for node_id, (x, y) in enumerate(points_xy):
        # add green circle at predicted node
        p = (int(round(x)), int(round(y)))
        cv2.circle(overlay, p, 7, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(overlay, str(node_id), (p[0] + 6, p[1]-5), 
                    cv2.FONT_HERSHEY_COMPLEX, 0.38, (0, 255, 0), 1, cv2.LINE_AA)

    # create and save preview image
    line_mask = make_light_stroke_diagnostic(image)
    fig, axs = plt.subplots(1, 4, figsize=(17, 5))
    axs[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axs[0].set_title("Original Data Image")
    
    axs[1].imshow(info["red_mask"], cmap="gray")
    axs[1].set_title(f"Red Mask (saturation >= {info['saturation_min']})")
    
    axs[2].imshow(line_mask, cmap="gray")
    axs[2].set_title("Light-Strokes Only")
    
    axs[3].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axs[3].set_title(f"{len(points_xy)} Detected Node Centers")
    for ax in axs:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/Sample_Image_Preview.png", dpi=200, bbox_inches="tight")
    
    return points_xy, info



def _cache_signature(paths):
    h = hashlib.sha256()

    # Include extraction settings and cache version
    settings = (
        CACHE_VERSION,
        RED_S_MIN_CANDIDATES,
        RED_V_MIN,
        MIN_COMPONENT_AREA,
        EXPECTED_NODES
    )

    h.update(str(settings).encode())

    for p in paths:
        p = Path(p)
        try:
            stat = p.stat()
            h.update(f"{p.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        except OSError:
            h.update(str(p).encode())

    return h.hexdigest()[:14]




def extract_dataset(paths, labels=None, split_name="data", use_cache=True):
    cache_path = CACHE_DIR / f"cache_nodes_{split_name}_{_cache_signature(paths)}.npz"

    # load cache if it exists
    if use_cache and cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                nodes = cached["nodes"].copy()
                success = cached["success"].astype(bool)
                errors = [json.loads(item) for item in cached["errors"].tolist()]

            if nodes.shape != (len(paths), EXPECTED_NODES, 2):
                raise ValueError("Cached coordinate shape is incorrect.")

            print(f"Loaded node cache: {cache_path.name}")
            return nodes, success, errors

        except Exception as exc:
            print("Existing cache could not be loaded:", exc)
            print("A new cache will be created.")

    nodes = np.full((len(paths), EXPECTED_NODES, 2), np.nan, dtype=np.float32)
    errors = []

    for i, path in enumerate(tqdm(paths, desc=f"Extracting {split_name} nodes")):
        try:
            points_xy, _ = extract_nodes(path)
            nodes[i] = points_xy

        except Exception as exc:
            label = labels[i] if labels is not None else None
            errors.append({
                "index": i,
                "path": str(path),
                "label": str(label) if label is not None else None,
                "error": str(exc)
            })

    success = np.isfinite(nodes).all(axis=(1, 2))

    # save cache
    if use_cache:
        serialized_errors = np.asarray([json.dumps(item) for item in errors], dtype=str)
        np.savez_compressed(
            cache_path,
            nodes=nodes,
            success=success,
            errors=serialized_errors
        )
        print(f"Saved node cache: {cache_path.name}")

    return nodes, success, errors


def prepare_training_data(train_paths, y_train_all, test_paths, y_test_all):
    # extract or load training data
    X_train_all, detected_train, train_errors = extract_dataset(
        train_paths, y_train_all, split_name="train"
    )

    # extract or load testing data
    X_test_all, detected_test, test_errors = extract_dataset(
        test_paths, y_test_all, split_name="test"
    )

    # display extraction results
    print(f"Training extraction success: {detected_train.mean():.1%} ({detected_train.sum()}/{len(detected_train)})")
    print(f"Test extraction success:     {detected_test.mean():.1%} ({detected_test.sum()}/{len(detected_test)})")

    if train_errors and DEBUG:
        print("\nFirst training extraction failures:")
        print(pd.DataFrame(train_errors).head(15))

    if test_errors and DEBUG:
        print("\nFirst test extraction failures:")
        print(pd.DataFrame(test_errors).head(15))
        
    X_train = X_train_all[detected_train]
    y_train = y_train_all[detected_train]
    X_test = X_test_all[detected_test]
    y_test = y_test_all[detected_test]
    
    # remove all classes that have too few training samples
    train_counts = pd.Series(y_train).value_counts().sort_index()
    keep_classes = train_counts[train_counts >= MIN_PER_CLASS].index.to_numpy()
    dropped_classes = sorted(set(y_train_all) - set(keep_classes))
    
    if dropped_classes:
        print(f"Dropping classes with fewer than {MIN_PER_CLASS} extracted training samples:", dropped_classes)
        
    keep_train = np.isin(y_train, keep_classes)
    keep_test = np.isin(y_test, keep_classes)
    X_train, y_train = X_train[keep_train], y_train[keep_train]
    X_test, y_test = X_test[keep_test], y_test[keep_test]
    
    final_counts = pd.Series(y_train).value_counts().sort_index()
    if final_counts.min() < 2:
        raise ValueError("Every retained class needs at least two training examples.")
    
    return X_train, y_train, X_test, y_test
    
    
    
""" 
GEOMETRIC FEATURE ENGINEERING
"""
def normalize_point_cloud(points_xy):
    points_xy = np.asarray(points_xy, dtype=np.float32)
    if points_xy.shape != (EXPECTED_NODES, 2):
        raise ValueError(f"Expected ({EXPECTED_NODES}, 2) points, got {points_xy.shape}")
    
    centered = points_xy - points_xy.mean(axis=0, keepdims=True)
    rms_radius = np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
    if not np.isfinite(rms_radius) or rms_radius < 1e-8:
        raise ValueError("All points lie on nearly the same point")
    
    # normalize the positions
    return centered / rms_radius

# distance between each pair of points
def pairwise_distance_features(points_xy):
    p = normalize_point_cloud(points_xy)
    # find the distance between each point
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
    # keep only upper half triangle to remove degeneracies
    upper = d[np.triu_indices(EXPECTED_NODES, k=1)]
    # should return 210 values
    return np.sort(upper.astype(np.float32))

# position of each point
def spatial_sorted_features(points_xy):
    p = normalize_point_cloud(points_xy)
    order = np.lexsort((p[:, 0], p[:, 1]))
    # flatten 2D spatial information in 1D
    # should return 42 values
    return p[order].reshape(-1).astype(np.float32) 

def combined_features(points_xy):
    # 42 + 210 = 252
    return np.concatenate([
        pairwise_distance_features(points_xy),
        spatial_sorted_features(points_xy)
    ])

# options for features
FEATURES = {
    "pairwise_distances": pairwise_distance_features,
    "spatial_sorted": spatial_sorted_features,
    "combined": combined_features,
}
# "pairwise_distances" | "spatial_sorted" | "combined"
FEATURE_NAME = "combined"

def build_features(points, feature_name=FEATURE_NAME):
    """(P, 21, 2) node coordinates -> (P, n_features) feature matrix."""
    fp = FEATURES[feature_name]
    return np.stack([fp(p) for p in points])


"""
TRAINING AND EVALUATION
"""

def train(X_train, y_train, X_test, y_test, lams=None, cv_folds=3, 
          epochs=None, batch_size=256):
    epochs = epochs or (10 if QUICK else 100)
    lams = lams or ((1e-3,) if QUICK else (1e-4, 1e-3, 1e-2))
    
    # cross validation to find best regularization value
    if len(lams) > 1:
        best_lam, cv_table = cross_validate_lambda(X_train, y_train, lams, k=cv_folds,
                                                   epochs=epochs, batch_size=batch_size)
        print(pd.DataFrame(cv_table).round(4).to_string(index=False))
    else:
        best_lam = lams[0]
    print(f"Using lambda = {best_lam:g}")
    
    # split into validation and training
    folds = blocked_folds(y_train, cv_folds)
    va = folds[0]
    tr = np.concatenate(folds[1:])
    
    curve_model = SoftmaxClassifier(lam=best_lam, epochs=epochs, batch_size=batch_size).fit(
        X_train[tr], y_train[tr], X_val=X_train[va], y_val=y_train[va], print_every=max(1, epochs // 5))
    plot_training(curve_model.cost_history_, curve_model.misclassifications_,
                  curve_model.val_misclassifications_, n_train=len(tr), n_val=len(va))
    plt.savefig("outputs/training_curve.png", dpi=200, bbox_inches="tight")
    
    t0 = time.perf_counter()
    model = SoftmaxClassifier(lam=best_lam, epochs=epochs, batch_size=batch_size).fit(X_train, y_train)
    print(f"Final fit: {time.perf_counter() - t0:.1f}s, final cost {model.cost_history_[-1]:.4f}")
 
    pred = model.predict(X_test)
    info = {"lam": best_lam, 
            "test_acc": accuracy(y_test, pred), 
            "test_precision":  precision(y_test, pred)}
    print(f"Test Accuracy {info['test_acc']:.4f}   Precision {info['test_precision']:.4f}")
    
    return model, info
    
def save_model(model, info, path=MODEL_PATH):
    joblib.dump({"model": model, 
                 "feature_name": FEATURE_NAME, 
                 **info}, 
                path)
    print("Saved:", Path(path).resolve())
    
    
def confusion_matrix(model, X_test, y_test):
    test_predictions = model.predict(X_test)

    print("\nClassification report:")
    print(classification_report(y_test, test_predictions, zero_division=0))

    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_predictions,
        labels=sorted(np.unique(y_train)),
        xticks_rotation=45,
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"Softmax Classifier — {FEATURE_NAME}")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=200, bbox_inches="tight")



if __name__ == "__main__":

    train_paths, y_train_all = list_images(TRAIN, PER_CLASS_TRAIN)
    test_paths, y_test_all = list_images(TEST, PER_CLASS_TEST, SEED + 1)

    # check that all letters are loaded correctly
    if DEBUG:
        print(pd.Series(y_train_all).value_counts().sort_index().rename("Train Images").to_frame())

    # check the sample image
    if SAMPLE_IMAGE.exists():
        sample_points, sample_info = preview_nodes(SAMPLE_IMAGE)
        assert sample_points.shape == (21, 2)
    else:
        print(f"Reference image not found at {SAMPLE_IMAGE.resolve()}. ")

    X_train, y_train, X_test, y_test = prepare_training_data(train_paths=train_paths, 
                                                             y_train_all=y_train_all, 
                                                             test_paths=test_paths, 
                                                             y_test_all=y_test_all)
    
    X_train = build_features(X_train)
    X_test = build_features(X_test)
    
    model, info = train(X_train, y_train, X_test, y_test)
    confusion_matrix(model, X_test, y_test)
    save_model(model, info)
    
    
    

        
    





