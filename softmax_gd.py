import autograd.numpy as np
from autograd import grad

def model(X, W):
    a = W[0] + np.dot(X, W[1:])
    return a
 
 
def standard_normalize(X, means=None, standard_deviations=None):
    if means is None:
        means = np.mean(X, axis=0, keepdims=True)
    if standard_deviations is None:
        standard_deviations = np.std(X, axis=0, keepdims=True)
        standard_deviations[standard_deviations == 0.0] = 1.0
    return (X - means) / standard_deviations
 
 
def softmax(W, X, y, lam=0.0):
    all_evals = model(X, W)
    max_eval = np.max(all_evals, axis=1, keepdims=True)
    a = max_eval[:, 0] + np.log(np.sum(np.exp(all_evals - max_eval), axis=1))   # log sum_c exp(score_c)
    b = all_evals[np.arange(np.size(y)), y.astype(int).flatten()]                # score of the true class
    return np.mean(a - b) + lam * np.sum(W[1:] ** 2)
 
 
def count_misclassifications(W, X, y):
    prediction = model(X, W)
    y_pred = np.argmax(prediction, axis=1)
    return np.sum((y_pred != y).astype(int))
 
 
def lipschitz_alpha(X, lam=0.0):
    """Fixed step length alpha = 1/L for gradient descent on softmax.
    Every matrix diag(p) - p p^T has largest eigenvalue <= 1/2, so the Hessian of the mean
    cross-entropy is bounded by 0.5 * lambda_max([1 X]^T [1 X] / N); the L2 term adds 2*lam.
    A step of 1/L therefore decreases the cost on every full-batch step (conservative; for
    mini-batches it is a sensible, safe default).  X is the NORMALIZED data matrix.
    """
    Xo = np.hstack([np.ones((len(X), 1)), X])
    lmax = np.linalg.eigvalsh(Xo.T @ Xo / len(Xo))[-1]
    return 1.0 / (0.5 * lmax + 2.0 * lam)
 
 

def minibatch_training(X, y, epochs=30, batch_size=256, alpha=0.1, lam=0.0,
                       X_val=None, y_val=None, W=None, seed=0, print_every=5):
    
    y = np.asarray(y).astype(int).flatten()
    n, d = X.shape
    C = int(y.max()) + 1
    W = np.ones((d + 1, C)) if W is None else W.copy()
    if alpha == "auto":
        alpha = lipschitz_alpha(X, lam)
    batch_size = n if batch_size is None else min(int(batch_size), n)
 
    gradient = grad(softmax)
    rng = np.random.default_rng(seed)
 
    best_W = W.copy()
    best_cost = softmax(W, X, y, lam)
    cost_history, misclassifications, val_misclassifications = [], [], []
 
    for epoch in range(epochs):
        indices = rng.permutation(n)
        X_shuffled = X[indices]
        y_shuffled = y[indices]
 
        for i in range(0, n, batch_size):
            X_batch = X_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]
            W -= alpha * gradient(W, X_batch, y_batch, lam)
 
        current_cost = softmax(W, X, y, lam)
        cost_history.append(float(current_cost))
        misclassifications.append(int(count_misclassifications(W, X, y)))
        if X_val is not None:
            val_misclassifications.append(int(count_misclassifications(W, X_val, y_val)))
 
        if current_cost < best_cost:
            best_W = W.copy()
            best_cost = current_cost
        if print_every and (epoch + 1) % print_every == 0:
            msg = f"Epoch {epoch + 1:4d} | Cost: {current_cost:.4f} | Misclassified: {misclassifications[-1]}/{n}"
            if X_val is not None:
                msg += f" | Val misclassified: {val_misclassifications[-1]}/{len(y_val)}"
            print(msg)
 
    return best_W, cost_history, misclassifications, val_misclassifications
 

def _softmax_probs(s):
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)
 
 
class SoftmaxClassifier:
    def __init__(self, lam=1e-3, alpha="auto", epochs=30, batch_size=256, seed=0):
        self.lam, self.alpha, self.epochs = lam, alpha, epochs
        self.batch_size, self.seed = batch_size, seed
 
    def fit(self, X, y, X_val=None, y_val=None, print_every=0):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.means_ = X.mean(axis=0, keepdims=True)
        self.stds_ = X.std(axis=0, keepdims=True)
        self.stds_[self.stds_ == 0.0] = 1.0
        Xn = standard_normalize(X, self.means_, self.stds_)
        kw = {}
        if X_val is not None:
            kw = dict(X_val=standard_normalize(np.asarray(X_val, float), self.means_, self.stds_),
                      y_val=np.searchsorted(self.classes_, y_val))
        (self.W_, self.cost_history_, self.misclassifications_,
         self.val_misclassifications_) = minibatch_training(
            Xn, y_idx, epochs=self.epochs, batch_size=self.batch_size, alpha=self.alpha,
            lam=self.lam, seed=self.seed, print_every=print_every, **kw)
        return self
 
    def decision_function(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return model(standard_normalize(X, self.means_, self.stds_), self.W_)
 
    def predict_proba(self, X):
        return _softmax_probs(self.decision_function(X))
 
    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]
 
 
def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
 
def precision(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    for c in np.unique(y_true):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
    return float(tp / (tp + fp)) if (tp + fp) != 0 else 0.0

 
def blocked_folds(y, k=3):
    """k cross-validation folds made of contiguous blocks within each class.
    The images are consecutive video frames (file names are timestamps ~0.1 s apart), so a random
    split puts near-duplicate frames in both train and validation and inflates accuracy.  Splitting
    each class (kept in its original order) into k contiguous chunks, and using chunk j of every
    class as fold j, avoids that.
    """
    y = np.asarray(y)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        for j, chunk in enumerate(np.array_split(np.flatnonzero(y == c), k)):
            folds[j].extend(chunk.tolist())
    return [np.array(sorted(f)) for f in folds]
 
 
def cross_validate_lambda(X, y, lams, k=3, **model_kw):
    folds = blocked_folds(y, k)
    table = []
    for lam in lams:
        accs, f1s = [], []
        for j in range(k):
            va = folds[j]
            tr = np.concatenate([folds[i] for i in range(k) if i != j])
            m = SoftmaxClassifier(lam=lam, **model_kw).fit(X[tr], y[tr])
            pred = m.predict(X[va])
            accs.append(accuracy(y[va], pred)); f1s.append(precision(y[va], pred))
        table.append({"lam": lam, "cv_acc": float(np.mean(accs)), "cv_precision": float(np.mean(f1s))})
    best = max(table, key=lambda r: r["cv_precision"])["lam"]
    return best, table
 
 
def plot_training(cost_history, misclassifications, val_misclassifications=None,
                  n_train=None, n_val=None, title="Mini-Batch Gradient Descent on the Multiclass Softmax Cost"):
    import matplotlib.pyplot as plt
    epochs = np.arange(1, len(cost_history) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(epochs, cost_history, marker="o", ms=3)
    ax[0].set_title("Cost History")
    ax[0].set_ylabel("Multiclass Softmax Cost")
    
    n_train = n_train or 1
    ax[1].plot(epochs, np.array(misclassifications) / n_train, marker="o", ms=3, label="train")
    if val_misclassifications:
        ax[1].plot(epochs, np.array(val_misclassifications) / (n_val or 1), marker="o", ms=3, label="validation")
    ax[1].set_title("Misclassification Rate")
    ax[1].set_yscale("symlog", linthresh=1e-3); ax[1].legend()
    
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3)
    fig.suptitle(title); fig.tight_layout()
    return fig
 
 
