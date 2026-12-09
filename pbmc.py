"""PBMC 3k from 10x Genomics, filtered, log normalised, top 1,000 variable genes."""
import io, os, subprocess, tarfile
import numpy as np, scipy.io, scipy.sparse as sp

URL = "https://cf.10xgenomics.com/samples/cell-exp/1.1.0/pbmc3k/pbmc3k_filtered_gene_bc_matrices.tar.gz"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load():
    out = os.path.join(DATA, "pbmc3k_hvg1000.npy")
    if os.path.exists(out):
        return np.load(out)
    os.makedirs(DATA, exist_ok=True)
    tarp = os.path.join(DATA, "pbmc3k.tar.gz")
    if not os.path.exists(tarp):
        # 10x answers the default Python user agent with 403, so use curl
        subprocess.run(["curl", "-fsSL", "-A", "Mozilla/5.0", URL, "-o", tarp], check=True)
    with tarfile.open(tarp) as tf:
        mtx = [n for n in tf.getnames() if n.endswith("matrix.mtx")][0]
        X = scipy.io.mmread(io.BytesIO(tf.extractfile(mtx).read())).T.tocsr()
    X = X[np.asarray((X > 0).sum(axis=1)).ravel() >= 200]
    X = X[:, np.asarray((X > 0).sum(axis=0)).ravel() >= 3]
    X = sp.diags(1e4 / np.asarray(X.sum(axis=1)).ravel()) @ X
    X = X.log1p().toarray()
    X = X[:, np.argsort(X.var(axis=0))[::-1][:1000]]
    A = X.T.astype(np.float64)  # genes x cells, so the bootstrap resamples cells
    np.save(out, A)
    return A
