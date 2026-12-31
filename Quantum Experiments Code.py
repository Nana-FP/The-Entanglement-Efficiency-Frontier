"""Quantum feature map experiments - optimized for speed."""
import numpy as np, json, time, os, warnings
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, silhouette_score
from scipy.linalg import eigh
warnings.filterwarnings('ignore')

D = "/home/user/workspace/entanglement_efficiency_frontier/data"
R = "/home/user/workspace/entanglement_efficiency_frontier/results"
os.makedirs(R, exist_ok=True)
NPC = 25  # samples per class

def build_fm(nq, et, reps=2):
    x = ParameterVector('x', nq)
    qc = QuantumCircuit(nq)
    for _ in range(reps):
        for i in range(nq): qc.h(i)
        for i in range(nq): qc.rz(2*x[i], i)
        if et == 'none': pass
        elif et == 'linear':
            for i in range(nq-1): qc.rzz(2*x[i]*x[i+1], i, i+1)
        elif et == 'circular':
            for i in range(nq): qc.rzz(2*x[i]*x[(i+1)%nq], i, (i+1)%nq)
        elif et == 'full':
            for i in range(nq):
                for j in range(i+1, nq): qc.rzz(2*x[i]*x[j], i, j)
    return qc

def compute_kernel(fm, X):
    n = X.shape[0]
    params = sorted(fm.parameters, key=lambda p: p.name)
    dim = 2**fm.num_qubits
    svs = np.zeros((n, dim), dtype=complex)
    for i in range(n):
        pv = {params[j]: X[i, j % len(params)] for j in range(len(params))}
        bc = fm.assign_parameters(pv)
        svs[i] = Statevector(bc).data
    return np.abs(svs @ svs.conj().T)**2

def ka(K, y):
    Ki = np.outer(y, y).astype(float)
    return float(np.sum(K*Ki)/(np.linalg.norm(K)*np.linalg.norm(Ki)+1e-10))

def cs(K, y):
    Kc = K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()
    ev, evec = eigh(Kc)
    idx = np.argsort(ev)[::-1][:2]
    emb = evec[:, idx] * np.sqrt(np.maximum(ev[idx], 0))
    try: return float(silhouette_score(emb, y))
    except: return 0.0

def cx(fm):
    n2q = sum(1 for inst in fm.data if len(inst.qubits) >= 2)
    return fm.depth(), n2q, len(fm.data)

def mw(sv, nq):
    """Meyer-Wallach entanglement measure (0=product, 1=max entangled)."""
    psi = sv.reshape([2]*nq)
    t = 0.0
    for k in range(nq):
        # Move qubit k to first position
        psi_t = np.moveaxis(psi, k, 0)
        # Reshape to (2, rest) and compute reduced density matrix
        psi_t = psi_t.reshape(2, -1)
        rho_k = psi_t @ psi_t.conj().T
        purity = np.real(np.trace(rho_k @ rho_k))
        t += 2*(1 - purity)
    return float(t/nq)

def avg_mw(fm, X, nq, ns=8):
    params = sorted(fm.parameters, key=lambda p: p.name)
    if X.shape[0] > ns:
        idx = np.random.choice(X.shape[0], ns, replace=False)
        Xs = X[idx]
    else: Xs = X
    t = 0.0
    for i in range(len(Xs)):
        pv = {params[j]: Xs[i, j % len(params)] for j in range(len(params))}
        bc = fm.assign_parameters(pv)
        t += mw(Statevector(bc).data, nq)
    return t/len(Xs)

def eval_clf(K, y, nf=5):
    ns = min(nf, min(np.bincount(y)))
    kf = StratifiedKFold(n_splits=ns, shuffle=True, random_state=42)
    f1s, accs = [], []
    for tr, te in kf.split(K, y):
        clf = SVC(kernel='precomputed', C=1.0)
        clf.fit(K[np.ix_(tr, tr)], y[tr])
        yp = clf.predict(K[np.ix_(te, tr)])
        f1s.append(f1_score(y[te], yp, average='weighted'))
        accs.append(accuracy_score(y[te], yp))
    return float(np.mean(f1s)), float(np.std(f1s)), float(np.mean(accs)), float(np.std(accs))

def subset(X, y, npc=25):
    np.random.seed(42)
    ti, ni = np.where(y==1)[0], np.where(y==0)[0]
    st = np.random.choice(ti, min(npc, len(ti)), replace=False)
    sn = np.random.choice(ni, min(npc, len(ni)), replace=False)
    s = np.concatenate([st, sn])
    np.random.shuffle(s)
    return X[s], y[s]

def scale(X):
    Xs = np.copy(X)
    for i in range(X.shape[1]):
        cmin, cmax = X[:,i].min(), X[:,i].max()
        if cmax-cmin > 0: Xs[:,i] = 2*np.pi*(X[:,i]-cmin)/(cmax-cmin)
    return Xs

def run_q(nq):
    data = np.load(f"{D}/processed_data_{nq}q.npz")
    X, y = data['X'], data['y']
    Xs, ys = subset(X, y, NPC)
    Xsc = scale(Xs)
    print(f"  {nq}q: {Xs.shape[0]} samples ({sum(ys==1)} tumor, {sum(ys==0)} normal)")
    results = []
    bka = None
    for et in ['none', 'linear', 'circular', 'full']:
        t0 = time.time()
        fm = build_fm(nq, et)
        d, n2q, tot = cx(fm)
        K = compute_kernel(fm, Xsc)
        a = ka(K, ys)
        s = cs(K, ys)
        if et == 'none': bka = a
        f1m, f1s, am, as_ = eval_clf(K, ys)
        m = avg_mw(fm, Xsc, nq, 8)
        nd = 0.0
        for nr in [0.01, 0.03, 0.05]:
            Kn = K + np.random.normal(0, nr*0.3, K.shape)
            np.fill_diagonal(Kn, 1.0)
            Kn = np.clip(Kn, 0, 1)
            nf1, _, _, _ = eval_clf(Kn, ys)
            if nr == 0.05: nd = f1m - nf1
        dka = a - bka
        res = 1.0*n2q + 0.5*d + 2.0*nd
        ees = float(dka/res) if res > 0 else float(dka)
        results.append({
            'n_qubits': nq, 'entanglement': et,
            'kernel_alignment': a, 'class_separability': s,
            'f1_mean': f1m, 'f1_std': f1s, 'accuracy_mean': am, 'accuracy_std': as_,
            'meyer_wallach': m, 'circuit_depth': d, 'n_2q_gates': n2q, 'total_gates': tot,
            'noise_degradation': float(nd), 'ees': ees, 'elapsed': time.time()-t0
        })
        print(f"    [{et}] F1={f1m:.4f}, KA={a:.4f}, MW={m:.4f}, EES={ees:.6f}, 2q={n2q}, d={d}, t={time.time()-t0:.1f}s")
    return results

def classical():
    results = []
    for nq in [4, 6, 8]:
        data = np.load(f"{D}/processed_data_{nq}q.npz")
        X, y = data['X'], data['y']
        Xs, ys = subset(X, y, NPC)
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for name, clf in [('Linear SVM', SVC(kernel='linear', C=1.0)),
                           ('RBF SVM', SVC(kernel='rbf', C=1.0)),
                           ('LogReg', LogisticRegression(max_iter=1000)),
                           ('RF', RandomForestClassifier(n_estimators=100, random_state=42))]:
            f1s = []
            for tr, te in kf.split(Xs, ys):
                c = type(clf)(**clf.get_params())
                c.fit(Xs[tr], ys[tr])
                f1s.append(f1_score(ys[te], c.predict(Xs[te]), average='weighted'))
            results.append({'n_qubits': nq, 'method': name,
                            'f1_mean': float(np.mean(f1s)), 'f1_std': float(np.std(f1s))})
            print(f"  {name} ({nq}q): F1={np.mean(f1s):.4f}")
    return results

if __name__ == '__main__':
    print("="*50)
    print("QUANTUM FEATURE MAP EXPERIMENTS")
    print("="*50)
    print("\n--- Classical Baselines ---")
    cl = classical()
    print("\n--- Quantum Experiments ---")
    qa = []
    for nq in [4, 6, 8]:
        print(f"\n{'='*40}")
        qa.extend(run_q(nq))
    with open(f"{R}/experiment_results.json", 'w') as f:
        json.dump({'classical': cl, 'quantum': qa, 'meta': {'n_per_class': NPC, 'task': 'DLBCL vs GTEx WB'}}, f, indent=2)
    print(f"\nDone! Saved to {R}/experiment_results.json")
