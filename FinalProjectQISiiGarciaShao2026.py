"""
Authors: Chuck Garcia and Yang Shao
Institution: University of Texas at Austin
Description: Numerical verification of the Detectability Lemma via repeated
             projective measurements on a randomly generated frustration-free
             Hamiltonian.
References: ChatGPT consulted for debugging, formatting, and graphing.
            All other code developed by the authors.
"""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import sympy as sp


def embed_local(local_op, qubits_involved, qc):
    """
    Embed a 2^k x 2^k operator acting on `qubits_involved` into the full
    2^qc x 2^qc Hilbert space, with identity on the other qubits.
    """
    k = len(qubits_involved)
    dim = 2**qc

    not_involved = [q for q in range(qc) if q not in qubits_involved]

    full = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        for j in range(dim):
            i_bits = [(i >> (qc - 1 - q)) & 1 for q in range(qc)]
            j_bits = [(j >> (qc - 1 - q)) & 1 for q in range(qc)]

            if any(i_bits[q] != j_bits[q] for q in not_involved):
                continue

            i_local = sum(
                i_bits[q] << (k - 1 - idx) for idx, q in enumerate(qubits_involved)
            )
            j_local = sum(
                j_bits[q] << (k - 1 - idx) for idx, q in enumerate(qubits_involved)
            )

            full[i, j] = local_op[i_local, j_local]

    return full


def gen_final(m, qc, k):
    """
    Generate random frustration-free hamiltonian with a unique ground state.
    Each term acts on k randomly chosen (not necessarily adjacent) qubits.
    Each H_a is rank-1, so P_a is rank (2^k - 1).
    m: term count
    qc: qubit count
    k: locality
    """
    # Random product state ground state: one random qubit per site
    qubits = []
    for _ in range(qc):
        v = np.random.rand(2)
        qubits.append(v / np.linalg.norm(v))

    # Build final ground state psi_f = tensor product of all qubits
    psi_f = qubits[0]
    for i in range(1, qc):
        psi_f = np.kron(psi_f, qubits[i])

    output = []

    for _ in range(m):
        qubits_involved = sorted(np.random.choice(qc, size=k, replace=False).tolist())

        # Local product state on these qubits (matches psi_f restricted)
        ls = qubits[qubits_involved[0]]
        for q in qubits_involved[1:]:
            ls = np.kron(ls, qubits[q])

        # Random vector orthogonal to |ls>
        v = np.random.rand(2**k) + 1j * np.random.rand(2**k)
        v = v - np.vdot(ls, v) * ls
        v = v / np.linalg.norm(v)

        # Rank-1 H_a: penalizes |v>, leaves |ls> in kernel
        local = np.outer(v, v.conj())

        # Embed into full Hilbert space
        el = embed_local(local, qubits_involved, qc)

        output.append((el, qubits_involved))

    return output, psi_f


def gen_im(hi: list, hf: list, t: int) -> list:
    """
    Generates sequence of hamiltonians from hi to hf via interpolation and w.r.t.
    time increment t

    Output: list of intermediate time dependent hamiltonians
    """

    output = []

    for j in range(t + 1):
        time = j / t if t > 0 else 0
        terms = []

        for term_i, term_f in zip(hi, hf):
            H_i, qubits_i = term_i
            H_f, qubits_f = term_f

            H = (1 - time) * H_i + time * H_f

            terms.append((H, qubits_i))

        output.append(terms)

    return output


def projector_onto_kernel(H: np.ndarray) -> np.ndarray:
    """
    Compute the accepting projector P_a = I - H_a.
    """
    dim = H.shape[0]
    return np.identity(dim) - H


def postselect(psi: np.ndarray, P: np.ndarray, tolerance=1e-12):
    """
    Apply P and renormalize
    """
    projected = np.matmul(P, psi)
    prob = np.vdot(projected, projected).real

    if prob < tolerance:
        raise ValueError("Postselection probability is zero.")

    return projected / np.sqrt(prob), prob


def sim(h_im, init_state) -> np.ndarray:
    """
    Compute the finalstate
    """
    psi = init_state
    total_prob = 1.0

    for layers in h_im:
        for layer in layers:
            for term in layer:
                P, qubits_involved = term
                psi, prob = postselect(psi, P)
                total_prob *= prob

    print("Success probability:", total_prob)

    return psi


def compute_layer(terms):
    """
    Computes a collection of layers.
    """
    layers = []

    for term in terms:
        H, qubits_involved = term
        qubits_set = set(qubits_involved)

        placed = False

        for layer in layers:
            can_place = True

            for other_term in layer:
                other_H, other_qubits_involved = other_term
                other_qubits_set = set(other_qubits_involved)

                if len(qubits_set.intersection(other_qubits_set)) != 0:
                    can_place = False
                    break

            if can_place:
                layer.append(term)
                placed = True
                break

        if not placed:
            layers.append([term])

    return layers


def compute_layers(h_im):
    all_layers = []
    for terms in h_im:
        layers = compute_layer(terms)
        all_layers.append(layers)
    return all_layers


def compute_eval(h_im) -> list:
    return None


def compute_projectors(all_layers):
    """
    Computes accepting projectors for each Hamiltonian term.
    """
    all_projector_layers = []

    for layers in all_layers:
        projector_layers = []

        for layer in layers:
            projector_layer = []

            for term in layer:
                H, qubits_involved = term
                P = projector_onto_kernel(H)
                projector_layer.append((P, qubits_involved))

            projector_layers.append(projector_layer)

        all_projector_layers.append(projector_layers)

    return all_projector_layers


def run_overlap_vs_iterations(m, qubits, k, max_iters):
    """
    Run the algorithm for iters = 0, 1, ..., max_iters and return
    overlap with psi_f at each step.
    """
    h_final, psi_f = gen_final(m, qubits, k)

    H_full = sum(t[0] for t in h_final)
    eigvals = np.linalg.eigvalsh(H_full)
    kernel_dim = np.sum(np.abs(eigvals) < 1e-9)
    assert kernel_dim == 1, f"Ground state not unique (kernel dim {kernel_dim})"

    dim = h_final[0][0].shape[0]
    psi = np.ones(dim, dtype=complex) / np.sqrt(dim)

    final_layers = compute_layer(h_final)
    projector_layers = compute_projectors([final_layers])[0]

    overlaps = [abs(np.vdot(psi_f, psi)) ** 2]

    for _ in range(max_iters):
        for layer in projector_layers:
            for P, _ in layer:
                psi, _ = postselect(psi, P)
        overlaps.append(abs(np.vdot(psi_f, psi)) ** 2)

    return overlaps


def graph_evals(evals):
    pass


if __name__ == "__main__":
    qubits = 10
    m_terms = 14
    k_locality = 3
    max_iters = 10

    overlaps = run_overlap_vs_iterations(m_terms, qubits, k_locality, max_iters)

    ## Credit: All code below was developed by ChatGPT (graphing)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "text.usetex": False,
        }
    )

    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(
        range(max_iters + 1),
        overlaps,
        marker="o",
        markersize=4,
        linewidth=1.2,
        color="black",
    )

    ax.set_title("Iterations vs. Overlap w/ Ground State")

    ax.set_xlabel(r"Iterations $m$")
    ax.set_ylabel(r"$|\langle \psi_f | \phi_m \rangle|^2$")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig("overlap_vs_iterations.png", dpi=300, bbox_inches="tight")
