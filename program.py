import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import sympy as sp


def E_dist(x, N):
    """
    Defines given function
    """
    num = sp.gamma((x + 1) / 2)
    denom = sp.gamma(x / 2)
    return np.sqrt((2 * N) / x) * (num / denom) ** 2


def main():
    # Bounds
    N = 20_000
    d = (1, 25)

    # Generate Plotting Data
    E_dist_np = np.vectorize(E_dist)
    x = np.arange(d[0], d[1] + 1, 1)
    y = E_dist_np(x, N)

    # Plot Logic
    plt.figure(Path(__file__).name)
    plt.plot(x, y)
    plt.grid("on")
    plt.show()


# k local hamiltonians for some k


def gen_init(m, k):
    """
    Source: qisii.pdf, page 10
    m: qubit count
    k: locality
    
    """
    initial = np.array([[1, -1], [-1, 1]])

    output = []

    # m terms, each acting on k consecutive qubits
    for _ in range(m):
        start = np.random.randint(0, m - k + 1)

        # Make the local term k-local:
        # initial acts on the first qubit, identity on the remaining k-1 qubits
        local = initial
        for i in range(k - 1):
            local = np.kron(local, np.identity(2))

        # Identities everywhere else
        before = np.identity(2**start)
        after = np.identity(2 ** (m - start - k))

        el = np.kron(before, local)
        el = np.kron(el, after)

        qubits_involved = []
        for i in range(start, start + k):
            qubits_involved.append(i)

        output.append((el, qubits_involved))

    # Sum all local terms to form the Hamiltonian
    H = sum(term[0] for term in output)
    dim = output[0].shape[0]
    psi_i = np.ones(dim, dtype=complex) / np.sqrt(dim)
    return H, output, psi_i


def gen_final(m, k):
    """
    Generate random frustration-free hamiltonian with m terms, each k-local.
    m: qubit count (also term count, like gen_init)
    k: locality
    """
    # Random product state ground state: one random qubit per site
    qubits = []
    for _ in range(m):
        v = np.random.rand(2)
        qubits.append(v / np.linalg.norm(v))

    output = []

    # m terms, each acting on k consecutive qubits at a random start
    for _ in range(m):
        start = np.random.randint(0, m - k + 1)

        # Product state restricted to sites [start, start+k)
        ls = qubits[start]
        for i in range(start + 1, start + k):
            ls = np.kron(ls, qubits[i])

        # Local term: projector away from |ls> - annihilates the ground state
        initial = np.identity(2**k) - np.outer(ls, ls.conj())

        # Identities everywhere else (same pattern as gen_init)
        before = np.identity(2**start)
        after = np.identity(2 ** (m - start - k))
        el = np.kron(before, initial)
        el = np.kron(el, after)

        qubits_involved = [start]

        for i in range(start + 1, start + k):
            qubits_involved.append(i)

        output.append((el, qubits_involved))

    # Sum all local terms to form the Hamiltonian
    H = sum(term[0] for term in output)
    return H, output


def gen_im(hi: list, hf: list, t: int) -> list:
    """
    Generates sequence of hamiltonians from hi to hf via interpolation and w.r.t.
    time increment t

    Output: list of intermediate time dependent hamiltonians
    """
    output = []

    # interpolate each time slice
    for j in range(1, t + 1):
        time = j / t
        terms = []

        # interpolate each term
        for term_i, term_f in zip(hi, hf):
            H_i, qubits_i = term_i
            H_f, qubits_f = term_f

            H = (1 - time) * H_i + time * H_f

            terms.append((H, qubits_i))

        output.append(terms)

    return output


def projector_onto_kernel(H: np.ndarray) -> np.ndarray:
    """
    Compute the accepting projector Pi onto ker(H).

    In the paper, each local accepting projector is:

        Pi_a(s) = projector onto the zero-energy space of H_a(s)

    So this function:
        1. diagonalizes H
        2. finds all eigenvectors with eigenvalue approximately 0
        3. builds P = sum |v><v| over those eigenvectors
    """
    eigenvalues, eigenvectors = np.linalg.eigh(H)

    dim = H.shape[0]
    P = np.zeros((dim, dim), dtype=complex)

    found_kernel_vector = False

    for i in range(len(eigenvalues)):
        eigenvalue = eigenvalues[i]
              
        # i-th eigenvector is the i-th column of eigenvectors
        v = eigenvectors[:, i]

        # Turn v into a column vector
        v = v.reshape((dim, 1))

        # Add |v><v| to the projector
        P = P + np.matmul(v, v.conj().T)


    return P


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

    Each layer contains Hamiltonian terms with disjoint qubit supports.
    Therefore, terms in the same layer commute because they act on
    different qubits.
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
    """
    Compute eigenvalues for the intermediate hamiltonians and return a list
    containing the smallest and 2nd smallest
    """
    # h_im

    return None


def compute_projectors(all_layers):
    """
    Computes projectors onto the kernel of each Hamiltonian term.

    Input:
        all_layers: list of time slices
                    each time slice is a list of layers
                    each layer is a list of (H, qubits_involved)

    Output:
        all_projector_layers: same structure as all_layers,
                              but with H replaced by projector_onto_kernel(H)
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


def graph_evals(evals):
    pass


if __name__ == "__main__":
    ## Generate initial and final hamiltonians
    m = 5
    k = 2
    
    h_init, psi_i = gen_init(m, k)
    h_final, psi_f = gen_final(m, k)

    ## Compute Intermediate hamiltonians
    h_im = gen_im(h_init[1], h_final[1], 2)

    ## Compute layers for each intermediate hamiltonian
    all_layers = compute_layers(h_im)

    ## Compute projectors onto the null space
    projector_layers = compute_projectors(all_layers)

    # Compute the easy initial ground state
    

    ## Compute final ground state
    ground_state = sim(projector_layers, psi_i)
