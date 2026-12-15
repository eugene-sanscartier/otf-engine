/* -*- c++ -*- ----------------------------------------------------------
   Python bindings for ETN (see etn.h). The Pair binding covers
   eval_loss_grad.
------------------------------------------------------------------------- */

#include "etn.h"
#include "pair_etn_bindings.h"

static py::object eval_grad(ETN& self, const PyNeighbors& nb, bool forces, bool virial, bool nonlinear) {
    return grad_arrays(nb, self.coeff_count(), forces, virial, [&](double* eg, double* fg, double* vg) { self.eval_grad(nb.view(), eg, fg, vg, nonlinear); });
}

static py::dict eval_bonds(ETN& self, const PyNeighbors& nb) {
    const int inum = nb.inum();
    auto inputs = zeros({inum, self.get_input_shape().size});
    std::vector<double> bonds((size_t) inum * self.get_bonds_size());
    double* inputs_ptr = inputs.mutable_data();
    {
        py::gil_scoped_release unlocked;
        self.eval_bonds(nb.view(), inputs_ptr, bonds.data());
    }

    py::list real_parts, imaginary_parts;
    for (int b = 0; b <= self.get_core_count(); b++) {
        const int size = self.get_bond_shape(b).size;
        DoubleArray re({inum, size}), im({inum, size});
        for (int ii = 0; ii < inum; ii++) {
            const double* bond = bonds.data() + (size_t) ii * self.get_bonds_size() + self.get_bond_offset(b);
            std::copy(bond, bond + size, re.mutable_data() + (size_t) ii * size);
            std::copy(bond + size, bond + 2 * size, im.mutable_data() + (size_t) ii * size);
        }
        real_parts.append(re);
        imaginary_parts.append(im);
    }

    py::dict result;
    result["inputs"] = inputs;
    result["bonds"] = real_parts;
    result["bonds_im"] = imaginary_parts;
    return result;
}

// The forwards pass of a structure, with the neighbor list that its backwards pass reads again
struct PyForwardsPass {
    PyNeighbors neighbors;
    ETN::ForwardsPass pass;
};

static PyForwardsPass eval_loss_grad_forwards(ETN& self, const PyNeighbors& nb) {
    PyForwardsPass forwards{nb, {}};
    {
        py::gil_scoped_release unlocked;
        self.eval_loss_grad_forwards(nb.view(), nullptr, nullptr, forwards.pass);
    }
    return forwards;
}

static py::dict eval_site_tensors(const ETN& self, const PyForwardsPass& forwards) {
    const PyNeighbors& nb = forwards.neighbors;
    const std::vector<TensorHead>& heads = self.get_tensor_heads();
    py::dict site_tensors;
    for (size_t h = 0; h < heads.size(); h++) {
        auto output = zeros({nb.n_atoms(), heads[h].size});
        self.eval_site_tensors(nb.view(), forwards.pass, (int) h, output.mutable_data());
        site_tensors[py::str(heads[h].name)] = output;
    }
    return site_tensors;
}

static py::tuple eval_loss_grad_backwards(ETN& self, const PyForwardsPass& forwards, const std::map<std::string, DoubleArray>& dloss_dsite_tensors, double dloss_denergy) {
    const PyNeighbors& nb = forwards.neighbors;
    const std::vector<TensorHead>& heads = self.get_tensor_heads();
    std::vector<const double*> seeds(heads.size(), nullptr);
    for (const auto& [name, seed] : dloss_dsite_tensors) {
        size_t h = 0;
        while (h < heads.size() && heads[h].name != name) h++;
        if (h == heads.size()) throw std::runtime_error("eval_loss_grad_backwards: no tensor head " + name);
        if (seed.size() != (py::ssize_t) nb.n_atoms() * heads[h].size)
            throw std::runtime_error("eval_loss_grad_backwards: the derivatives of " + name + " must have shape (n_atoms, size)");
        seeds[h] = seed.data();
    }

    py::dict head_grads;
    for (size_t h = 0; h < heads.size(); h++) {
        auto head_grad = zeros({self.get_species_count(), heads[h].channel_count});
        if (seeds[h]) self.eval_tensor_head_grad(nb.view(), forwards.pass, (int) h, seeds[h], head_grad.mutable_data());
        head_grads[py::str(heads[h].name)] = head_grad;
    }

    auto grad = zeros({self.coeff_count()});
    double* grad_ptr = grad.mutable_data();
    {
        py::gil_scoped_release unlocked;
        self.eval_loss_grad_backwards(nb.view(), forwards.pass, dloss_denergy, seeds, grad_ptr);
    }
    return py::make_tuple(grad, head_grads);
}

void bind_etn(py::module_& m) {
    auto cls = py::class_<ETN, PairETN>(m, "ETN", "An ETN potential that gives its input and bond vectors, and the gradients of its site energies and of a loss with respect to its coefficients.");
    def_pair_etn_init(cls);

    py::class_<PyForwardsPass>(cls, "ForwardsPass", "The forwards pass of an ETN on one structure. It holds until the coefficients change.");

    def_neighbors(cls, "eval_bonds", &eval_bonds,
                  R"doc(
Compute the input and bond vectors of each central atom.

Returns:
    dict with "inputs" (inum, input size), and "bonds" and "bonds_im", lists of
    (inum, bond size) arrays for bonds 0 .. core_count. Entry (l, m, n) of a
    covariant vector is at offset(l) + (m + l) * rank(l) + n.
)doc");
    def_neighbors(cls, "eval_grad", &eval_grad,
                  R"doc(
Compute d(E_i, F, virial)/dc, with c in the get_coeffs order.

Args:
    forces: also return the force and virial gradients; requires nonlinear False.
    virial: return the virial gradient; requires forces.
    nonlinear: if False, fill only the columns of the last core and of the species.

Returns:
    site_energy_grad (inum, cc), whose row ii is dE_i/dc for atom ilist[ii].
    With forces, (site_energy_grad, force_grad (n_atoms, 3, cc), virial_grad (6, cc) or None).
)doc",
                  py::arg("forces") = false, py::arg("virial") = false, py::arg("nonlinear") = true);

    def_neighbors(cls, "eval_loss_grad_forwards", &eval_loss_grad_forwards, "Evaluate the structure and return its ForwardsPass, for eval_site_tensors and eval_loss_grad_backwards.");
    cls.def("eval_site_tensors", &eval_site_tensors, py::arg("forwards_pass"), "Return the output of each head per atom, a dict of (n_atoms, size) by name, as the site_tensors of compute.")
        .def("eval_loss_grad_backwards", &eval_loss_grad_backwards, py::arg("forwards_pass"), py::arg("dloss_dsite_tensors"), py::arg("dloss_denergy") = 0.0,
             R"doc(
Return the derivatives of a loss L of the head outputs and of the energy with respect to the coefficients.

Args:
    forwards_pass: the ForwardsPass of the structure, at the current coefficients.
    dloss_dsite_tensors: dict of dL/d(site_tensors) (n_atoms, size) by head name; a missing head counts as zero.
    dloss_denergy: dL/dE.

Returns:
    (loss_grad, head_grads): dL/dc (cc,) in the get_coeffs order, and a dict of the derivatives
    with respect to TensorHead.coeffs (species, channel_count) by head name.
)doc");
}
