/* -*- c++ -*- ----------------------------------------------------------
   Python bindings for PairETN (see pair_etn.h).
------------------------------------------------------------------------- */

#include "pair_etn_bindings.h"
#include "pair_etn.h"

static py::dict compute(PairETN& self, const PyNeighbors& nb) {
    py::dict result = compute_results(self, nb);
    py::dict tensors, site_tensors;
    for (int h = 0; h < (int) self.get_tensor_heads().size(); h++) {
        const TensorHead& head = self.get_tensor_heads()[h];
        tensors[py::str(head.name)] = to_array(self.get_tensors(h));
        site_tensors[py::str(head.name)] = to_array(self.get_site_tensors(h), {nb.n_atoms(), head.size});
    }
    result["tensors"] = tensors;
    result["site_tensors"] = site_tensors;
    return result;
}

void bind_pair_etn(py::module_& m) {
    py::class_<TensorHead>(m, "TensorHead", "A tensor head: the equivariant tensor that the real part of an intermediate bond gives with coefficients per species.")
        .def_readonly("name", &TensorHead::name)
        .def_readonly("bond", &TensorHead::bond)
        .def_property_readonly("ls", [](const TensorHead& self) { return to_array(self.ls); })
        .def_readonly("size", &TensorHead::size, "Output components, the sum of 2l + 1 over ls.")
        .def_property_readonly("coeffs", [](const TensorHead& self) { return to_array(self.coeffs, {(py::ssize_t) (self.coeffs.size() / self.channel_count), self.channel_count}); },
                               "ndarray float64 (species, channel_count), for each species the coefficients of each l of ls in order, n fastest.");

    auto cls = py::class_<PairETN, Pair>(m, "PairETN", "ETN potential: energy, forces and virial, and the outputs of its tensor heads.");
    def_pair_etn_init(cls);

    def_neighbors(cls, "compute", &compute,
                  R"doc(
Compute the energy, per-atom energies, forces and virial, and the outputs of the tensor heads.

Returns:
    dict with "energy", "eatom" (n_atoms), "forces" (n_atoms, 3) and "virial" (6)
    as xx, yy, zz, xy, xz, yz; "tensors", the output of each head by name summed over the
    central atoms (size), and "site_tensors", the output of each head per atom (n_atoms, size).
    The components run over the l of the head in order, and m = -l .. l within each l.
)doc");

    cls.def("get_tensor_heads", &PairETN::get_tensor_heads, py::return_value_policy::copy, "Return the tensor heads, a list of TensorHead.")
        .def("set_tensor_head_coeffs",
             [](PairETN& self, int h, DoubleArray arr) {
                 check_length(arr, self.get_tensor_heads().at(h).coeffs.size(), "set_tensor_head_coeffs");
                 self.set_tensor_head_coeffs(h, arr.data());
             },
             py::arg("h"), py::arg("coeffs"), "Set the coefficients of head h, (species, channel_count) as TensorHead.coeffs gives them.");

    cls.def("get_core_count", &PairETN::get_core_count)
        .def("get_species_ranks", [](const PairETN& self) { return to_array(self.get_species_ranks()); }, "Return the species rank per l, ndarray int32 (l_count).")
        .def("get_radial_func_counts", [](const PairETN& self) { return to_array(self.get_radial_func_counts()); }, "Return the radial function count per l, ndarray int32 (l_count).")
        .def("get_radial_ranks", [](const PairETN& self) { return to_array(self.get_radial_ranks()); }, "Return the radial rank per l, ndarray int32 (l_count).")
        .def("get_bond_ranks",
             [](const PairETN& self) {
                 py::list ranks;
                 for (const std::vector<int>& bond : self.get_bond_ranks()) ranks.append(to_array(bond));
                 return ranks;
             },
             "Return the ranks per l of bonds 0 .. core_count, a list of ndarray int32.")

        .def("get_radial_basis_coeffs",
             [](const PairETN& self, int l) { return to_array(self.get_radial_basis_coeffs(l), {self.get_radial_ranks()[l], self.get_radial_func_counts()[l], self.get_species_ranks()[l]}); },
             py::arg("l"), "Return B_l, ndarray float64 (radial_rank, radial_func_count, species_rank).")
        .def("get_species_pair_coeffs",
             [](const PairETN& self, int l) { return to_array(self.get_species_pair_coeffs(l), {self.get_species_count(), self.get_species_count(), self.get_species_ranks()[l]}); },
             py::arg("l"), "Return A_l, ndarray float64 (species, species, species_rank).")
        .def("get_core_coeffs", [](const PairETN& self, int i, bool imaginary) { return to_array(self.get_core_coeffs(i, imaginary)); }, py::arg("i"), py::arg("imaginary") = false,
             "Return the real or imaginary part of core i, a flat ndarray float64 ordered l3, n3, l2, n2, l1, n1.")

        .def("set_radial_basis_coeffs",
             [](PairETN& self, int l, DoubleArray arr) {
                 check_length(arr, self.get_radial_basis_coeffs(l).size(), "set_radial_basis_coeffs");
                 self.set_radial_basis_coeffs(l, arr.data());
             },
             py::arg("l"), py::arg("coeffs"))
        .def("set_species_pair_coeffs",
             [](PairETN& self, int l, DoubleArray arr) {
                 check_length(arr, self.get_species_pair_coeffs(l).size(), "set_species_pair_coeffs");
                 self.set_species_pair_coeffs(l, arr.data());
             },
             py::arg("l"), py::arg("coeffs"))
        .def("set_core_coeffs",
             [](PairETN& self, int i, DoubleArray arr, bool imaginary) {
                 check_length(arr, self.get_core_coeffs(i, imaginary).size(), "set_core_coeffs");
                 self.set_core_coeffs(i, imaginary, arr.data());
             },
             py::arg("i"), py::arg("coeffs"), py::arg("imaginary") = false);
}
