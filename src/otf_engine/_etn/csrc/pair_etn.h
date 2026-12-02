/* -*- c++ -*- ----------------------------------------------------------
   Standalone ETN potential — no LAMMPS dependency.
   Computes mlip-4's ETN (src/pots/etn/etn.cpp at 79a39bf), which has no
   LAMMPS pair style; hand-written passes replace mlip-4's program.
   Original author of mlip-4's ETN: Max Hodapp
------------------------------------------------------------------------- */

#pragma once

#include "etn_harmonics.h"
#include "pair.h"

#include <algorithm>
#include <array>
#include <istream>
#include <string>
#include <tuple>
#include <vector>

struct CovariantShape {
    std::vector<int> ranks;
    std::vector<int> offsets;
    int size = 0;

    explicit CovariantShape(std::vector<int> ranks);
    int index(int l, int m) const { return offsets[l] + (m + l) * ranks[l]; }
};

struct CoreBlock {
    int l1, l2, l3;
    int base, stride2, stride3;
    int w_begin, w_end;
    int products_offset;
};

struct Core {
    std::vector<CoreBlock> blocks;
    std::vector<double> coeffs;
    int products_size = 0;
};

struct CoreTerm {
    bool imaginary;
    int in_part, out_part;
    int products_offset;
};

struct TensorHead {
    std::string name;
    int bond;
    std::vector<int> ls;
    int channel_count = 0;
    int size = 0;
    std::vector<int> entries;
    std::vector<int> columns;
    std::vector<int> ranks;
    std::vector<double> coeffs;
};

using TensorHeadDeclaration = std::tuple<std::string, int, std::vector<int>>;

class PairETN : public Pair {
  public:
    explicit PairETN(const std::string& filename);
    PairETN(std::vector<int> species_ranks, std::vector<int> radial_func_counts, std::vector<int> radial_ranks, std::vector<std::vector<int>> bond_ranks, int species_count, const std::string& radial_basis_type, double min_dist, double max_dist, int radial_basis_size, const std::vector<TensorHeadDeclaration>& tensor_heads = {});

    void compute(const NeighList& list) override;

    const std::vector<TensorHead>& get_tensor_heads() const { return tensor_heads; }
    void set_tensor_head_coeffs(int h, const double* c);
    const std::vector<double>& get_tensors(int h) const { return tensors[h]; }
    const std::vector<double>& get_site_tensors(int h) const { return site_tensors[h]; }

    const CovariantShape& get_bond_shape(int b) const { return bond_shapes[b]; }
    int get_bond_offset(int b) const { return bond_offsets[b]; }
    int get_bonds_size() const { return bonds_size; }
    const CovariantShape& get_input_shape() const { return input_shape; }

    int coeff_count() const override;
    void get_coeffs(double* c) const override;
    void set_coeffs(const double* c) override;

    int get_core_count() const { return (int) bond_ranks.size() - 1; }
    bool has_imaginary_cores() const { return get_core_count() > 3; }
    const std::vector<int>& get_species_ranks() const { return species_ranks; }
    const std::vector<int>& get_radial_func_counts() const { return radial_func_counts; }
    const std::vector<int>& get_radial_ranks() const { return radial_ranks; }
    const std::vector<std::vector<int>>& get_bond_ranks() const { return bond_ranks; }
    const std::vector<double>& get_radial_basis_coeffs(int l) const { return radial_basis_coeffs[l]; }
    const std::vector<double>& get_species_pair_coeffs(int l) const { return species_pair_coeffs[l]; }
    const std::vector<double>& get_core_coeffs(int i, bool imaginary) const { return (imaginary ? cores_im[i] : cores[i]).coeffs; }

    void set_radial_basis_coeffs(int l, const double* c);
    void set_species_pair_coeffs(int l, const double* c);
    void set_core_coeffs(int i, bool imaginary, const double* c);
    void set_species_count(int n);
    void reset_coeffs();

  protected:
    void calc_neighbor_rows(int jnum, const double* dr) override {
        Pair::calc_neighbor_rows(jnum, dr);
        const double* units = neighbor_units.data();
        harmonics.compute_rows(radial_basis->row_count, units, units + jnum, units + 2 * jnum);
    }

    void read_file(std::istream& is);
    void add_tensor_head(const std::string& name, int bond, const std::vector<int>& ls);
    void prepare_cores();
    Core prepare_core(int i, bool imaginary);
    void prepare_columns();
    void prepare_radial_mixing();

    std::vector<int> species_ranks;
    std::vector<int> radial_func_counts;
    std::vector<int> radial_ranks;
    std::vector<std::vector<int>> bond_ranks;

    std::vector<std::vector<double>> radial_basis_coeffs;
    std::vector<std::vector<double>> species_pair_coeffs;

    std::vector<int> radial_columns;
    std::vector<int> species_pair_columns;
    std::vector<int> core_columns;
    std::vector<int> core_im_columns;
    int species_columns = 0;

    std::vector<Core> cores;
    std::vector<Core> cores_im;
    std::vector<std::vector<CoreTerm>> core_terms;
    std::vector<WignerEntry> wigner;
    CovariantShape input_shape{{1}};
    std::vector<CovariantShape> bond_shapes;
    std::vector<int> bond_offsets;
    int bonds_size = 0;
    std::vector<int> mixed_offsets;

    std::vector<std::vector<double>> radial_mixing;

    std::vector<TensorHead> tensor_heads;
    std::vector<std::vector<double>> tensors;
    std::vector<std::vector<double>> site_tensors;

    RealHarmonics harmonics{1};

    std::vector<Lanes> input_vals;
    std::vector<Lanes> bond_vals;
    std::vector<Lanes> input_energy_ders;
    std::vector<Lanes> bond_energy_ders;

    std::vector<Lanes> core_products;
    std::vector<Lanes> core_product_ders;

    std::vector<double> atom_input_vals;
    std::vector<double> atom_bond_vals;
    std::vector<double> atom_input_energy_ders;
    std::vector<double> atom_bond_energy_ders;
    std::vector<double> atom_core_products;
    std::vector<double> atom_core_product_ders;
};
