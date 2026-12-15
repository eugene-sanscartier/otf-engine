/* -*- c++ -*- ----------------------------------------------------------
   An ETN potential with its input and bond vectors, and the gradients
   with respect to its coefficients of its site energies and of a loss
   on its energy, forces, virial and tensor head outputs.
------------------------------------------------------------------------- */

#pragma once

#include "pair_etn.h"

class ETN : public PairETN {
  public:
    using PairETN::PairETN;

    struct ForwardsPass {
        struct Chunk {
            std::vector<Lanes> input_vals, input_tangents, bond_vals, bond_tangents, core_products, core_product_tangents;
            std::vector<double> neighbor_harmonics, neighbor_radial_vals, neighbor_radial_ders, neighbor_harmonic_tangents, neighbor_dist_tangents;
            std::vector<int> cached_j;
            std::array<int, chunk_size> cached_counts{};
        };
        std::vector<Chunk> chunks;

        double bond_val(int ii, int k) const { return chunks[ii / chunk_size].bond_vals[k][ii % chunk_size]; }
    };

    void eval_bonds(const NeighList& list, double* inputs_out, double* bonds_out);

    void eval_grad(const NeighList& list, double* site_energy_grad, double* force_grad, double* virial_grad, bool nonlinear);
    void eval_grad(const NeighList& list, double* site_energy_grad, double* force_grad, double* virial_grad) override { eval_grad(list, site_energy_grad, force_grad, virial_grad, true); }

    void eval_loss_grad(const NeighList& list, double dloss_denergy, const double* dloss_dforces, const double* dloss_dvirial, double* loss_grad) override;

    void eval_loss_grad_forwards(const NeighList& list, const double* dloss_dforces, const double* dloss_dvirial, ForwardsPass& pass);
    void eval_loss_grad_backwards(const NeighList& list, const ForwardsPass& pass, double dloss_denergy, const std::vector<const double*>& dloss_dsite_tensors, double* loss_grad);

    void eval_site_tensors(const NeighList& list, const ForwardsPass& pass, int h, double* site_tensors_out) const;
    void eval_tensor_head_grad(const NeighList& list, const ForwardsPass& pass, int h, const double* dloss_dsite_tensors, double* loss_grad) const;

  private:
    void prepare_loss_grad(const NeighList& list);
    void loss_grad_chunk_forwards(const NeighList& list, int ii_begin, int ii_end, int nbr_offset, const double* dloss_dforces, const double (&S)[3][3], ForwardsPass::Chunk& chunk);
    void loss_grad_chunk_backwards(const NeighList& list, int ii_begin, int ii_end, const ForwardsPass::Chunk& chunk, double dloss_denergy, const std::vector<const double*>& dloss_dsite_tensors, double* loss_grad);
    void add_radial_mixing_grad(double* loss_grad) const;

    template <int A>
    void eval_grad_lanes(const NeighList& list, double* site_energy_grad, double* force_grad, double* virial_grad, bool nonlinear);

    void grow_neighbor_rows(int jnum);

    int rows_size = 0;
    std::vector<double> neighbor_harmonics;
    std::vector<double> neighbor_radial_vals;
    std::vector<double> neighbor_radial_ders;

    std::vector<Lanes> input_adjoints;
    std::vector<Lanes> bond_adjoints;
    std::vector<Lanes> core_product_adjoints;
    ForwardsPass::Chunk chunk_pass;
    std::vector<std::vector<double>> radial_mixing_grad;

    std::vector<double> input_pass_ders;
    std::vector<double> bond_pass_ders;
    std::vector<double> product_pass_ders;
    std::vector<double> input_column_ders;
    std::vector<double> column_pair_ders;

    static constexpr int jacobian_chunk = 16;
    std::vector<double> lane_input_vals;
    std::vector<double> lane_core_products;
    std::vector<double> lane_column_ders;
};
