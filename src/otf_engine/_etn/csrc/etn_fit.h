/* -*- c++ -*- ----------------------------------------------------------
   Fits an ETN to reference energies, forces and stresses.
   Algorithm of mlip-4's Train (mlip-4/src/training/train.cpp at 79a39bf)
   and ETN::Rescale (src/pots/etn/etn.cpp), on ETN's kernels.
   BSD 2-Clause, see mlip-4's LICENSE.

   SPMD over the ranks of a communicator, as every Fit is (see fit.h).
------------------------------------------------------------------------- */

#pragma once

#include "etn.h"
#include "fit.h"
#include "wolfe_bfgs.h"

#include <vector>

struct ETNFitOptions : FitOptions {
    int iteration_limit = 1000;
    int max_func_eval = 10000;
    double tolerance = 5e-4;
    bool rescale = true;
    bool skip_preinit = false;
    double wolfe_c1 = 0.1;
    double wolfe_c2 = 0.5;
    int bfgs_max_iters_no_improve = 10;
    bool init_random = true;
    double init_scale = 0.3;
    int random_seed = -1;
    bool init_species = true;
    bool varpro = true;
    double reg_param = 1e-10;
    bool reg_at_main = true;
    int varpro_redraw_every = 50;
    double tensor_ridge = 1e-10;
    double tensor_weight = 0.0;

    ETNFitOptions() { force_weight = 0.1; }

    std::vector<std::string> summary() const {
        std::ostringstream stopping, algorithm;
        stopping << "iteration_limit " << iteration_limit << ", tolerance " << tolerance << ", max_func_eval " << max_func_eval;
        if (!rescale) algorithm << "rescale false";
        if (skip_preinit) algorithm << (algorithm.tellp() > 0 ? ", " : "") << "skip_preinit";
        if (init_random) algorithm << (algorithm.tellp() > 0 ? ", " : "") << "init_random, init_scale " << init_scale << ", random_seed " << random_seed;
        if (init_species) algorithm << (algorithm.tellp() > 0 ? ", " : "") << "init_species";
        if (varpro) algorithm << (algorithm.tellp() > 0 ? ", " : "") << "varpro, reg_param " << reg_param << (reg_at_main ? ", reg_at_main" : "");
        if (varpro && varpro_fraction < 1.0) algorithm << ", varpro_fraction " << varpro_fraction;
        if (varpro && varpro_fraction < 1.0 && varpro_redraw_every > 0) algorithm << ", varpro_redraw_every " << varpro_redraw_every;
        if (no_mindist_update) algorithm << (algorithm.tellp() > 0 ? ", " : "") << "no_mindist_update";
        if (tensor_weight > 0) algorithm << (algorithm.tellp() > 0 ? ", " : "") << "tensor_weight " << tensor_weight;

        std::vector<std::string> lines = {stopping.str(), loss_weights()};
        if (algorithm.tellp() > 0) lines.push_back(algorithm.str());
        return lines;
    }
};

class ETNFit : public Fit<ETN, ETNFitOptions> {
  public:
    ETNFit(ETN& potential, std::vector<FitStructure> structures, const ETNFitOptions& options, Comm& comm, std::ostream* log = nullptr, std::function<void()> checkpoint = nullptr);

    void run();

    const std::vector<std::vector<double>>& step_losses() const { return step_losses_; }

    double objective(const std::vector<double>& at, std::vector<double>& grad);

  private:
    void add_species();
    void fit_species_energies();
    void check_tensor_targets();
    void add_tensor_equations(int h, const FitStructure& s, const ETN::ForwardsPass& pass, double* sums) const;
    std::vector<std::vector<double>> solve_tensor_heads(const std::function<const ETN::ForwardsPass&(size_t)>& pass_of);
    void fit_tensor_heads();
    bool fits_tensors() const { return options.tensor_weight > 0 && !potential.get_tensor_heads().empty(); }
    double tensor_loss_grad(std::vector<double>& grad);
    void fit_nonlinear(const ETNFitOptions& o);
    void rescale();
    double loss_grad(std::vector<double>& grad);
    double reduced_loss_grad(std::vector<double>& grad);
    double energy_weight(const FitStructure& s) const;
    double force_weight(const FitStructure& s, int i) const;
    double virial_weight(const FitStructure& s, int k) const;
    void solve_linear(bool subset = false);
    std::vector<int> linear_columns() const;
    std::vector<std::pair<int, int>> blocks() const;
    std::pair<int, int> core_block(int i, bool imaginary) const;

    std::vector<std::vector<double>> step_losses_;
    std::vector<double> ridge;
    std::vector<std::vector<double>> linear_rows;
    std::vector<double> linear_rows_at;
    std::vector<double> linear_system;
    std::vector<double> row_outputs;

    std::vector<ETN::ForwardsPass> forwards_passes;
    std::vector<double> dloss_denergies;
    std::vector<std::vector<double>> tensor_ridges;
};
