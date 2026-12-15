/* -*- c++ -*- ----------------------------------------------------------
   The training structure of MTPFit and ETNFit.
------------------------------------------------------------------------- */

#pragma once

#include "neigh_list.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

constexpr int VIRIAL_INDEX[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};

struct TensorTarget {
    bool per_atom = false;
    std::vector<double> values;
};

struct FitStructure {
    std::vector<int> types, ilist, numneigh, firstneigh;
    std::vector<double> displacements;

    bool has_energy = false, has_forces = false, has_virial = false;
    double energy = 0.0;
    std::vector<double> forces;
    double virial[6] = {};
    std::map<std::string, TensorTarget> tensors;
    int number = 0;
    std::vector<double> species_factors;
    std::vector<double> force_weights;
    int energy_group = -1;    // the structures of a group fit their energies relative to one another; -1 outside any group

    double force_factor(int i) const { return force_weights.empty() ? 1.0 : force_weights[i]; }

    void balance_species() {
        std::vector<int> counts;
        for (int i : ilist) {
            if (types[i] >= (int) counts.size()) counts.resize(types[i] + 1, 0);
            counts[types[i]]++;
        }
        const int k = (int) std::count_if(counts.begin(), counts.end(), [](int n) { return n > 0; });
        species_factors.assign(counts.size(), 0.0);
        for (size_t t = 0; t < counts.size(); t++)
            if (counts[t] > 0) species_factors[t] = (double) ilist.size() / (k * counts[t]);
    }

    int n_atoms() const { return (int) types.size(); }
    NeighList list() const {
        return NeighList{n_atoms(), types.data(), (int) ilist.size(), ilist.data(), numneigh.data(), firstneigh.data(), displacements.data()};
    }
};
