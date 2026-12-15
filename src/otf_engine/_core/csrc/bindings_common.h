/* -*- c++ -*- ----------------------------------------------------------
   The pieces the pybind11 bindings share.

   Each source pair has one binding unit, bound in this order. The
   _core_ext module:
     core_bindings.cpp                    <- neigh_list.h, pair.{h,cpp}, error_table.h
     maxvol_bindings.cpp                  <- maxvol.{h,cpp}
   The _mtp_ext module, under ../../_mtp/csrc/:
     pair_mtp_bindings.cpp                <- pair_mtp.{h,cpp}
     pair_mtp_extrapolation_bindings.cpp  <- pair_mtp_extrapolation.{h,cpp}
     mtp_bindings.cpp                     <- mtp.{h,cpp}
     mtp_fit_bindings.cpp                 <- mtp_fit.{h,cpp}
   The _etn_ext module, under ../../_etn/csrc/:
     etn_harmonics_bindings.cpp           <- etn_harmonics.{h,cpp}
     pair_etn_bindings.cpp                <- pair_etn.{h,cpp}
     etn_bindings.cpp                     <- etn.{h,cpp}
     etn_fit_bindings.cpp                 <- etn_fit.{h,cpp}
   The test-only modules: _mtp_testing (mtp_testing_bindings.cpp) and
   _etn_testing (etn_testing_bindings.cpp).
------------------------------------------------------------------------- */

#pragma once

#include "comm.h"
#include "pair.h"
#include "fit_structure.h"

#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;
using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Owns the numpy arrays a NeighList points into.
class PyNeighbors {
  public:
    PyNeighbors(IntArray types, IntArray ilist, IntArray numneigh, IntArray firstneigh, DoubleArray displacements)
        : types_(types), ilist_(ilist), numneigh_(numneigh), firstneigh_(firstneigh), displacements_(displacements) {
        if (ilist_.shape(0) != numneigh_.shape(0))
            throw std::runtime_error("NeighList: ilist and numneigh must have the same length");
        if (displacements_.ndim() != 2 || displacements_.shape(1) != 3)
            throw std::runtime_error("NeighList: displacements must have shape (n_pairs, 3)");
        if (firstneigh_.shape(0) != displacements_.shape(0))
            throw std::runtime_error("NeighList: firstneigh and displacements must have the same length");

        list_.n_atoms = (int) types_.shape(0);
        list_.types = types_.data();
        list_.inum = (int) ilist_.shape(0);
        list_.ilist = ilist_.data();
        list_.numneigh = numneigh_.data();
        list_.firstneigh = firstneigh_.data();
        list_.displacements = displacements_.data();
    }

    const NeighList& view() const { return list_; }
    int n_atoms() const { return list_.n_atoms; }
    int inum() const { return list_.inum; }
    IntArray types() const { return types_; }
    IntArray ilist() const { return ilist_; }
    IntArray numneigh() const { return numneigh_; }
    IntArray firstneigh() const { return firstneigh_; }
    DoubleArray displacements() const { return displacements_; }

  private:
    IntArray types_, ilist_, numneigh_, firstneigh_;
    DoubleArray displacements_;
    NeighList list_;
};

// Copies values into a numpy array of the given shape, flat by default.
template <class T>
py::array_t<T> to_array(const std::vector<T>& values, std::vector<py::ssize_t> shape = {}) {
    if (shape.empty()) shape = {(py::ssize_t) values.size()};
    return py::array_t<T>(shape, values.data());
}

// Raises unless arr holds length values. what, the name of the setter, prefixes the error.
inline void check_length(const DoubleArray& arr, py::ssize_t length, const char* what) {
    if (arr.size() != length)
        throw std::runtime_error(std::string(what) + ": expected length " + std::to_string(length));
}

inline DoubleArray zeros(std::vector<py::ssize_t> shape) {
    DoubleArray a(shape);
    std::fill(a.mutable_data(), a.mutable_data() + a.size(), 0.0);
    return a;
}

// Runs self.compute on nb with the GIL released and returns its results as a dict:
// "energy", "forces" (n_atoms, 3), "virial" (6) and "eatom" (n_atoms).
inline py::dict compute_results(Pair& self, const PyNeighbors& nb) {
    {
        py::gil_scoped_release unlocked;
        self.compute(nb.view());
    }

    py::dict result;
    result["energy"] = self.get_energy();
    result["forces"] = to_array(self.get_forces(), {nb.n_atoms(), 3});
    result["virial"] = DoubleArray({6}, self.get_virial().data());
    result["eatom"] = to_array(self.get_eatom());
    return result;
}

// Logs message as a warning to the otf_engine._core logger. The caller holds the GIL.
inline void log_warning(const std::string& message) {
    py::module_::import("logging").attr("getLogger")("otf_engine._core").attr("warning")(message);
}

// Returns the stream that target names: std::cout for stdout or empty, null for none, else the file opened into file.
// Logs a warning and returns null when the file cannot be opened.
inline std::ostream* open_log(const std::string& target, std::ofstream& file) {
    if (target == "stdout" || target.empty()) return &std::cout;
    if (target == "none") return nullptr;
    file.open(target);
    if (file) return &file;
    log_warning("cannot open the fit's log '" + target + "', training without it");
    return nullptr;
}

// Splits structures, an iterable of FitStructure, round-robin into rank_count shares: each structure outside an
// energy group, and each energy group whole at its first structure, takes the next rank (train.share, under MPI).
inline std::vector<std::vector<FitStructure>> split_structures(py::iterable structures, int rank_count) {
    std::vector<std::vector<FitStructure>> shares(rank_count);
    std::map<int, int> group_rank;
    int k = 0;
    for (py::handle item : structures) {
        FitStructure s = item.cast<FitStructure>();
        auto [entry, first] = group_rank.try_emplace(s.energy_group, k % rank_count);
        const int r = s.energy_group < 0 || first ? k++ % rank_count : entry->second;
        shares[r].push_back(std::move(s));
    }
    return shares;
}

// The ranks this process runs: `ranks` threads of a new ThreadGroup, or its rank of the mpi4py communicator comm.
// name (fit_mtp, maximize_volume, ...) prefixes the errors.
class ProcessRanks {
  public:
    ProcessRanks(const char* name, int ranks, py::object comm) {
        if (!comm.is_none()) {
            if (ranks != 1)
                throw std::runtime_error(std::string(name) + ": ranks and comm exclude each other");
            comms.push_back(std::make_unique<MPIComm>(MPI_Comm_f2c(comm.attr("py2f")().cast<MPI_Fint>())));
            return;
        }
        if (ranks < 1)
            throw std::runtime_error(std::string(name) + ": ranks must be at least 1");
        group = std::make_unique<ThreadGroup>(ranks);
        for (int r = 0; r < ranks; r++)
            comms.push_back(std::make_unique<ThreadComm>(*group, r));
    }

    int count() const { return (int) comms.size(); }
    Comm& operator[](int r) { return *comms[r]; }

    // Runs fn(comm, r) on each rank r of this process with the GIL released, rank 0 on the calling thread and the
    // others on threads of their own. Rethrows the exception of the lowest rank that threw.
    // A runtime_error comes from every rank together. Any other exception stops the other ranks with Comm::abort.
    void run(const std::function<void(Comm&, int)>& fn) {
        std::vector<std::exception_ptr> raised(count());
        auto run_rank = [&](int r) {
            try {
                fn(*comms[r], r);
            } catch (const CommAborted&) {
            } catch (const std::runtime_error&) {
                raised[r] = std::current_exception();
            } catch (...) {
                raised[r] = std::current_exception();
                comms[r]->abort();
            }
        };

        {
            py::gil_scoped_release unlocked;
            std::vector<std::thread> threads;
            for (int r = 1; r < count(); r++)
                threads.emplace_back(run_rank, r);
            run_rank(0);
            for (std::thread& t : threads)
                t.join();
        }

        for (const std::exception_ptr& e : raised)
            if (e) std::rethrow_exception(e);
    }

  private:
    std::unique_ptr<ThreadGroup> group;
    std::vector<std::unique_ptr<Comm>> comms;
};

// Raises unless the species of every atom of nb lies in [0, species_count) of the potential.
inline void check_species(const Pair& self, const PyNeighbors& nb) {
    const NeighList& list = nb.view();
    for (int i = 0; i < list.n_atoms; i++)
        if (list.types[i] < 0 || list.types[i] >= self.get_species_count())
            throw std::runtime_error("NeighList: atom " + std::to_string(i) + " has species " + std::to_string(list.types[i]) + ", outside the potential's " + std::to_string(self.get_species_count()) + " species");
}

// Binds fn as the method name of cls, which checks the species of the NeighList before it calls fn.
// extra: the py::arg entries of the parameters after the NeighList.
template <class Cls, class Self, class Ret, class... Args, class... Extra>
void def_neighbors(Cls& cls, const char* name, Ret (*fn)(Self&, const PyNeighbors&, Args...), const char* doc, Extra... extra) {
    cls.def(
        name,
        [fn](Self& self, const PyNeighbors& nb, Args... args) {
            check_species(self, nb);
            return fn(self, nb, args...);
        },
        py::arg("neighbors"), extra..., doc);
}

// Returns d(E_i, F, virial)/dc of nb for width coefficients, which eval(site_energy_grad, force_grad, virial_grad)
// fills. eval gets a null force_grad unless forces, and a null virial_grad unless virial.
// Returns site_energy_grad (inum, width), or with forces the tuple (site_energy_grad, force_grad (n_atoms, 3, width),
// virial_grad (6, width) or None).
inline py::object grad_arrays(const PyNeighbors& nb, int width, bool forces, bool virial, const std::function<void(double*, double*, double*)>& eval) {
    if (virial && !forces)
        throw std::runtime_error("eval_grad: the virial gradient comes with the force gradient");
    auto eg = zeros({nb.inum(), width});
    DoubleArray fg, vg;
    if (forces) fg = zeros({nb.n_atoms(), 3, width});
    if (virial) vg = zeros({6, width});
    double* eg_ptr = eg.mutable_data();
    double* fg_ptr = forces ? fg.mutable_data() : nullptr;
    double* vg_ptr = virial ? vg.mutable_data() : nullptr;
    {
        py::gil_scoped_release unlocked;
        eval(eg_ptr, fg_ptr, vg_ptr);
    }
    if (!forces) return eg;
    return py::make_tuple(eg, fg, virial ? py::object(vg) : py::none());
}

// Pointers to the number and flag fields of the options of a fit, by option name.
struct OptionFields {
    std::map<std::string, double*> doubles;
    std::map<std::string, int*> ints;
    std::map<std::string, bool*> bools;
};

// Parses the options of a fit from strings. name (fit_mtp, fit_etn) prefixes the errors.
// Keys: log (the log target, written into log), species (comma-separated names), the weights, balance_species,
// varpro_fraction, no_mindist_update, and the fields that add_option_fields(o, fields) adds.
template <class Options>
Options parse_options(const char* name, const std::map<std::string, std::string>& options, std::string& log) {
    Options o;
    OptionFields fields{{{"energy_weight", &o.energy_weight}, {"force_weight", &o.force_weight}, {"stress_weight", &o.stress_weight}, {"varpro_fraction", &o.varpro_fraction}}, {}, {{"balance_species", &o.balance_species}, {"no_mindist_update", &o.no_mindist_update}}};
    add_option_fields(o, fields);

    for (const auto& [key, value] : options) {
        if (key == "log")
            log = value;
        else if (key == "species") {
            std::stringstream names(value);
            for (std::string species_name; std::getline(names, species_name, ',');)
                o.species.push_back(species_name);
        } else if (fields.doubles.count(key))
            *fields.doubles.at(key) = std::stod(value);
        else if (fields.ints.count(key))
            *fields.ints.at(key) = std::stoi(value);
        else if (fields.bools.count(key)) {
            if (value == "true" || value == "True" || value == "TRUE")
                *fields.bools.at(key) = true;
            else if (value == "false" || value == "False" || value == "FALSE")
                *fields.bools.at(key) = false;
            else
                throw std::runtime_error(std::string(name) + ": " + key + "=" + value + " is not true or false");
        } else
            throw std::runtime_error(std::string(name) + ": unknown option '" + key + "'");
    }
    return o;
}

// Trains the potential in filename with FitT over the ranks of this process and returns it.
// Under MPI, each process passes its share of the structures. On threads, the function deals them over the ranks.
// Rank 0 writes the log to log_target and trains the returned potential. It passes that potential to checkpoint,
// and its fit to finished after the run. The first failure of checkpoint logs a warning and ends checkpointing.
// name (fit_mtp, fit_etn) prefixes the errors.
template <class FitT>
py::object train_potential(const char* name, const std::string& filename, py::iterable structures, const typename FitT::Options& options, const std::string& log_target, int ranks, py::object comm, py::object checkpoint, const std::function<void(const FitT&)>& finished = nullptr) {
    using Potential = typename FitT::Potential;
    ProcessRanks process(name, ranks, comm);
    const bool holds_rank0 = process[0].rank() == 0;

    std::vector<std::vector<FitStructure>> shares = split_structures(structures, process.count());
    std::ofstream log_file;
    std::ostream* log = holds_rank0 ? open_log(log_target, log_file) : nullptr;
    py::object potential = py::cast(std::make_unique<Potential>(filename));
    Potential& potential_ref = potential.cast<Potential&>();

    bool checkpointing = true;
    std::function<void()> save;
    if (holds_rank0 && !checkpoint.is_none())
        save = [&]() {
            if (!checkpointing) return;
            py::gil_scoped_acquire gil;
            try {
                checkpoint(potential);
            } catch (const std::exception& e) {
                checkpointing = false;
                log_warning(std::string(name) + ": checkpoint failed, training goes on without checkpoints: " + e.what());
            }
        };

    process.run([&](Comm& comm, int r) {
        std::unique_ptr<Potential> own;
        if (r != 0) own = std::make_unique<Potential>(filename);
        Potential& pot = r == 0 ? potential_ref : *own;
        FitT fit(pot, std::move(shares[r]), options, comm, r == 0 ? log : nullptr, r == 0 ? save : nullptr);
        fit.run();
        if (r == 0 && finished) finished(fit);
    });
    return potential;
}

void bind_core(py::module_& m);
void bind_maxvol(py::module_& m);
void bind_pair_mtp(py::module_& m);
void bind_pair_mtp_extrapolation(py::module_& m);
void bind_mtp(py::module_& m);
void bind_mtp_fit(py::module_& m);
void bind_etn_harmonics(py::module_& m);
void bind_pair_etn(py::module_& m);
void bind_pair_etn_extrapolation(py::module_& m);
void bind_etn(py::module_& m);
void bind_etn_fit(py::module_& m);
