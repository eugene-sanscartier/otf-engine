"""Tensor heads of the ETN: their components, equivariance, parity, file and fit.

The heads sit on etn-3 at the trained coefficients of etn_reference/etn-3.etn: "dipole" reads l=1 on bond 2, and
"polarizability" reads l=0 and l=2 on bond 1. Without a reference, each test checks a property. Six structures
determine the l=0 coefficients of "polarizability" only up to the ridge, so the fit tests compare outputs.
"""

import numpy
import pytest

from conftest import ETN_REFERENCE
from etn_potentials import MAX_DIST, MIN_DIST, POTENTIALS, RADIAL_BASIS_SIZE
from otf_engine._core import FitStructure, neighbors
from otf_engine._etn import ETN, fit_etn, real_harmonics
from otf_engine._etn.tensors import cartesian_tensor, cartesian_vector, harmonic_tensor, harmonic_vector

HEADS = [("dipole", 2, [1]), ("polarizability", 1, [0, 2])]
NAMES = ["dipole", "polarizability"]
# Options of a short deterministic fit, under which the heads see the same bonds in every run
SHORT_FIT = {"iteration_limit": "0", "skip_preinit": "true", "rescale": "false", "init_random": "false", "init_species": "false", "varpro": "false", "no_mindist_update": "true", "log": "none"}


def etn_with_heads(seed=None):
    """etn-3 with HEADS at the trained coefficients of etn-3.etn, the heads at zero or, with seed, at random values."""
    species_count, species_ranks, radial_funcs_counts, radial_ranks, bond_ranks = POTENTIALS["etn-3"]
    potential = ETN(species_ranks=species_ranks, radial_funcs_counts=radial_funcs_counts, radial_ranks=radial_ranks, bond_ranks=bond_ranks, species_count=species_count, min_dist=MIN_DIST, max_dist=MAX_DIST, radial_basis_size=RADIAL_BASIS_SIZE, tensor_heads=HEADS)
    potential.set_coeffs(ETN(str(ETN_REFERENCE / "etn-3.etn")).get_coeffs())
    potential.set_trained(True)

    if seed is not None:
        rng = numpy.random.default_rng(seed)
        for h, head in enumerate(potential.get_tensor_heads()):
            potential.set_tensor_head_coeffs(h, rng.normal(size=head.coeffs.shape))
    return potential


def head_outputs(potential, atoms):
    """The compute results of potential on atoms."""
    result = potential.compute(neighbors(atoms, potential.get_max_cutoff()))
    return result


def transformed(atoms, matrix):
    """atoms with its cell and positions mapped by matrix."""
    moved = atoms.copy()
    moved.set_cell(atoms.cell.array @ matrix.T, scale_atoms=False)
    moved.positions = atoms.positions @ matrix.T
    return moved


def test_components_follow_real_harmonics():
    rng = numpy.random.default_rng(0)
    for _ in range(5):
        u = rng.normal(size=3)
        u /= numpy.linalg.norm(u)
        y = real_harmonics(3, u)[0]

        vector_ratio = harmonic_vector(u) / y[1:4]
        tensor_ratio = harmonic_tensor(numpy.outer(u, u))[1:] / y[4:9]
        assert numpy.allclose(vector_ratio, vector_ratio[0], rtol=1e-12)
        assert numpy.allclose(tensor_ratio, tensor_ratio[0], rtol=1e-12)
        assert vector_ratio[0] > 0 and tensor_ratio[0] > 0


def test_components_are_orthonormal():
    rng = numpy.random.default_rng(1)
    vector = rng.normal(size=(4, 3))
    a = rng.normal(size=(4, 3, 3))
    tensor = a + a.swapaxes(-1, -2)

    assert numpy.allclose(cartesian_vector(harmonic_vector(vector)), vector, rtol=0, atol=1e-14)
    assert numpy.allclose(cartesian_tensor(harmonic_tensor(tensor)), tensor, rtol=0, atol=1e-14)
    assert numpy.allclose(numpy.linalg.norm(harmonic_tensor(tensor), axis=-1), numpy.linalg.norm(tensor, axis=(-2, -1)), rtol=1e-14)


def test_heads_rotate_with_the_structure(structures):
    potential = etn_with_heads(seed=2)
    q, r = numpy.linalg.qr(numpy.random.default_rng(3).normal(size=(3, 3)))
    rotation = q * numpy.sign(numpy.diag(r))
    if numpy.linalg.det(rotation) < 0: rotation[:, 0] *= -1

    for atoms in structures[:3]:
        before, after = head_outputs(potential, atoms), head_outputs(potential, transformed(atoms, rotation))
        for key in ("tensors", "site_tensors"):
            dipole = cartesian_vector(before[key]["dipole"])
            assert numpy.allclose(cartesian_vector(after[key]["dipole"]), dipole @ rotation.T, rtol=1e-10, atol=1e-10)
            polarizability = cartesian_tensor(before[key]["polarizability"])
            assert numpy.allclose(cartesian_tensor(after[key]["polarizability"]), rotation @ polarizability @ rotation.T, rtol=1e-10, atol=1e-10)


def test_inversion_flips_l1_only(structures):
    potential = etn_with_heads(seed=4)
    atoms = structures[1]
    inverted = atoms.copy()
    inverted.positions = -atoms.positions

    before, after = head_outputs(potential, atoms), head_outputs(potential, inverted)
    assert numpy.allclose(after["site_tensors"]["dipole"], -before["site_tensors"]["dipole"], rtol=1e-10, atol=1e-10)
    assert numpy.allclose(after["site_tensors"]["polarizability"], before["site_tensors"]["polarizability"], rtol=1e-10, atol=1e-10)


def test_structure_output_sums_the_atoms(structures):
    result = head_outputs(etn_with_heads(seed=5), structures[0])
    for name in ("dipole", "polarizability"):
        assert numpy.allclose(result["tensors"][name], result["site_tensors"][name].sum(axis=0), rtol=1e-12)


def test_file_keeps_the_heads(structures, tmp_path):
    potential = etn_with_heads(seed=6)
    potential.write(tmp_path / "heads.etn")
    read = ETN(str(tmp_path / "heads.etn"))

    assert [(head.name, head.bond, list(head.ls)) for head in read.get_tensor_heads()] == HEADS
    for head, read_head in zip(potential.get_tensor_heads(), read.get_tensor_heads()):
        assert numpy.array_equal(head.coeffs, read_head.coeffs)
    assert numpy.array_equal(head_outputs(read, structures[0])["tensors"]["dipole"], head_outputs(potential, structures[0])["tensors"]["dipole"])


def test_untrained_file_declares_the_heads(tmp_path):
    potential = etn_with_heads()
    potential.set_trained(False)
    potential.write(tmp_path / "untrained.etn")
    read = ETN(str(tmp_path / "untrained.etn"))
    assert not read.is_trained()
    assert [(head.name, head.bond, list(head.ls)) for head in read.get_tensor_heads()] == HEADS


@pytest.mark.parametrize("heads", [[("end", 0, [0])], [("end", 3, [0])], [("missing", 1, [3])], [("twice", 1, [1, 1])], [("same", 1, [0]), ("same", 2, [0])]])
def test_constructor_rejects_a_bad_head(heads):
    species_count, species_ranks, radial_funcs_counts, radial_ranks, bond_ranks = POTENTIALS["etn-3"]
    with pytest.raises(RuntimeError):
        ETN(species_ranks=species_ranks, radial_funcs_counts=radial_funcs_counts, radial_ranks=radial_ranks, bond_ranks=bond_ranks, species_count=species_count, min_dist=MIN_DIST, max_dist=MAX_DIST, radial_basis_size=RADIAL_BASIS_SIZE, tensor_heads=heads)


def fitted(path, structures, cutoff, ranks=1):
    """fit_etn on the labelled structures under SHORT_FIT, taking the targets of both heads."""
    fit_structures = [FitStructure(atoms, cutoff, k + 1, tensor_names=NAMES) for k, atoms in enumerate(structures)]
    potential = fit_etn(str(path), fit_structures, SHORT_FIT, ranks)
    return potential


def labelled_with_teacher(structures, path, per_atom):
    """structures labelled by a teacher: the energy coefficients that SHORT_FIT reaches from the potential in path,
    with the heads of seed 7, its outputs stored per structure or per atom."""
    teacher = fitted(path, structures, MAX_DIST)
    rng = numpy.random.default_rng(7)
    for h, head in enumerate(teacher.get_tensor_heads()):
        teacher.set_tensor_head_coeffs(h, rng.normal(size=head.coeffs.shape))

    labelled = []
    for atoms in structures:
        copy = atoms.copy()
        copy.calc = atoms.calc
        result = head_outputs(teacher, atoms)
        for name in NAMES:
            if per_atom: copy.arrays[name] = result["site_tensors"][name]
            else: copy.info[name] = result["tensors"][name]
        labelled += [copy]
    return teacher, labelled


@pytest.mark.parametrize("per_atom", [False, True])
def test_fit_recovers_teacher_heads(structures, tmp_path, per_atom):
    path = tmp_path / "student.etn"
    etn_with_heads().write(path)
    teacher, labelled = labelled_with_teacher(structures, path, per_atom)

    student = fitted(path, labelled, MAX_DIST)

    assert numpy.array_equal(student.get_coeffs(), teacher.get_coeffs())
    key = "site_tensors" if per_atom else "tensors"
    for atoms in labelled:
        result, reference = head_outputs(student, atoms), head_outputs(teacher, atoms)
        for name in NAMES:
            assert numpy.allclose(result[key][name], reference[key][name], rtol=1e-6, atol=1e-8)


def test_fit_agrees_on_threads(structures, tmp_path):
    path = tmp_path / "student.etn"
    etn_with_heads().write(path)
    _, labelled = labelled_with_teacher(structures, path, per_atom=False)

    one, three = (fitted(path, labelled, MAX_DIST, ranks) for ranks in (1, 3))
    for atoms in labelled:
        result_one, result_three = head_outputs(one, atoms), head_outputs(three, atoms)
        for name in NAMES:
            assert numpy.allclose(result_one["tensors"][name], result_three["tensors"][name], rtol=1e-8, atol=1e-10)


def test_fit_rejects_a_target_of_the_wrong_size(structures, tmp_path):
    path = tmp_path / "student.etn"
    etn_with_heads().write(path)
    _, labelled = labelled_with_teacher(structures[:2], path, per_atom=False)
    labelled[1].info["dipole"] = numpy.zeros(4)

    with pytest.raises(RuntimeError, match="dipole"):
        fitted(path, labelled, MAX_DIST, ranks=2)


@pytest.mark.parametrize("per_atom", [False, True])
@pytest.mark.parametrize("varpro", ["false", "true"])
def test_joint_gradient(structures, tmp_path, per_atom, varpro):
    """Under tensor_weight, the objective's gradient matches fourth-order finite differences along 4 directions."""
    from otf_engine._etn._etn_testing import ETNObjective

    path = tmp_path / "student.etn"
    etn_with_heads().write(path)
    teacher, labelled = labelled_with_teacher(structures, path, per_atom)
    fit_structures = [FitStructure(atoms, teacher.get_max_cutoff(), k + 1, tensor_names=NAMES) for k, atoms in enumerate(labelled)]
    objective = ETNObjective(str(path), fit_structures, SHORT_FIT | {"varpro": varpro, "tensor_weight": "0.5"})
    x = numpy.asarray(ETN(str(path)).get_coeffs())
    grad = objective(x)[1]

    rng = numpy.random.default_rng(0)
    for _ in range(4):
        xi = rng.standard_normal(len(x)) * (grad != 0.0)
        xi /= numpy.linalg.norm(xi)
        analytic = grad @ xi
        errors = []
        for h in (1e-2, 1e-3, 1e-4):
            f = {m: objective(x + m * h * xi)[0] for m in (-2, -1, 1, 2)}
            fd = (8 * (f[1] - f[-1]) - (f[2] - f[-2])) / (12 * h)
            errors += [abs(fd - analytic) / abs(analytic)]
        assert min(errors) < 1e-4


def test_loss_grad_through_site_tensors(structures):
    """eval_site_tensors gives the site_tensors of compute, and eval_loss_grad_backwards matches the central differences
    of a loss quadratic in the site tensors and linear in the energy, along the coefficients of the ETN and of each head."""
    potential = etn_with_heads(seed=10)
    nl = neighbors(structures[1], potential.get_max_cutoff())
    coeffs = numpy.asarray(potential.get_coeffs())
    head_coeffs = [head.coeffs for head in potential.get_tensor_heads()]

    def loss(c, heads):
        potential.set_coeffs(c)
        for h, w in enumerate(heads): potential.set_tensor_head_coeffs(h, w)
        result = potential.compute(nl)
        return 0.3 * result["energy"] + sum((result["site_tensors"][name] ** 2).sum() for name in NAMES)

    forwards_pass = potential.eval_loss_grad_forwards(nl)
    site_tensors = potential.eval_site_tensors(forwards_pass)
    expected = potential.compute(nl)["site_tensors"]
    for name in NAMES: numpy.testing.assert_allclose(site_tensors[name], expected[name], rtol=1e-12, atol=1e-14)
    grad, head_grads = potential.eval_loss_grad_backwards(forwards_pass, {name: 2 * site_tensors[name] for name in NAMES}, 0.3)

    rng = numpy.random.default_rng(11)
    step = 1e-5
    xi = rng.standard_normal(len(coeffs))
    numeric = (loss(coeffs + step * xi, head_coeffs) - loss(coeffs - step * xi, head_coeffs)) / (2 * step)
    assert numeric == pytest.approx(grad @ xi, rel=1e-6)
    for h, name in enumerate(NAMES):
        xi = rng.standard_normal(head_coeffs[h].shape)
        moved = [[w + sign * step * xi if k == h else w for k, w in enumerate(head_coeffs)] for sign in (1, -1)]
        numeric = (loss(coeffs, moved[0]) - loss(coeffs, moved[1])) / (2 * step)
        assert numeric == pytest.approx((head_grads[name] * xi).sum(), rel=1e-6)


def tensor_rmse(potential, labelled):
    """RMSE of the structure outputs of both heads of potential against the targets of labelled."""
    squares = [(head_outputs(potential, atoms)["tensors"][name] - atoms.info[name]) ** 2 for atoms in labelled for name in NAMES]
    return numpy.sqrt(numpy.mean(numpy.concatenate(squares)))


def test_joint_fit_lowers_tensor_error(structures, tmp_path):
    """Against a teacher with other cores, 40 steps of the joint fit end with a tensor error below half that of 40 steps
    of the energy fit followed by the fit of the heads."""
    path = tmp_path / "student.etn"
    etn_with_heads().write(path)
    rng = numpy.random.default_rng(8)
    teacher = etn_with_heads(seed=9)
    teacher.set_coeffs(numpy.asarray(teacher.get_coeffs()) * (1 + 0.3 * rng.standard_normal(teacher.get_coeff_count())))
    labelled = []
    for atoms in structures:
        copy = atoms.copy()
        copy.calc = atoms.calc
        for name in NAMES: copy.info[name] = head_outputs(teacher, atoms)["tensors"][name]
        labelled += [copy]
    fit_structures = lambda: [FitStructure(atoms, MAX_DIST, k + 1, tensor_names=NAMES) for k, atoms in enumerate(labelled)]

    options = SHORT_FIT | {"iteration_limit": "40"}
    separate = fit_etn(str(path), fit_structures(), options, 1)
    joint = fit_etn(str(path), fit_structures(), options | {"tensor_weight": "1000"}, 1)
    assert tensor_rmse(joint, labelled) < 0.5 * tensor_rmse(separate, labelled)


def test_joint_fit_agrees_on_threads(structures, tmp_path):
    """The joint fit takes the same steps on 1 and 3 threads, to rounding."""
    from otf_engine._etn._etn_testing import fit_etn_steps

    path = tmp_path / "student.etn"
    etn_with_heads().write(path)
    _, labelled = labelled_with_teacher(structures, path, per_atom=True)
    options = SHORT_FIT | {"iteration_limit": "5", "tensor_weight": "0.5"}
    steps = [fit_etn_steps(str(path), [FitStructure(atoms, MAX_DIST, k + 1, tensor_names=NAMES) for k, atoms in enumerate(labelled)], options, ranks)[1] for ranks in (1, 3)]

    assert [len(s) for s in steps[0]] == [len(s) for s in steps[1]]
    numpy.testing.assert_allclose(numpy.concatenate(steps[0]), numpy.concatenate(steps[1]), rtol=1e-8)
