import dataclasses
from types import SimpleNamespace

import einops
import pytest
import torch

from diffusion_for_multi_scale_molecular_dynamics.namespace import AXL
from diffusion_for_multi_scale_molecular_dynamics.sample_maker.generator.constrained_langevin_generator import \
    ConstrainedLangevinGenerator
from diffusion_for_multi_scale_molecular_dynamics.sample_maker.generator.predictor_corrector_axl_generator import \
    PredictorCorrectorAXLGenerator
from diffusion_for_multi_scale_molecular_dynamics.sample_maker.generator.sampling_constraint import \
    SamplingConstraint
from tests.fake_data_utils import generate_random_string
from tests.sample_maker.generator.test_langevin_generator import \
    TestLangevinGenerator

_available_devices = [torch.device("cpu")]

if torch.cuda.is_available():
    _available_devices.append(torch.device("cuda"))


class TestConstrainedLangevinGenerator(TestLangevinGenerator):

    # Overload the device to not include MPS. Something in how we noise the arrays isn't available in MPS.
    @pytest.fixture(params=_available_devices)
    def device(self, request):
        return request.param

    @pytest.fixture()
    def elements(self, num_atom_types):
        return [generate_random_string(size=4) for _ in range(num_atom_types)]

    @pytest.fixture()
    def number_of_constraints(self, number_of_atoms):
        return number_of_atoms // 2

    @pytest.fixture()
    def constrained_indices(self, number_of_atoms, number_of_constraints):
        return torch.randperm(number_of_atoms)[:number_of_constraints]

    @pytest.fixture()
    def constrained_relative_coordinates(self, number_of_constraints, spatial_dimension):
        return torch.rand(number_of_constraints, spatial_dimension)

    @pytest.fixture()
    def constrained_atom_types(self, number_of_constraints, elements):
        return torch.randint(0, len(elements), (number_of_constraints,))

    @pytest.fixture()
    def sampling_constraint(self, elements, constrained_relative_coordinates,
                            constrained_atom_types, constrained_indices):
        return SamplingConstraint(elements=elements,
                                  constrained_relative_coordinates=constrained_relative_coordinates,
                                  constrained_atom_types=constrained_atom_types,
                                  constrained_indices=constrained_indices)

    @pytest.fixture()
    def pc_generator(self, noise_parameters, sampling_parameters, axl_network, sampling_constraint):
        generator = ConstrainedLangevinGenerator(
            noise_parameters=noise_parameters,
            sampling_parameters=sampling_parameters,
            axl_network=axl_network,
            sampling_constraints=sampling_constraint
        )
        return generator

    @pytest.fixture()
    def composition(
        self,
        number_of_samples,
        number_of_atoms,
        spatial_dimension,
        num_atom_types,
        device,
    ):
        return AXL(
            A=torch.randint(
                0, num_atom_types + 1, (number_of_samples, number_of_atoms)
            ).to(device),
            X=torch.rand(number_of_samples, number_of_atoms, spatial_dimension).to(
                device
            ),
            L=torch.rand(
                number_of_samples, spatial_dimension * (spatial_dimension - 1)
            ).to(
                device
            ),
        )

    @pytest.fixture()
    def repaint_is_used(self):
        # Since we are repainting the atom types, there can be many changes in one pass, and
        # masking can be changed.
        return True

    def test_apply_constraint(
        self, pc_generator, composition, sampling_constraint, device
    ):
        batch_size = composition.X.shape[0]
        constrained_composition = pc_generator._apply_constraint(composition, device)

        constrained_a = einops.repeat(sampling_constraint.constrained_atom_types.to(device),
                                      "n -> b n",
                                      b=batch_size,
                                      )

        constrained_x = einops.repeat(sampling_constraint.constrained_relative_coordinates.to(device),
                                      "n d -> b n d",
                                      b=batch_size,
                                      )

        torch.testing.assert_close(constrained_a, constrained_composition.A[:, sampling_constraint.constrained_indices])
        torch.testing.assert_close(constrained_x, constrained_composition.X[:, sampling_constraint.constrained_indices])

    def test_get_composition_0_known(self, pc_generator, number_of_samples, sampling_constraint, device) -> AXL:
        composition0_known = pc_generator._get_composition_0_known(number_of_samples, device)

        batch_size = composition0_known.X.shape[0]

        constrained_a = einops.repeat(sampling_constraint.constrained_atom_types.to(device),
                                      "n -> b n",
                                      b=batch_size,
                                      )

        constrained_x = einops.repeat(sampling_constraint.constrained_relative_coordinates.to(device),
                                      "n d -> b n d",
                                      b=batch_size,
                                      )

        torch.testing.assert_close(constrained_a, composition0_known.A[:, sampling_constraint.constrained_indices])
        torch.testing.assert_close(constrained_x, composition0_known.X[:, sampling_constraint.constrained_indices])

    def test_predictor_step_relative_coordinates_and_lattice(self, pc_generator, composition, sampling_constraint,
                                                             number_of_samples, mocker, noise, device):
        z_coordinates = pc_generator._draw_coordinates_gaussian_sample(number_of_samples).to(composition.X)
        mocker.patch.object(pc_generator, "_draw_coordinates_gaussian_sample", return_value=z_coordinates,)
        z_lattice = pc_generator._draw_lattice_gaussian_sample(number_of_samples).to(composition.L)
        mocker.patch.object(pc_generator, "_draw_lattice_gaussian_sample", return_value=z_lattice)

    @pytest.fixture(params=[1, 3])
    def number_of_resamplings(self, request):
        return request.param

    @pytest.fixture(params=[1, 2])
    def jump_length(self, request):
        return request.param

    @pytest.fixture()
    def resampling_generator(self, noise_parameters, sampling_parameters, cell_dimensions, axl_network,
                             sampling_constraint, number_of_resamplings, jump_length):
        fixed_lattice_sampling_parameters = dataclasses.replace(
            sampling_parameters, use_fixed_lattice_parameters=True, cell_dimensions=cell_dimensions
        )
        return ConstrainedLangevinGenerator(
            noise_parameters=noise_parameters,
            sampling_parameters=fixed_lattice_sampling_parameters,
            axl_network=axl_network,
            sampling_constraints=sampling_constraint,
            number_of_resamplings=number_of_resamplings,
            jump_length=jump_length,
        )

    def test_resampling_calls(self, resampling_generator, number_of_samples, number_of_resamplings, jump_length,
                              number_of_corrector_steps, total_time_steps, mocker, device):
        predictor_spy = mocker.patch.object(resampling_generator, "predictor_step",
                                            wraps=resampling_generator.predictor_step)
        corrector_spy = mocker.patch.object(resampling_generator, "corrector_step",
                                            wraps=resampling_generator.corrector_step)
        renoise_spy = mocker.patch.object(resampling_generator, "_renoise_composition",
                                          wraps=resampling_generator._renoise_composition)

        starting_composition = resampling_generator.initialize(number_of_samples, device)
        resampling_generator.sample_from_noisy_composition(starting_composition, total_time_steps, 0)

        jump_points = list(range(0, total_time_steps - jump_length, jump_length))
        expected_number_of_predictor_calls = (
            total_time_steps + (number_of_resamplings - 1) * jump_length * len(jump_points)
        )
        expected_corrector_indices = [
            index for index in range(total_time_steps - 1, -1, -1) for _ in range(number_of_corrector_steps)
        ]
        expected_renoise_indices = [
            (jump_point, jump_point + jump_length)
            for jump_point in reversed(jump_points) for _ in range(number_of_resamplings - 1)
        ]

        assert predictor_spy.call_count == expected_number_of_predictor_calls
        assert [call.args[1] for call in corrector_spy.call_args_list] == expected_corrector_indices
        assert [call.args[1:] for call in renoise_spy.call_args_list] == expected_renoise_indices

    def test_single_resampling_is_the_base_loop(self, pc_generator, number_of_samples, total_time_steps, device):
        starting_composition = pc_generator.initialize(number_of_samples, device)

        torch.manual_seed(123)
        expected_composition = PredictorCorrectorAXLGenerator.sample_from_noisy_composition(
            pc_generator, AXL(*(field.clone() for field in starting_composition)), total_time_steps, 0
        )
        torch.manual_seed(123)
        computed_composition = pc_generator.sample_from_noisy_composition(
            AXL(*(field.clone() for field in starting_composition)), total_time_steps, 0
        )

        torch.testing.assert_close(computed_composition.A, expected_composition.A)
        torch.testing.assert_close(computed_composition.X, expected_composition.X)
        torch.testing.assert_close(computed_composition.L, expected_composition.L)

    def test_renoise_composition(self, pc_generator, number_of_atoms, spatial_dimension, total_time_steps, device):
        # 20000 samples x 8 atoms = 160000 values per direction: the relative error on the variance is
        # sqrt(2 / N) ~ 0.35%, so a 5% tolerance is enough.
        number_of_samples = 20000
        # A 1000 Angstrom cell avoids any accidental wrapping, since sigma <= 5 Angstrom.
        cell_length = 1000.0
        # The last time step masks every atom (beta_T = 1), so we stop at T - 1 to test a non-trivial transition.
        index_from, index_to = 0, total_time_steps - 1
        mask_index = pc_generator.num_classes - 1

        # The first half of the atoms are unmasked and the second half are MASK, to test both transitions.
        atom_types = torch.zeros(number_of_samples, number_of_atoms, dtype=torch.long)
        atom_types[:, number_of_atoms // 2:] = mask_index
        composition = AXL(
            A=atom_types.to(device),
            X=torch.rand(number_of_samples, number_of_atoms, spatial_dimension).to(device),
            L=torch.cat([torch.full((number_of_samples, spatial_dimension), cell_length),
                         torch.zeros(number_of_samples, spatial_dimension * (spatial_dimension - 1) // 2)],
                        dim=1).to(device),
        )

        renoised_composition = pc_generator._renoise_composition(
            AXL(*(field.clone() for field in composition)), index_from, index_to
        )

        # The minimum image undoes the wrapping of the renoised coordinates into [0, 1).
        relative_displacements = renoised_composition.X - composition.X
        relative_displacements = relative_displacements - torch.round(relative_displacements)
        cartesian_variance = (cell_length * relative_displacements).var(dim=(0, 1))
        expected_variance = pc_generator.noise.g_squared[index_from:index_to].sum().item()
        torch.testing.assert_close(cartesian_variance.cpu(),
                                   torch.full((spatial_dimension,), expected_variance), rtol=0.05, atol=1e-6)
        assert ((renoised_composition.X >= 0) & (renoised_composition.X < 1)).all()

        unmasked_atom_types = renoised_composition.A[:, :number_of_atoms // 2]
        masked_atom_types = renoised_composition.A[:, number_of_atoms // 2:]
        # An unmasked atom stays unmasked with probability prod_k (1 - beta_k), else it becomes MASK. With 80000
        # unmasked atoms, the standard error on this fraction is below 0.002, so a 0.01 tolerance is enough.
        stay_probability = torch.prod(1 - pc_generator.noise.beta[index_from:index_to]).item()
        assert ((unmasked_atom_types == 0) | (unmasked_atom_types == mask_index)).all()
        fraction_still_unmasked = (unmasked_atom_types == 0).float().mean().item()
        assert fraction_still_unmasked == pytest.approx(stay_probability, abs=0.01)
        assert (masked_atom_types == mask_index).all()

        torch.testing.assert_close(renoised_composition.L, composition.L)

    def test_sample_satisfies_constraints_with_resampling(self, resampling_generator, sampling_constraint,
                                                          number_of_samples, device):
        samples = resampling_generator.sample(number_of_samples, device)

        expected_atom_types = einops.repeat(sampling_constraint.constrained_atom_types.to(device), "n -> b n",
                                            b=number_of_samples)
        expected_coordinates = einops.repeat(sampling_constraint.constrained_relative_coordinates.to(device),
                                             "n d -> b n d", b=number_of_samples)
        torch.testing.assert_close(samples.A[:, sampling_constraint.constrained_indices], expected_atom_types)
        torch.testing.assert_close(samples.X[:, sampling_constraint.constrained_indices], expected_coordinates)
        assert (samples.A != resampling_generator.masked_atom_type_index).all()


class TestTimeIndexSchedule:

    @pytest.mark.parametrize(
        "number_of_resamplings, jump_length, starting_step_index, ending_step_index, expected_schedule",
        [
            (3, 10, 30, 0,
             list(range(30, 9, -1)) + [20] + list(range(19, 9, -1)) + [20] + list(range(19, 9, -1))
             + list(range(9, -1, -1)) + [10] + list(range(9, -1, -1)) + [10] + list(range(9, -1, -1))),
            (1, 5, 30, 0, list(range(30, -1, -1))),
            (3, 10, 10, 0, list(range(10, -1, -1))),
            (2, 3, 12, 4,
             list(range(12, 6, -1)) + [10] + list(range(9, 6, -1)) + list(range(6, 3, -1)) + [7]
             + list(range(6, 3, -1))),
        ],
    )
    def test_get_time_index_schedule(self, number_of_resamplings, jump_length, starting_step_index,
                                     ending_step_index, expected_schedule):
        generator = SimpleNamespace(number_of_resamplings=number_of_resamplings, jump_length=jump_length)
        schedule = ConstrainedLangevinGenerator._get_time_index_schedule(
            generator, starting_step_index, ending_step_index
        )
        assert schedule == expected_schedule
        assert max(schedule) == starting_step_index
        assert schedule[-1] == ending_step_index
