from typing import Dict, List, Optional

import torch
from tqdm import tqdm

from diffusion_for_multi_scale_molecular_dynamics.diffusion_model.data_module.diffusion.noising_transform import \
    NoisingTransform
from diffusion_for_multi_scale_molecular_dynamics.diffusion_model.noise_schedulers.noise_parameters import \
    NoiseParameters
from diffusion_for_multi_scale_molecular_dynamics.namespace import (
    ATOM_TYPES, AXL, LATTICE_PARAMETERS, NOISY_ATOM_TYPES,
    NOISY_RELATIVE_COORDINATES, NUMBER_OF_ATOMS, RELATIVE_COORDINATES)
from diffusion_for_multi_scale_molecular_dynamics.sample_maker.generator.langevin_generator import \
    LangevinGenerator
from diffusion_for_multi_scale_molecular_dynamics.sample_maker.generator.predictor_corrector_axl_generator import \
    PredictorCorrectorSamplingParameters
from diffusion_for_multi_scale_molecular_dynamics.sample_maker.generator.sampling_constraint import \
    SamplingConstraint
from diffusion_for_multi_scale_molecular_dynamics.sample_maker.generator.trajectory_initializer import \
    TrajectoryInitializer
from diffusion_for_multi_scale_molecular_dynamics.score_network.score_network import \
    ScoreNetwork
from diffusion_for_multi_scale_molecular_dynamics.utils.basis_transformations import \
    map_relative_coordinates_to_unit_cell
from diffusion_for_multi_scale_molecular_dynamics.utils.d3pm_utils import \
    class_index_to_onehot


class ConstrainedLangevinGenerator(LangevinGenerator):
    """Constrained Annealed Langevin Dynamics Generator.

    This generator implements the repainting algorithm presented in the paper
        "RePaint: Inpainting using Denoising Diffusion Probabilistic Models".

    The corrector steps are only applied the last time the trajectory reaches a time index.
    """
    def __init__(
        self,
        noise_parameters: NoiseParameters,
        sampling_parameters: PredictorCorrectorSamplingParameters,
        axl_network: ScoreNetwork,
        sampling_constraints: SamplingConstraint,
        trajectory_initializer: Optional[TrajectoryInitializer] = None,
        number_of_resamplings: int = 1,
        jump_length: int = 1,
    ):
        """Init method.

        Args:
            noise_parameters: noise parameters of the diffusion model.
            sampling_parameters: sampling parameters of the predictor-corrector scheme.
            axl_network: score network.
            sampling_constraints: positions and atom types of the constrained atoms.
            trajectory_initializer: initializer of the sampling trajectory. Defaults to a fully random one.
            number_of_resamplings: number of times each block of jump_length time steps is denoised. Defaults to 1,
                which is the default inpainting.
            jump_length: number of time steps the trajectory jumps back up when resampling. Defaults to 1.
        """
        super().__init__(
            noise_parameters=noise_parameters,
            sampling_parameters=sampling_parameters,
            axl_network=axl_network,
            trajectory_initializer=trajectory_initializer,
        )

        assert number_of_resamplings >= 1, f"number_of_resamplings must be at least 1. Got {number_of_resamplings}."
        assert jump_length >= 1, f"jump_length must be at least 1. Got {jump_length}."
        assert number_of_resamplings == 1 or self.use_fixed_lattice_parameters, \
            "Resampling does not re-noise the lattice parameters: it requires fixed lattice parameters."
        self.number_of_resamplings = number_of_resamplings
        self.jump_length = jump_length

        self.sampling_constraints = sampling_constraints

        number_of_constraints, spatial_dimension = (
            self.sampling_constraints.constrained_relative_coordinates.shape
        )

        assert len(sampling_constraints.elements) == sampling_parameters.num_atom_types, \
            "Inconsistent number of atom types vs. elements list"

        assert (
            number_of_constraints <= self.number_of_atoms
        ), "There are more constrained positions than atoms!"
        assert (
            spatial_dimension <= self.spatial_dimension
        ), "The spatial dimension of the constrained relative coordinates is inconsistent"

        if self.sampling_constraints.constrained_indices is None:
            # We impose that the first positions are constrained.
            # This should have no consequence for a permutation equivariant model.
            self.constraint_indices = torch.arange(number_of_constraints)
        else:
            self.constraint_indices = self.sampling_constraints.constrained_indices

        self.noising_transform = NoisingTransform(noise_parameters=noise_parameters,
                                                  num_atom_types=sampling_parameters.num_atom_types,
                                                  spatial_dimension=sampling_parameters.spatial_dimension,
                                                  use_fixed_lattice_parameters=True,
                                                  use_optimal_transport=False)

    def _apply_constraint(self, composition: AXL, device: torch.device) -> AXL:
        """This method applies the coordinate constraint on the input configuration."""
        x = composition.X
        a = composition.A
        x[:, self.constraint_indices] = self.sampling_constraints.constrained_relative_coordinates.to(device)
        a[:, self.constraint_indices] = self.sampling_constraints.constrained_atom_types.to(device)

        updated_axl = AXL(A=a, X=x, L=composition.L)
        return updated_axl

    def _get_composition_0_known(self, number_of_samples: int, device: torch.device) -> AXL:
        """Get composition_0_known.

        Initialize configurations that satisfy the constraint, but are otherwise random.
        Since the noising process is 'atom-per-atom', the non-constrained terms should have no impact.
        """
        composition0_known = self.initialize(number_of_samples, device)
        composition0_known = self._apply_constraint(composition0_known, device)
        return composition0_known

    def predictor_step(
        self,
        composition_i: AXL,
        index_i: int,
        cartesian_forces: torch.Tensor,
    ) -> AXL:
        """Predictor step.

        We overload the base class predictor_step to apply REPAINT.

        Args:
            composition_i : sampled composition (atom types, relative coordinates, lattice vectors), at time step i.
            index_i : index of the time step.
            cartesian_forces: forces conditioning the sampling process

        Returns:
            composition_im1 : sampled composition, at time step i - 1.
        """
        raw_composition_im1 = super().predictor_step(composition_i=composition_i,
                                                     index_i=index_i,
                                                     cartesian_forces=cartesian_forces)

        composition_im1 = self._repaint_composition(raw_composition_i=raw_composition_im1,
                                                    index_i=index_i - 1)
        return composition_im1

    def _noise_composition(self, input_composition: AXL, index_i: int) -> AXL:
        """This method applies noise to the input composition."""
        if index_i == 0:
            # This must be the final denoising step, and the composition is already at t=0. Do not noise!
            return input_composition

        number_of_samples = input_composition.A.shape[0]
        input_batch = {ATOM_TYPES: input_composition.A,
                       RELATIVE_COORDINATES: input_composition.X,
                       LATTICE_PARAMETERS: input_composition.L,
                       NUMBER_OF_ATOMS: torch.full((number_of_samples,), self.number_of_atoms,
                                                   dtype=torch.long, device=input_composition.A.device)}

        output_batch = self.noising_transform.transform_given_time_index(input_batch, index_i)
        noised_composition_i = AXL(A=output_batch[NOISY_ATOM_TYPES],
                                   X=output_batch[NOISY_RELATIVE_COORDINATES],
                                   L=input_composition.L)
        return noised_composition_i

    def _repaint_composition(self, raw_composition_i: AXL, index_i: int) -> AXL:
        """Repaint composition.

        Args:
            raw_composition_i: an AXL composition for index i
            index_i: the diffusion time index i.

        Returns:
            repainted_composition_i: an AXL composition for index i, with applied constraints.
        """
        x_i = raw_composition_i.X
        a_i = raw_composition_i.A

        device = x_i.device
        number_of_samples = x_i.shape[0]

        composition_0_known = self._get_composition_0_known(number_of_samples, device)

        # Noise a composition satisfying the constraints from t_0 to t_i
        composition_i_known = self._noise_composition(input_composition=composition_0_known,
                                                      index_i=index_i)

        # Combine the known and unknown
        x_i[:, self.constraint_indices] = composition_i_known.X[:, self.constraint_indices]
        a_i[:, self.constraint_indices] = composition_i_known.A[:, self.constraint_indices]

        composition_im1 = AXL(A=a_i, X=x_i, L=raw_composition_i.L)
        return composition_im1

    def _get_time_index_schedule(self, starting_step_index: int, ending_step_index: int) -> List[int]:
        """Get the time indices visited by the RePaint resampling schedule, going back and forth in time.

        For example, with jump_length = 10 and number_of_resamplings = 3, starting at 30:
            30 -> 20 -> 10 -> 20 -> 10 -> 20 -> 10 -> 0 -> 10 -> 0 -> 10 -> 0,
        where every descent is made one time index at a time and every ascent in a single step.

        Args:
            starting_step_index: the time index of the starting time for denoising.
            ending_step_index: the time index of the final time for denoising.

        Returns:
            schedule: the visited time indices, in order, from starting_step_index to ending_step_index.
        """
        remaining_jumps = {
            jump_point: self.number_of_resamplings - 1
            for jump_point in range(ending_step_index, starting_step_index - self.jump_length, self.jump_length)
        }
        schedule = [starting_step_index]
        time_index = starting_step_index
        while time_index > ending_step_index:
            time_index -= 1
            schedule.append(time_index)
            if remaining_jumps.get(time_index, 0) > 0:
                remaining_jumps[time_index] -= 1
                time_index += self.jump_length
                schedule.append(time_index)
        return schedule

    @staticmethod
    def _get_last_descent_positions(schedule: List[int]) -> Dict[int, int]:
        """Get, for every time index, the position in the schedule where it is reached for the last time going down.

        This is where the corrector steps are applied.

        Args:
            schedule: the visited time indices (see _get_time_index_schedule).

        Returns:
            last_descent_positions: dictionary from a time index to its position in the schedule.
        """
        last_descent_positions = dict()
        for position in range(1, len(schedule)):
            if schedule[position] < schedule[position - 1]:
                last_descent_positions[schedule[position]] = position
        return last_descent_positions

    def _renoise_composition(self, composition: AXL, index_from: int, index_to: int) -> AXL:
        """Noise a composition forward, from time index index_from to the larger time index index_to.

        The relative coordinates receive a Gaussian increment of Cartesian variance sigma_to^2 - sigma_from^2, and the
        atom types follow the transition Q_{from + 1} ... Q_{to}. The lattice parameters are not noised.

        Args:
            composition: composition at time index index_from.
            index_from: time index of the input composition.
            index_to: time index of the output composition, larger than index_from.

        Returns:
            renoised_composition: composition at time index index_to.
        """
        number_of_samples = composition.X.shape[0]
        lattice_diagonals = composition.L[:, :self.spatial_dimension]

        variance_cart = self.noise.g_squared[index_from:index_to].sum().to(composition.X)
        z_coordinates = self._draw_coordinates_gaussian_sample(number_of_samples).to(composition.X)
        x_to = map_relative_coordinates_to_unit_cell(
            composition.X + torch.sqrt(variance_cart) * z_coordinates / lattice_diagonals[:, None, :]
        )

        transition_matrix = self.noise.q_matrix[index_from]
        for q_matrix in self.noise.q_matrix[index_from + 1:index_to]:
            transition_matrix = transition_matrix @ q_matrix
        one_hot_atom_types = class_index_to_onehot(composition.A, num_classes=self.num_classes).to(composition.X)
        transition_probabilities = one_hot_atom_types @ transition_matrix.to(composition.X)
        a_to = torch.distributions.Categorical(probs=transition_probabilities).sample()

        return AXL(A=a_to, X=x_to, L=composition.L)

    def sample_from_noisy_composition(
        self,
        starting_noisy_composition: AXL,
        starting_step_index: int,
        ending_step_index: int,
    ) -> AXL:
        """Sample from noisy composition, following the RePaint resampling schedule.

        Going down a time step is a predictor step, which applies the constraint. Going up is a re-noising of the
        composition. The corrector steps are applied the last time the schedule reaches a time index going down.
        With number_of_resamplings = 1, this is the predictor-corrector loop of the base class.

        Args:
            starting_noisy_composition: an AXL composition, assumed to correspond to the time step described by
                "starting_step_index".
            starting_step_index: the time index of the starting time for denoising.
            ending_step_index: the time index of the final time for denoising.

        Returns:
            samples: AXL samples (atom types, relative coordinates, lattice vectors) at the time corresponding to
                "ending_step_index".
        """
        assert (
            starting_step_index > ending_step_index
        ), "It is nonsensical for starting_step_index to be smaller or equal to ending_step_index."
        assert ending_step_index >= 0, "ending step should be larger or equal to zero."

        schedule = self._get_time_index_schedule(starting_step_index, ending_step_index)
        last_descent_positions = self._get_last_descent_positions(schedule)

        composition = starting_noisy_composition
        forces = torch.zeros_like(composition.X)

        for position in tqdm(range(1, len(schedule)), disable=not self.progress_bar):
            index_from, index_to = schedule[position - 1], schedule[position]
            if index_to > index_from:
                composition = self._renoise_composition(composition, index_from, index_to)
                continue

            composition = self.predictor_step(composition, index_from, forces)
            if position == last_descent_positions[index_to]:
                for _ in range(self.number_of_corrector_steps):
                    composition = self.corrector_step(composition, index_to, forces)
        return composition

    def sample(
        self, number_of_samples: int, device: torch.device,
    ) -> AXL:
        """Sample.

        This method draws samples, imposing the satisfaction of positional constraints.

        Args:
            number_of_samples : number of samples to draw.
            device: device to use (cpu, cuda, etc.). Should match the PL model location.

        Returns:
            samples: composition samples as AXL namedtuple (atom types, reduced coordinates, lattice vectors)
        """
        composition_i = super().sample(number_of_samples=number_of_samples, device=device)
        # apply the constraint one last time
        composition_i = self._apply_constraint(composition_i, device)
        return composition_i
