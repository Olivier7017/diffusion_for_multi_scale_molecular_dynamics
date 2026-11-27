"""Moment Tensor Potential run through the lammps-mtp-kokkos interface."""

from pathlib import Path
from typing import List

from diffusion_for_multi_scale_molecular_dynamics.io.lammps.potential.potential import \
    LammpsPotential


class MtpPotential(LammpsPotential):
    """Moment Tensor Potential run through the lammps-mtp-kokkos pair_style."""

    calculation_type = "mtp"
    name = "MTP"

    def __init__(self, mtp_file_path: Path, chunksize: int = 32768):
        """Init method.

        Args:
            mtp_file_path: path to the trained MTP potential file.
            chunksize: maximum number of atoms per pass of the Kokkos pair_style. Only used with Kokkos.
                Defaults to 32768.
        """
        if not mtp_file_path.is_file():
            raise ValueError(f"The file '{mtp_file_path}' does not exist. Review input.")

        self._mtp_file_path = mtp_file_path.resolve()
        self._chunksize = chunksize

    @property
    def mtp_file_path(self) -> Path:
        """Path to the trained MTP potential file."""
        return self._mtp_file_path

    def interaction_commands(
        self, elements_string: str, with_uncertainty: bool = False, kokkos: bool = False
    ) -> List[str]:
        """Return the MTP interaction commands.

        Without uncertainty it uses the plain 'mtp' pair_style; with uncertainty it uses 'mtp/extrapolation'
        and adds the extrapolation-grade fix. With kokkos, the pair_style takes the required 'chunksize'
        argument and the fix refers to the '/kk' pair_style.
        """
        pair_style = "mtp/extrapolation" if with_uncertainty else "mtp"
        pair_style_arguments = f"{self._mtp_file_path}"
        if kokkos:
            pair_style_arguments += f" chunksize {self._chunksize}"
        commands = [
            f"pair_style {pair_style} {pair_style_arguments}",
            "pair_coeff * *",
        ]
        if with_uncertainty:
            fix_pair_style = f"{pair_style}/kk" if kokkos else pair_style
            commands.append(f"fix mtp_grade all pair 1 {fix_pair_style} extrapolation 1")
        return commands

    def dump_fields(self, with_uncertainty: bool = False) -> List[str]:
        """Return the per-atom fields written to the main dump."""
        fields = super().dump_fields(with_uncertainty=with_uncertainty)
        if with_uncertainty:
            fields = fields + ["f_mtp_grade"]
        return fields

    def uncertainty_field(self) -> str:
        """Return the per-atom uncertainty (extrapolation grade) column name."""
        return "f_mtp_grade"
