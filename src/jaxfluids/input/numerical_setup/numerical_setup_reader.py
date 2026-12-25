from typing import Dict, Any
import warnings

from jaxfluids.input.setup_reader import SetupReader
from jaxfluids.data_types.numerical_setup import *
from jaxfluids.unit_handler import UnitHandler

from jaxfluids.input.numerical_setup import NUMERICAL_SETUP_KEYS
from jaxfluids.input.numerical_setup.read_conservatives import read_conservatives_setup
from jaxfluids.input.numerical_setup.read_active_physics import read_active_physics_setup
from jaxfluids.input.numerical_setup.read_levelset import read_levelset_setup
from jaxfluids.input.numerical_setup.read_diffuse_interface import read_diffuse_interface_setup
from jaxfluids.input.numerical_setup.read_cavitation import read_cavitation_setup
from jaxfluids.input.numerical_setup.read_active_forcings import read_active_forcings_setup
from jaxfluids.input.numerical_setup.read_output import read_output_setup
from jaxfluids.input.numerical_setup.read_precision import read_precision_setup
from jaxfluids.solvers.riemann_solvers import DICT_RIEMANN_SOLVER, DICT_SIGNAL_SPEEDS
from jaxfluids.stencils import DICT_SPATIAL_RECONSTRUCTION
from jaxfluids.time_integration import DICT_TIME_INTEGRATION

class NumericalSetupReader(SetupReader):

    def __init__(
            self,
            unit_handler: UnitHandler
            ) -> None:

        super(NumericalSetupReader, self).__init__(unit_handler)

    def initialize_numerical_setup(self, numerical_setup_dict: Dict) -> NumericalSetup:

        for key in numerical_setup_dict.keys():
            if key not in NUMERICAL_SETUP_KEYS:
                warning_str = (
                    "While reading the numerical setup file, the unknown key "
                    f"'{key}' was found. This key will be ignored."
                )
                warnings.warn(warning_str, RuntimeWarning)

        active_physics_setup = read_active_physics_setup(numerical_setup_dict)
        active_forcings_setup = read_active_forcings_setup(numerical_setup_dict)
        conservatives_setup = read_conservatives_setup(
            numerical_setup_dict,
            active_physics_setup,
            self.unit_handler,
        )
        levelset_setup = read_levelset_setup(
            numerical_setup_dict,
            self.unit_handler,
            conservatives_setup,
            active_physics_setup,
        )
        diffuse_interface_setup = read_diffuse_interface_setup(
            numerical_setup_dict,
            conservatives_setup,
            self.unit_handler,
        )
        cavitation_setup = read_cavitation_setup(numerical_setup_dict)
        output_setup = read_output_setup(numerical_setup_dict, conservatives_setup)
        precision_setup = read_precision_setup(numerical_setup_dict)

        numerical_setup = NumericalSetup(
            conservatives_setup,
            levelset_setup,
            diffuse_interface_setup,
            cavitation_setup,
            active_physics_setup,
            active_forcings_setup,
            output_setup,
            precision_setup)

        self.sanity_check(numerical_setup)

        return numerical_setup
    
    
    def sanity_check(self, numerical_setup: NumericalSetup) -> None:

        levelset_model = numerical_setup.levelset.model
        diffuse_interface_model = numerical_setup.diffuse_interface.model
        godunov = numerical_setup.conservatives.convective_fluxes.godunov
        molecular = numerical_setup.diffuse_interface.molecular_diffusion
        if molecular.is_active and diffuse_interface_model not in ("4EQM", "Thornber"):
            raise ValueError("molecular_diffusion requires diffuse_interface.model=4EQM or Thornber")
        if molecular.is_active and diffuse_interface_model == "4EQM":
            if numerical_setup.conservatives.time_integration.fixed_timestep:
                raise ValueError("4EQM molecular_diffusion requires adaptive CFL timesteps")
            if numerical_setup.active_physics.is_geometric_source:
                raise ValueError("4EQM molecular_diffusion requires Cartesian geometry")
        if diffuse_interface_model == "Thornber":
            diffuse = numerical_setup.diffuse_interface
            if (not godunov
                    or numerical_setup.conservatives.convective_fluxes.convective_solver.__name__ != "HighOrderGodunov"
                    or godunov.riemann_solver is not DICT_RIEMANN_SOLVER["HLLC"]
                    or godunov.reconstruction_variable != "PRIMITIVE" or godunov.split_reconstruction):
                raise ValueError("Thornber molecular_diffusion requires GODUNOV/HLLC, PRIMITIVE and an unsplit reconstruction stencil")
            if any((diffuse.thinc.is_thinc_reconstruction,
                    diffuse.interface_compression.is_interface_compression,
                    diffuse.diffusion_sharpening.is_diffusion_sharpening,
                    numerical_setup.active_physics.is_surface_tension,
                    numerical_setup.conservatives.positivity.is_volume_fraction_limiter,
                    godunov.cvisc > 0, godunov.is_double_flux)):
                raise ValueError("Thornber molecular_diffusion cannot combine with interface sharpening, surface tension, volume-fraction clipping, artificial viscosity or double flux")
            if numerical_setup.conservatives.time_integration.fixed_timestep:
                raise ValueError("Thornber molecular_diffusion requires adaptive CFL timesteps")
            if numerical_setup.active_physics.is_geometric_source:
                raise ValueError("Thornber molecular_diffusion currently supports Cartesian geometry only")
        if numerical_setup.conservatives.convective_fluxes.is_double_flux:
            self.check_double_flux(numerical_setup)

        if levelset_model:
            model_tuple = ("diffuse_interface", "cavitation")
            for model_str in model_tuple:
                model_setup = getattr(numerical_setup, model_str)
                assert_string = (
                    "Consistency error in numerical setup file. "
                    f"Levelset and {model_str:s} model can not be used "
                    "simultaneously."
                )
                assert not model_setup.model, assert_string

            is_interpolation_limiter = numerical_setup.conservatives.positivity.is_interpolation_limiter
            assert_string = (
                "Consistency error in numerical setup file. "
                f"Active levelset requires active interpolation limiter. "
                "In the numerical setup, set positivity/is_interpolation_limiter true."
            )
            assert is_interpolation_limiter, assert_string


        if diffuse_interface_model:
            model_tuple = (
                "levelset", "cavitation")
            for model_str in model_tuple:
                model_setup = getattr(numerical_setup, model_str)
                assert_string = (
                    "Consistency error in numerical setup file. "
                    f"Diffuse interface and {model_str:s} model can not be used "
                    "simultaneously."
                )
                assert not model_setup.model, assert_string
            
            if numerical_setup.conservatives.positivity.is_thinc_interpolation_limiter:
                assert_string = (
                    "Consistency error in numerical setup file. "
                    "THINC reconstruction limiter is active, but THINC is turned off."
                )
                assert numerical_setup.diffuse_interface.thinc.is_thinc_reconstruction, assert_string
            
            if numerical_setup.conservatives.positivity.is_acdi_flux_limiter:
                assert_string = (
                    "Consistency error in numerical setup file. "
                    "ACDI flux limiter is active, but ACDI flux is turned off."
                )
                assert numerical_setup.diffuse_interface.diffusion_sharpening.is_diffusion_sharpening, assert_string

    @staticmethod
    def check_double_flux(numerical_setup: NumericalSetup) -> None:
        conservatives = numerical_setup.conservatives
        diffuse = numerical_setup.diffuse_interface
        godunov = conservatives.convective_fluxes.godunov
        splitting = conservatives.convective_fluxes.flux_splitting
        flux_setup = godunov if godunov is not None else splitting
        option = "godunov.is_double_flux" if godunov is not None else "flux_splitting.is_double_flux"
        required = {
            "diffuse_interface.model=4EQM": diffuse.model == "4EQM",
            "reconstruction_stencil=WENO5-JS": (
                flux_setup.reconstruction_stencil is DICT_SPATIAL_RECONSTRUCTION["WENO5-JS"]),
            "time_integration.integrator=RK3": (
                conservatives.time_integration.integrator is DICT_TIME_INTEGRATION["RK3"]),
            "positivity.flux_limiter=NASA or omitted": (
                conservatives.positivity.flux_limiter in (None, False, "NASA")),
            "active_physics.is_convective_flux=true": numerical_setup.active_physics.is_convective_flux,
        }
        if godunov is not None:
            supported_speeds = tuple(DICT_SIGNAL_SPEEDS[name] for name in ("ARITHMETIC", "RUSANOV", "DAVIS", "EINFELDT"))
            lf_names = ("LAX-FRIEDRICHS", "LAX-FRIEDRICHS-AD", "LAX-FRIEDRICHS-SMOOTH")
            solver_names = ("HLLC", "HLL", "RUSANOV", "AUSMP", *lf_names)
            supported_solvers = tuple(DICT_RIEMANN_SOLVER[name] for name in solver_names)
            is_lax_friedrichs = godunov.riemann_solver in tuple(DICT_RIEMANN_SOLVER[name] for name in lf_names)
            required.update({
                f"reconstruction_variable=PRIMITIVE or CHAR-PRIMITIVE with {', '.join(lf_names)}": (
                    godunov.reconstruction_variable == "PRIMITIVE"
                    or (is_lax_friedrichs and godunov.reconstruction_variable == "CHAR-PRIMITIVE")),
                f"riemann_solver in {', '.join(solver_names)}": (
                    godunov.riemann_solver in supported_solvers),
                "signal_speed in ARITHMETIC, RUSANOV, DAVIS, EINFELDT": godunov.signal_speed in supported_speeds,
            })
        else:
            required["flux_splitting=GLF"] = splitting.flux_splitting == "GLF"
        for setting, matches in required.items():
            if not matches:
                raise ValueError(f"{option} requires {setting}")

        physics = numerical_setup.active_physics
        incompatible = {
            "diffuse_interface.molecular_diffusion": diffuse.molecular_diffusion.is_active,
            "positivity.is_volume_fraction_limiter": conservatives.positivity.is_volume_fraction_limiter,
            "diffuse_interface.thinc": diffuse.thinc.is_thinc_reconstruction,
            "diffuse_interface.diffusion_sharpening": diffuse.diffusion_sharpening.is_diffusion_sharpening,
            "diffuse_interface.interface_compression": diffuse.interface_compression.is_interface_compression,
            "active_physics.is_viscous_flux": physics.is_viscous_flux,
            "active_physics.is_heat_flux": physics.is_heat_flux,
            "active_physics.is_surface_tension": physics.is_surface_tension,
            "active_physics.is_volume_force": physics.is_volume_force,
            "active_physics.is_geometric_source": physics.is_geometric_source,
        }
        incompatible.update({f"active_forcings.{name}": enabled
                             for name, enabled in numerical_setup.active_forcings._asdict().items()})
        for setting, enabled in incompatible.items():
            if enabled:
                raise ValueError(f"{option} is incompatible with {setting}")
            
