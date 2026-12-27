from typing import Dict

from jaxfluids.stencils.spatial_reconstruction import SpatialReconstruction

from jaxfluids.stencils.reconstruction.shock_capturing.muscl.muscl3 import (
    KOREN, MC, MINMOD, SUPERBEE, VANALBADA, VANLEER, SmoothVanAlbada
)
from jaxfluids.stencils.reconstruction.shock_capturing.muscl.muscl3_adap import (
    KORENADAP, MCADAP, MINMODADAP, SUPERBEEADAP, VANALBADAADAP, VANLEERADAP
)

from jaxfluids.stencils.reconstruction.shock_capturing.muscl.muscl5 import MUSCL5, MUSCL5AD, SmoothMUSCL5
from jaxfluids.stencils.reconstruction.shock_capturing.muscl.minmod_ad import MINMODAD
from jaxfluids.stencils.reconstruction.shock_capturing.muscl.minmod_ad_adap import MINMODADADAP

MUSCL_DICT: Dict[str, SpatialReconstruction] = {
    "MUSCL5":           MUSCL5,
    "MUSCL5-AD":        MUSCL5AD,
    "MUSCL5-SMOOTH":    SmoothMUSCL5,
    "KOREN":            KOREN,
    "MC":               MC,
    "MINMOD":           MINMOD,
    "SUPERBEE":         SUPERBEE,
    "VANALBADA":        VANALBADA,
    "VANALBADA-SMOOTH": SmoothVanAlbada,
    "VANLEER":          VANLEER,
    "KOREN-ADAP":       KORENADAP,
    "MC-ADAP":          MCADAP,
    "MINMOD-ADAP":      MINMODADAP,
    "SUPERBEE-ADAP":    SUPERBEEADAP,
    "VANALBADA-ADAP":   VANALBADAADAP,
    "VANLEER-ADAP":     VANLEERADAP,
    "MINMOD-AD":        MINMODAD,
    "MINMOD-AD-ADAP":   MINMODADADAP
}
