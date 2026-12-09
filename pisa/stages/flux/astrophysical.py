"""
Stage to implement getting the contribution to fluxes from astrophysical neutrino sources
"""
import numpy as np

from pisa import FTYPE
from pisa.core.param import Param, ParamSet
from pisa.core.stage import Stage
from pisa.utils.profiler import profile

__all__ = ['astrophysical', 'composition_scale', 'spectral_index_scale', 'init_test']

PIVOT = FTYPE(100.0e3)  # GeV


class astrophysical(Stage):  # pylint: disable=invalid-name
    """
    Stage to add a power-law astrophysical neutrino flux to the weights.

    The flux of each neutrino type (flavour f, neutrino or antineutrino) is

        astro_norm * 0.787e-18 * (E / 100 TeV)**(-2.5 + astro_delta)
            * 3 * f_f * 2 * (astro_nu_frac or 1 - astro_nu_frac)
        [GeV^-1 cm^-2 s^-1 sr^-1],

    with flavour fractions at Earth f_e = astro_f_e, f_tau = astro_f_tau and
    f_mu = 1 - f_e - f_tau. The factors 3 and 2 make the defaults (1/3, 1/3,
    0.5) give 0.787e-18 per neutrino type, i.e. a 1:1:1 flavour ratio with
    equal neutrino and antineutrino fluxes; the all-flavour nu+nubar flux,
    6 * 0.787e-18 * astro_norm at 100 TeV, does not depend on the fractions.
    For the defaults the per-flavour neutrino+antineutrino normalisation at
    100 TeV is 2 * 0.787e-18 = 1.574e-18 GeV^-1 cm^-2 s^-1 sr^-1 for
    astro_norm = 1. The neutrino fraction is the same for all flavours. The
    flux is isotropic.

    Internally the flux is stored in GeV^-1 m^-2 s^-1 sr^-1 (0.787e-14 at
    100 TeV), the convention of the other PISA flux stages (e.g.
    `flux.daemon_flux`, `flux.honda_ip`), so that it combines with them and
    with effective areas in m^2.

    On apply, `initial_weights * astro_flux` is *added* to `weights`, so that
    every later stage (effective area, absorption, reconstruction) acts on the
    sum of atmospheric and astrophysical contributions. Place this stage after
    the stage that multiplies the atmospheric flux into the weights (e.g.
    `osc.prob3`) and before the effective-area stage. Earth oscillations of
    the astrophysical flux are neglected (they matter only near 100 GeV,
    where the astrophysical flux is ~1e-3 of the atmospheric one).

    If no earlier stage has changed the weights (`weights` equal to
    `initial_weights`, as the data stages leave them on every apply), there
    is no atmospheric flux in the pipeline and the weights are *replaced* by
    `initial_weights * astro_flux` instead.

    Caveat: the check tests "weights untouched", not "flux applied". In a
    pipeline without an atmospheric flux stage, put this stage before any
    other stage that changes the weights (e.g. `xsec.*`, `aeff.*`), or its
    term would be added to weights that carry no flux. A ValueError is raised
    if some containers have untouched weights and others not.

    Parameters
    ----------
    params : ParamSet
        Must have parameters::

            astro_delta : quantity (dimensionless)
                Shift of the spectral index; positive values harden the spectrum.
            astro_norm : quantity (dimensionless)
                Scale of the normalisation relative to 0.787e-18.
            astro_f_e : quantity (dimensionless)
                Electron-flavour fraction at Earth (1/3 for 1:1:1).
            astro_f_tau : quantity (dimensionless)
                Tau-flavour fraction at Earth (1/3 for 1:1:1). The muon
                fraction is 1 - astro_f_e - astro_f_tau; a ValueError is
                raised if it is negative or a fraction is outside [0, 1].
            astro_nu_frac : quantity (dimensionless)
                Neutrino share of the nu+nubar flux of each flavour
                (0.5 for equal fluxes).

    Notes
    -----

    Expected container keys are::

        "true_energy", "initial_weights", "weights", "flav", "nubar"

    In binned pipelines (`data.binned_grid`) `initial_weights` is the bin
    volume in GeV sr, so the added term is the flux integrated over the bin
    (evaluated at the bin centre).

    The containers need the aux data `flav` (0, 1, 2 for e, mu, tau) and
    `nubar` (+1, -1), set by `data.binned_grid` and `data.simple_data_loader`.
    """

    def __init__(self, **std_kwargs):
        self._central_gamma = FTYPE(-2.5)
        # Per neutrino type at the pivot: 0.787e-18 GeV^-1 cm^-2 s^-1 sr^-1,
        # converted to the PISA flux unit GeV^-1 m^-2 s^-1 sr^-1
        self._central_norm = FTYPE(0.787e-18 * 1e4)

        expected_params = (
            "astro_delta",
            "astro_norm",
            "astro_f_e",
            "astro_f_tau",
            "astro_nu_frac",
        )

        expected_container_keys = (
            'true_energy',
            'initial_weights',
            'weights',
            'flav',
            'nubar',
        )

        super().__init__(
            expected_params=expected_params,
            expected_container_keys=expected_container_keys,
            **std_kwargs,
        )

    def setup_function(self):
        """
        Compute the nominal flux at each entry
        """
        for container in self.data:
            true_energy = container["true_energy"]
            container["astro_flux_nominal"] = (
                self._central_norm * np.power(true_energy / PIVOT, self._central_gamma)
            ).astype(FTYPE)
            container["astro_flux"] = np.copy(container["astro_flux_nominal"])
            container.mark_changed("astro_flux_nominal")
            container.mark_changed("astro_flux")

    @profile
    def compute_function(self):
        """
        Apply the normalisation, the spectral-index shift, and the flavour
        and neutrino/antineutrino fractions
        """
        delta = self.params.astro_delta.value.m_as("dimensionless")
        norm = self.params.astro_norm.value.m_as("dimensionless")
        f_e = self.params.astro_f_e.value.m_as("dimensionless")
        f_tau = self.params.astro_f_tau.value.m_as("dimensionless")
        nu_frac = self.params.astro_nu_frac.value.m_as("dimensionless")

        for container in self.data:
            composition = composition_scale(
                container["flav"], container["nubar"], f_e, f_tau, nu_frac
            )
            spec_scale = spectral_index_scale(container["true_energy"], delta)
            container["astro_flux"] = (
                norm * composition * container["astro_flux_nominal"] * spec_scale
            ).astype(FTYPE)
            container.mark_changed("astro_flux")

    @profile
    def apply_function(self):
        # Untouched weights mean no atmospheric flux was applied: replace them
        untouched = []
        for container in self.data:
            untouched.append(np.array_equal(container["weights"], container["initial_weights"]))
        if any(untouched) and not all(untouched):
            names = [c.name for c, flag in zip(self.data, untouched) if flag]
            raise ValueError(
                'flux.astrophysical: weights are untouched in some containers '
                f'({names}) but not in others; cannot tell whether to add the '
                'astrophysical flux or replace the weights'
            )
        replace = all(untouched)

        for container in self.data:
            astro_term = container["initial_weights"] * container["astro_flux"]
            if replace:
                container["weights"] = astro_term
            else:
                container["weights"] = container["weights"] + astro_term
            container.mark_changed("weights")


def composition_scale(flav, nubar, f_e, f_tau, nu_frac):
    """
    Scale of the flux of one neutrino type relative to a 1:1:1 flavour ratio
    with equal neutrino and antineutrino fluxes.

    Parameters
    ----------
    flav : int
        Flavour code: 0, 1, 2 for e, mu, tau.
    nubar : int
        +1 for neutrinos, -1 for antineutrinos.
    f_e : float
        Electron-flavour fraction at Earth.
    f_tau : float
        Tau-flavour fraction at Earth. The muon fraction is 1 - f_e - f_tau.
    nu_frac : float
        Neutrino share of the nu+nubar flux of each flavour.

    Returns
    -------
    float
        3 * f_flav * 2 * (nu_frac or 1 - nu_frac); 1 for (1/3, 1/3, 0.5).
    """
    f_mu = 1. - f_e - f_tau
    fractions = {'e': f_e, 'mu': f_mu, 'tau': f_tau, 'nu': nu_frac}
    for one_name, one_frac in fractions.items():
        # A small tolerance for f_mu, which comes from a difference
        if one_frac < -1e-12 or one_frac > 1. + 1e-12:
            raise ValueError(
                f'flux.astrophysical: fraction {one_name} = {one_frac} is '
                f'outside [0, 1] (f_e = {f_e}, f_tau = {f_tau}, '
                f'nu_frac = {nu_frac})'
            )
    flav_fracs = [f_e, f_mu, f_tau]
    flav_frac = max(flav_fracs[int(flav)], 0.)

    if nubar > 0:
        type_frac = nu_frac
    else:
        type_frac = 1. - nu_frac

    return 3. * flav_frac * 2. * type_frac


def spectral_index_scale(true_energy, delta_index):
    """
    Calculate spectral index scale.
    Adjusts the weights for events in an energy dependent way according to a
    shift in spectral index, applied about a user-defined energy pivot.

    Parameters
    ----------
    true_energy : np.ndarray
        Neutrino energies, GeV.
    delta_index : float
        Shift of the spectral index.

    Returns
    -------
    np.ndarray
        (true_energy / PIVOT)**delta_index, same shape as `true_energy`.
    """
    return np.power(true_energy / PIVOT, delta_index)


def init_test(**param_kwargs):
    """Instantiation example"""
    param_set = ParamSet([
        Param(name="astro_norm", value=1.0, **param_kwargs),
        Param(name="astro_delta", value=0.0, **param_kwargs),
        Param(name="astro_f_e", value=1./3., **param_kwargs),
        Param(name="astro_f_tau", value=1./3., **param_kwargs),
        Param(name="astro_nu_frac", value=0.5, **param_kwargs),
    ])

    return astrophysical(params=param_set)
