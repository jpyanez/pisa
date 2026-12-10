"""
Asimov fits on the reco maps of a binned (distribution-mode) pipeline.

The likelihood is Poisson over the reco bins, written as the deviance
(-2 ln of the likelihood ratio to the saturated model), plus the Gaussian
prior penalties of the free parameters. Significances use Wilks' theorem.

Typical use::

    fitter = AsimovFitter(Pipeline(cfg))
    truth = {'astro_norm': 1.0, 'astro_delta': 0.0}
    data = fitter.expected_counts(truth)
    best = fitter.fit(data, free_params=['astro_norm', 'astro_delta'])
    z_disc = fitter.discovery_significance(truth, {'astro_norm': 0.0},
                                           free_params=['astro_delta'])

Parameter values are passed as plain floats in the units the parameter has
in the pipeline (or as pint quantities, which are converted).
"""

from copy import deepcopy

import numpy as np
from iminuit import Minuit

__all__ = ['poisson_deviance', 'AsimovFitter', 'time_to_significance']

__author__ = 'J. P. Yanez'

__license__ = '''Copyright (c) 2014-2026, The IceCube Collaboration
 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at
   http://www.apache.org/licenses/LICENSE-2.0
 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.'''


def poisson_deviance(data, expected, min_expected=1e-30):
    """
    Poisson deviance, -2 ln [L(expected) / L(saturated)], summed over bins.

    Parameters
    ----------
    data : np.ndarray
        Observed (or Asimov) counts per bin.
    expected : np.ndarray
        Model expectation, same shape as `data`.
    min_expected : float
        Floor on the expectation, so that empty model bins give a large but
        finite value instead of a division by zero.

    Returns
    -------
    float
        2 * sum(mu - d + d ln(d / mu)); bins with d = 0 contribute 2 mu.
    """
    data = np.asarray(data, dtype=float)
    mu = np.maximum(np.asarray(expected, dtype=float), min_expected)
    terms = mu - data
    filled = data > 0
    terms[filled] += data[filled] * np.log(data[filled] / mu[filled])
    return 2. * np.sum(terms)


class AsimovFitter():
    """
    Fits, profile scans and significances on the summed reco maps of a pipeline.

    Every public method starts from the nominal parameter values, i.e. those
    the pipeline had when the fitter was made, and then applies the values it
    is given. Calls therefore do not depend on each other.

    Parameters
    ----------
    pipeline : pisa.core.pipeline.Pipeline
        Binned pipeline whose outputs are reco maps.
    output_names : list of str or None
        Output maps to sum (default: all of them).
    """

    def __init__(self, pipeline, output_names=None):
        self.pipeline = pipeline
        self.output_names = output_names
        # daemon_chi2 and daemon_params_len are written by the daemon_flux stage
        # itself, so they are not part of the parameter state we reset
        self.nominal = {}
        for one_param in pipeline.params:
            if one_param.name in ['daemon_chi2', 'daemon_params_len']:
                continue
            self.nominal[one_param.name] = deepcopy(one_param.value)
        self.n_calls = 0

    # ------------------------------------------------------------------
    # Parameter handling
    # ------------------------------------------------------------------
    def _magnitude(self, name, value):
        """Value of parameter `name` as a float in its pipeline units."""
        units = self.nominal[name].units
        if hasattr(value, 'units'):
            return value.m_as(units)
        return float(value)

    def reset(self):
        """Put every parameter back to its nominal value."""
        for name, value in self.nominal.items():
            self.pipeline.params[name].value = deepcopy(value)

    def set_values(self, values):
        """
        Set parameter values (on top of whatever is set now).

        Parameters
        ----------
        values : dict
            {param name: float in the param's units, or pint quantity}.
        """
        for name, value in values.items():
            if name not in self.nominal:
                raise KeyError(f'No parameter "{name}" in the pipeline')
            units = self.nominal[name].units
            self.pipeline.params[name].value = self._magnitude(name, value) * units

    def expected_counts(self, values=None):
        """
        Expected counts summed over the output maps.

        Parameters
        ----------
        values : dict or None
            Parameter values to apply on top of the nominal ones.

        Returns
        -------
        np.ndarray
            Counts on the output (reco) binning.
        """
        self.reset()
        if values is not None:
            self.set_values(values)
        return self._current_counts()

    def _current_counts(self):
        """Summed output counts at the parameter values set now."""
        maps = self.pipeline.get_outputs()
        self.n_calls += 1
        names = self.output_names
        if names is None:
            names = maps.names
        total = 0.
        for one_name in names:
            total = total + maps[one_name].nominal_values
        return total

    def _prior_penalty(self, names):
        """
        Sum of the chi2-like prior penalties (-2 ln prior) of `names`.

        The daemonflux parameters have no priors of their own: their
        correlated penalty is the `daemon_chi2` value that the daemon_flux
        stage computes from its covariance matrix. It is added once if any
        daemonflux parameter is free. Call after the pipeline has been
        evaluated at the current values.
        """
        penalty = 0.
        has_daemon = False
        for name in names:
            if name.startswith('daemon_'):
                has_daemon = True
                continue
            penalty += self.pipeline.params[name].prior_penalty(metric='chi2')
        if has_daemon:
            penalty += self.pipeline.params['daemon_chi2'].value.m_as('dimensionless')
        return penalty

    # ------------------------------------------------------------------
    # Fits
    # ------------------------------------------------------------------
    def fit(self, data, free_params, fixed_values=None, start=None, limits=None,
            steps=None):
        """
        Minimise the deviance plus priors over `free_params`.

        Parameters
        ----------
        data : np.ndarray
            Counts on the output binning.
        free_params : list of str
            Parameters to fit. All others stay at nominal or `fixed_values`.
        fixed_values : dict or None
            Values for parameters held fixed away from nominal.
        start : dict or None
            Starting values (default: nominal or `fixed_values`).
        limits : dict or None
            {name: (low, high)} in the param's units. Without an entry, the
            param's `range` is used if it has one; otherwise unbounded.
        steps : dict or None
            {name: initial step}; default is 10% of the value, or 0.1 if zero.

        Returns
        -------
        dict
            'values' (best fit, dict), 'deviance' (data part), 'prior'
            (prior penalty), 'metric' (their sum), 'valid' (Minuit's flag),
            'n_calls' (pipeline evaluations).
        """
        self.reset()
        if fixed_values is not None:
            self.set_values(fixed_values)

        # No free parameters: just evaluate
        if len(free_params) == 0:
            deviance = poisson_deviance(data, self._current_counts())
            return {'values': {}, 'deviance': deviance, 'prior': 0., 'metric': deviance,
                    'valid': True, 'n_calls': 1}

        # Starting point
        x0 = []
        for name in free_params:
            value = self.pipeline.params[name].value.m
            if start is not None and name in start:
                value = self._magnitude(name, start[name])
            x0.append(value)

        def metric(x):
            for name, value in zip(free_params, x):
                self.pipeline.params[name].value = value * self.nominal[name].units
            return (poisson_deviance(data, self._current_counts())
                    + self._prior_penalty(free_params))

        calls_before = self.n_calls
        minuit = Minuit(metric, x0, name=free_params)
        minuit.errordef = Minuit.LEAST_SQUARES   # metric is -2 ln L
        for name, value in zip(free_params, x0):
            if steps is not None and name in steps:
                minuit.errors[name] = steps[name]
            else:
                minuit.errors[name] = 0.1 * abs(value) if value != 0 else 0.1
            if limits is not None and name in limits:
                minuit.limits[name] = limits[name]
            elif self.pipeline.params[name].range is not None:
                low, high = self.pipeline.params[name].range
                minuit.limits[name] = (self._magnitude(name, low),
                                       self._magnitude(name, high))
        minuit.migrad()

        # Evaluate once more at the minimum, so the pipeline is left there
        best = {}
        for name in free_params:
            best[name] = float(minuit.values[name])
        self.set_values(best)
        deviance = poisson_deviance(data, self._current_counts())
        prior = self._prior_penalty(free_params)
        return {'values': best, 'deviance': deviance, 'prior': prior,
                'metric': deviance + prior, 'valid': bool(minuit.valid),
                'n_calls': self.n_calls - calls_before}

    def profile_scan(self, data, scan_values, free_params, fixed_values=None,
                     limits=None):
        """
        Profile the metric on a grid of one or two parameters.

        Parameters
        ----------
        data : np.ndarray
            Counts on the output binning.
        scan_values : dict
            {name: 1D array of values}, one or two entries. A grid is made
            from all combinations, first entry along axis 0.
        free_params : list of str
            Nuisance parameters fitted at each grid point (must not include
            the scanned ones).
        fixed_values : dict or None
            Other parameters held away from nominal.
        limits : dict or None
            Passed to `fit`.

        Returns
        -------
        dict
            'names', 'values' (list of the 1D arrays), 'metric' (array with
            one axis per scanned parameter), 'delta' (metric minus its
            minimum on the grid), 'nuisance' ({name: array}), 'valid'.
        """
        names = list(scan_values.keys())
        axes = []
        for name in names:
            axes.append(np.asarray(scan_values[name], dtype=float))
            if name in free_params:
                raise ValueError(f'"{name}" is scanned and cannot also be free')
        shape = []
        for one_axis in axes:
            shape.append(one_axis.size)
        shape = tuple(shape)

        metric = np.zeros(shape)
        valid = np.zeros(shape, dtype=bool)
        nuisance = {}
        for name in free_params:
            nuisance[name] = np.zeros(shape)

        # Walk the grid; each point starts from the previous best nuisance values
        start = None
        for index in np.ndindex(*shape):
            point = {}
            if fixed_values is not None:
                point.update(fixed_values)
            for iaxis, name in enumerate(names):
                point[name] = axes[iaxis][index[iaxis]]
            result = self.fit(data, free_params, fixed_values=point, start=start,
                              limits=limits)
            metric[index] = result['metric']
            valid[index] = result['valid']
            for name in free_params:
                nuisance[name][index] = result['values'][name]
            start = result['values']

        return {'names': names, 'values': axes, 'metric': metric,
                'delta': metric - metric.min(), 'nuisance': nuisance, 'valid': valid}

    # ------------------------------------------------------------------
    # Significances
    # ------------------------------------------------------------------
    def discovery_significance(self, true_values, null_values, free_params,
                               limits=None):
        """
        Median significance with which the null hypothesis is rejected (Asimov).

        The Asimov data are made at `true_values`. The test statistic is the
        metric of the best fit with `null_values` held fixed minus that of the
        best fit with them free (which is 0 for Asimov data, up to fit
        precision, and is computed rather than assumed). Wilks' theorem with
        one constrained parameter gives Z = sqrt(q0).

        Parameters
        ----------
        true_values : dict
            Injected parameter values (on top of nominal).
        null_values : dict
            Values that define the null, e.g. {'astro_norm': 0.0}.
        free_params : list of str
            Nuisance parameters, free in both fits. Must not include the
            parameters in `null_values`.
        limits : dict or None
            Passed to `fit`.

        Returns
        -------
        dict
            'z' (significance in sigma), 'q0', 'null_fit', 'alt_fit'.
        """
        for name in null_values:
            if name in free_params:
                raise ValueError(f'"{name}" defines the null and cannot be free')
        data = self.expected_counts(true_values)

        # Alternative: the null parameters are also free, starting at the truth
        alt_free = list(free_params) + list(null_values.keys())
        alt_fit = self.fit(data, alt_free, fixed_values=true_values, start=true_values,
                           limits=limits)

        # Null: those parameters fixed; other injected values are kept as the start
        fixed = dict(true_values)
        fixed.update(null_values)
        null_fit = self.fit(data, free_params, fixed_values=fixed, limits=limits)

        q0 = max(null_fit['metric'] - alt_fit['metric'], 0.)
        return {'z': np.sqrt(q0), 'q0': q0, 'null_fit': null_fit, 'alt_fit': alt_fit}

    def significance_vs_livetime(self, true_values, null_values, free_params,
                                 livetimes, livetime_name='livetime', limits=None):
        """
        Discovery significance for each livetime.

        With no priors the Asimov significance grows exactly as
        sqrt(livetime); priors on the nuisance parameters break this, which
        is why each livetime is computed.

        Parameters
        ----------
        true_values, null_values, free_params, limits
            As in `discovery_significance`.
        livetimes : list
            Livetimes, as floats in the livetime param's units or as pint
            quantities.
        livetime_name : str
            Name of the livetime parameter.

        Returns
        -------
        dict
            'livetime' (array, param units), 'z' (array), 'q0' (array).
        """
        livetime_values = []
        z_values = []
        q0_values = []
        for one_livetime in livetimes:
            truth = dict(true_values)
            truth[livetime_name] = one_livetime
            result = self.discovery_significance(truth, null_values, free_params,
                                                 limits=limits)
            livetime_values.append(self._magnitude(livetime_name, one_livetime))
            z_values.append(result['z'])
            q0_values.append(result['q0'])
            print('livetime', livetime_values[-1], ': Z =', round(result['z'], 3))
        return {'livetime': np.array(livetime_values), 'z': np.array(z_values),
                'q0': np.array(q0_values)}

    def upper_limit(self, true_values, scan_name, scan_values, free_params,
                    delta_threshold=1.64, limits=None):
        """
        Median upper limit on one parameter (Asimov, profile likelihood).

        Asimov data are made at `true_values` (typically with no signal); the
        limit is where the profiled delta-metric rises above
        `delta_threshold`, interpolated linearly on the scan.

        Parameters
        ----------
        true_values : dict
            Injected values.
        scan_name : str
            Parameter to limit (e.g. 'astro_norm').
        scan_values : np.ndarray
            Increasing grid of values to scan, starting at or below the truth.
        free_params : list of str
            Nuisance parameters.
        delta_threshold : float
            Delta(-2 ln L) of the limit: 1.64 for a one-sided 90% CL limit
            (1.28 sigma squared), 2.71 for the two-sided 90% interval.
        limits : dict or None
            Passed to `fit`.

        Returns
        -------
        dict
            'limit' (float, nan if the scan never crosses), 'scan' (output of
            `profile_scan`).
        """
        data = self.expected_counts(true_values)
        scan = self.profile_scan(data, {scan_name: scan_values}, free_params,
                                 fixed_values=true_values, limits=limits)
        delta = scan['delta']
        values = scan['values'][0]
        ibest = int(np.argmin(delta))
        limit = np.nan
        for ivalue in range(ibest, values.size - 1):
            if delta[ivalue] <= delta_threshold < delta[ivalue + 1]:
                frac = (delta_threshold - delta[ivalue]) / (delta[ivalue + 1] - delta[ivalue])
                limit = values[ivalue] + frac * (values[ivalue + 1] - values[ivalue])
                break
        return {'limit': limit, 'scan': scan}


def time_to_significance(livetime, z, target=5.):
    """
    Livetime at which the significance reaches `target`.

    Interpolates z**2 linearly in livetime between the two points that
    bracket the target (z**2 is close to linear in livetime for Asimov data).

    Parameters
    ----------
    livetime : np.ndarray
        Increasing livetimes (any units; the result has the same).
    z : np.ndarray
        Significance at each livetime [sigma].
    target : float
        Significance to reach [sigma].

    Returns
    -------
    float
        Livetime, or nan if the target is not bracketed.
    """
    q_target = target**2
    q = np.asarray(z, dtype=float)**2
    for ipoint in range(len(livetime) - 1):
        if q[ipoint] <= q_target <= q[ipoint + 1]:
            frac = (q_target - q[ipoint]) / (q[ipoint + 1] - q[ipoint])
            return livetime[ipoint] + frac * (livetime[ipoint + 1] - livetime[ipoint])
    return np.nan
