"""
Tests of pisa.analysis.binned_asimov on the toy binned pipeline (daemonflux +
prob3 + astrophysical flux + toy detector response).
"""

import os
import tempfile

import numpy as np

from pisa import ureg
from pisa.analysis.binned_asimov import (
    AsimovFitter, poisson_deviance, time_to_significance
)
from pisa.core.pipeline import Pipeline
from pisa.utils.binned_response import make_toy_response, write_response_file
from pisa.utils.log import Levels, logging, set_verbosity
from pisa_tests.test_binned_pipeline import (
    RECO_BINNING, TRUE_BINNING, make_atmospheric_config
)

__all__ = ['test_poisson_deviance', 'test_binned_asimov']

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


CHANNELS = ['nue_cc', 'numu_cc', 'nutau_cc', 'numubar_nc']

LIMITS = {'astro_norm': (0., 20.), 'astro_delta': (-1., 1.), 'aeff_scale': (0.5, 1.5)}


def test_poisson_deviance(verbosity=Levels.WARN):
    """The deviance is 0 at data = model and matches the formula elsewhere."""
    set_verbosity(verbosity)
    data = np.array([0., 3., 10.])
    assert poisson_deviance(data, data + 0.) < 1e-12
    model = np.array([0.5, 2., 12.])
    by_hand = 2. * (0.5 + (2. - 3. + 3. * np.log(3. / 2.)) + (12. - 10. + 10. * np.log(10. / 12.)))
    assert abs(poisson_deviance(data, model) - by_hand) < 1e-12
    logging.info('<< PASS : test_poisson_deviance >>')


def make_fitter(tmpdir):
    """
    Asimov fitter on the toy pipeline, with a 10% Gaussian prior on aeff_scale.

    Parameters
    ----------
    tmpdir : str
        Directory for the toy response file.

    Returns
    -------
    AsimovFitter
    """
    response_file = os.path.join(tmpdir, 'toy_response.json')
    aeff, response = make_toy_response(TRUE_BINNING, RECO_BINNING, CHANNELS)
    write_response_file(response_file, TRUE_BINNING, RECO_BINNING, aeff, response,
                        description='asimov test')
    pipeline = Pipeline(make_atmospheric_config(response_file, CHANNELS))
    # pylint: disable=import-outside-toplevel
    from pisa.core.prior import Prior
    pipeline.params['aeff_scale'].prior = Prior(kind='gaussian', mean=1.0 * ureg.dimensionless,
                                                stddev=0.1 * ureg.dimensionless)
    return AsimovFitter(pipeline)


def test_binned_asimov(verbosity=Levels.WARN):
    """
    Fit, profile, discovery significance, livetime scaling and upper limit.

    Checks: (1) a fit started away from the truth finds it again on Asimov
    data; (2) the profile of astro_norm has its minimum at the truth and is
    lower than the fixed-nuisance scan; (3) without priors, Z grows as
    sqrt(livetime) exactly; with a prior it grows more slowly; (4) the time
    to 5 sigma from the interpolation agrees with the sqrt scaling; (5) the
    median upper limit with no signal sits where the profile crosses 1.64.
    """
    set_verbosity(verbosity)
    truth = {'astro_norm': 1.0, 'astro_delta': 0.0}

    with tempfile.TemporaryDirectory() as tmpdir:
        fitter = make_fitter(tmpdir)

        # (1) Fit from a shifted start
        data = fitter.expected_counts(truth)
        logging.info('toy Asimov data: %.1f events, astro %.1f', data.sum(),
                     data.sum() - fitter.expected_counts({'astro_norm': 0.}).sum())
        best = fitter.fit(data, ['astro_norm', 'astro_delta', 'aeff_scale'],
                          start={'astro_norm': 1.6, 'astro_delta': 0.2, 'aeff_scale': 0.9},
                          limits=LIMITS)
        assert best['valid']
        assert abs(best['values']['astro_norm'] - 1.0) < 2e-3, best
        assert abs(best['values']['astro_delta']) < 2e-3, best
        assert abs(best['values']['aeff_scale'] - 1.0) < 2e-3, best
        assert best['metric'] < 1e-5, best
        logging.info('fit: %s in %d calls', best['values'], best['n_calls'])

        # (2) Profile vs fixed scan of astro_norm
        norms = np.linspace(0.6, 1.4, 9)
        prof = fitter.profile_scan(data, {'astro_norm': norms},
                                   ['astro_delta', 'aeff_scale'], limits=LIMITS)
        fixed = fitter.profile_scan(data, {'astro_norm': norms}, [], limits=LIMITS)
        assert int(np.argmin(prof['metric'])) == 4
        assert prof['metric'][4] < 1e-5
        assert np.all(prof['metric'] <= fixed['metric'] + 1e-6)
        assert prof['metric'][0] < fixed['metric'][0]
        logging.info('delta at norm 0.6: profiled %.3f, fixed %.3f',
                     prof['metric'][0], fixed['metric'][0])

        # (3) Livetime scaling, without priors (nuisance aeff_scale fixed) and with
        livetimes = [0.25, 1.] * ureg.year
        no_prior = fitter.significance_vs_livetime(truth, {'astro_norm': 0.},
                                                   ['astro_delta'], livetimes, limits=LIMITS)
        ratio = no_prior['z'][1] / no_prior['z'][0]
        assert abs(ratio - 2.) < 1e-3, no_prior
        with_prior = fitter.significance_vs_livetime(truth, {'astro_norm': 0.},
                                                     ['astro_delta', 'aeff_scale'],
                                                     livetimes, limits=LIMITS)
        assert np.all(with_prior['z'] <= no_prior['z'] + 1e-6)
        assert with_prior['z'][1] / with_prior['z'][0] < ratio
        logging.info('Z at 0.25 and 1 yr: no prior %s, with aeff prior %s',
                     no_prior['z'], with_prior['z'])

        # (4) Time to 5 sigma vs sqrt scaling
        livetime_yr = no_prior['livetime'] / (1. * ureg.year).m_as('s')
        t5 = time_to_significance(livetime_yr, no_prior['z'], target=5.)
        expected_t5 = livetime_yr[0] * (5. / no_prior['z'][0])**2
        assert livetime_yr[0] <= expected_t5 <= livetime_yr[1], expected_t5
        assert abs(t5 - expected_t5) < 1e-4 * expected_t5, (t5, expected_t5)
        logging.info('time to 5 sigma: %.3g yr (sqrt scaling %.3g yr)', t5, expected_t5)

        # (5) Upper limit without signal, against a fine check of the scan
        limit = fitter.upper_limit({'astro_norm': 0.}, 'astro_norm',
                                   np.linspace(0., 1., 21), ['astro_delta'], limits=LIMITS)
        assert np.isfinite(limit['limit'])
        check = fitter.profile_scan(fitter.expected_counts({'astro_norm': 0.}),
                                    {'astro_norm': [limit['limit']]}, ['astro_delta'],
                                    limits=LIMITS)
        assert abs(check['metric'][0] - 1.64) < 0.05, check['metric']
        logging.info('90%% upper limit on astro_norm (no signal, 1 yr): %.3f', limit['limit'])

    logging.info('<< PASS : test_binned_asimov >>')


if __name__ == '__main__':
    test_poisson_deviance(verbosity=Levels.INFO)
    test_binned_asimov(verbosity=Levels.INFO)
