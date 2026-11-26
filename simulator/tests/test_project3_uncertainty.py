"""Truth/onboard separation and common estimated-state input auditing."""
import unittest
from unittest.mock import patch

import numpy as np

from analysis.project3_uncertainty import frozen_input_check, serialize_input
from f9sim.guidance import GuidanceInput, GuidanceOutput
from f9sim.params import P
from f9sim.sim import Config, Simulation


class TestUncertainty(unittest.TestCase):
    def tearDown(self):
        P.reset_overrides()

    def test_gravity_error_is_hidden_from_filter_and_guidance_models(self):
        mu = float(P.record('environment.mu_earth')['value'])
        sim = Simulation('saocom1a', Config(align=False, flex=False, slosh=False,
                                           dispersions={'ledger':{'environment.mu_earth':mu*1.01}}))
        sim.align()
        self.assertIs(sim.fm.earth,sim.earth_fsw)
        self.assertIs(sim.nav.earth,sim.earth_fsw)
        self.assertIs(sim.body.earth,sim.earth)
        self.assertEqual(sim.earth.mu,mu*1.01)
        self.assertEqual(sim.earth_fsw.mu,mu)
        position=sim.x[:3]
        np.testing.assert_allclose(sim.earth.gravity(*position),
                                   np.array(sim.earth_fsw.gravity(*position))*1.01)

    def test_mass_estimate_uses_nominal_dry_mass_and_declared_propellant_error(self):
        dry=float(P.record('mass.dry_stage1')['value'])
        sim=Simulation('saocom1a',Config(align=False,flex=False,slosh=False,
                       dispersions={'ledger':{'mass.dry_stage1':dry*1.01},'mass_knowledge':.01}))
        sim.align()
        sim.body.eff.stacked=False
        sim.x[13]=18000.0
        state,propellant=sim._nav_state(sim.x)
        self.assertEqual(propellant,18180.0)
        gas=sim.body.gas_mass(sim.x)
        expected=sim.mm_fsw.m_dry+propellant+gas-sim.mm_fsw.m_gas_initial
        self.assertEqual(state['m'],expected)
        actual=sim.body.mass(sim.x[13],gas)
        self.assertAlmostEqual(state['m']-actual,180.0-(sim.mm.m_dry-sim.mm_fsw.m_dry))

    def test_both_backends_receive_identical_saved_filter_input(self):
        q=GuidanceInput(0,2000/51.5,35000,[100,-60,1000],[-1,2,-50],[0,0,0],
                        [0,0,-1.5],[0,0,-9.80665],0,1050000,np.radians(25),.02)
        snapshot=serialize_input(q)
        result=frozen_input_check(snapshot)
        self.assertEqual(result['pdg_status'],'valid')
        self.assertTrue(result['input_unchanged'])
        fake=GuidanceOutput(np.zeros(3),0,.02,'valid',0.001,{})
        with patch('analysis.project3_uncertainty.solve_zem_zev',return_value=fake) as analytical, \
                patch('analysis.project3_uncertainty.solve_pdg',return_value=fake) as optimized:
            frozen_input_check(snapshot)
        self.assertIs(analytical.call_args.args[0],optimized.call_args.args[0])
        self.assertEqual(serialize_input(analytical.call_args.args[0]),snapshot)
