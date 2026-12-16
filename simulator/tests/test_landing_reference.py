"""Frozen reference timing and landing command integration."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import numpy as np

from f9sim.flight import LANDING, TOUCHDOWN
from f9sim.frames import quat_to_dcm
from f9sim.landing_reference import LandingReference
from f9sim.sim import Config, Simulation


REFERENCE = Path(__file__).resolve().parents[1] / "data/project4/saocom1a_pdg_seed0.json"


class TestLandingReference(unittest.TestCase):
    def test_held_commands_and_cutoff(self):
        reference = LandingReference.load(REFERENCE)
        for tick, time in enumerate(reference.elapsed_s):
            axis, throttle, engines = reference.sample(time - min(time, 1e-11))
            np.testing.assert_array_equal(axis, reference.axis_eci[tick])
            self.assertEqual((throttle, engines), (reference.throttle[tick], reference.engines[tick]))
        self.assertEqual(reference.sample(reference.cutoff_s - 0.01)[2], "one")
        self.assertEqual(reference.sample(reference.cutoff_s)[1:], (0.0, "none"))
        self.assertEqual(reference.sample(reference.elapsed_s[-1] + 1.0)[1:], (0.0, "none"))

    def test_changed_saved_command_fails_payload_verification(self):
        record = json.loads(REFERENCE.read_text(encoding="utf-8"))
        record["commands"]["throttle"][0] = 0.5
        with TemporaryDirectory() as directory:
            changed = Path(directory) / "reference.json"
            changed.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "payload hash"):
                LandingReference.load(changed)

    def test_landing_projects_live_roll_onto_the_recorded_axis(self):
        sim = Simulation("saocom1a", Config(guidance="frozen", landing_reference=REFERENCE,
                                          align=False, perfect_nav=True))
        start = 430.0
        sim.fm._switch(start, LANDING)
        nav, _ = sim._nav_state(sim.x)
        time = start + 0.025
        with patch.object(sim.fm, "_landing", side_effect=AssertionError("online guidance ran")):
            command = sim.fm.update(time, nav, nav["m"], True)
        axis, throttle, engines = sim.fm.landing_reference.sample(time - start)
        attitude = quat_to_dcm(command.q_cmd)
        roll = quat_to_dcm(nav["q"])[:, 1]
        roll -= (roll @ axis) * axis
        np.testing.assert_allclose(attitude[:, 0], axis, atol=1e-12)
        np.testing.assert_allclose(attitude[:, 1], roll / np.linalg.norm(roll), atol=1e-12)
        self.assertEqual((command.throttle, command.engines), (throttle, engines))

    def test_contact_cuts_off_a_still_powered_reference(self):
        sim = Simulation("saocom1a", Config(guidance="frozen", landing_reference=REFERENCE,
                                          align=False, perfect_nav=True, slosh=False, flex=False, t_max=0.005))
        sim.fm._switch(0.0, LANDING)
        sim.legs.deployed = True
        touching = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), True, 0.0)
        with patch.object(sim, "_contact", return_value=touching), \
                patch.object(sim.cluster, "command", wraps=sim.cluster.command) as engine_command:
            result = sim.run()
        throttle = sim.fm.landing_reference.sample(0.0)[1]
        self.assertEqual(engine_command.call_args_list, [call("one", throttle, 0.0), call("none", 0.0, 0.0)])
        self.assertEqual(result.contact_t, 0.0)
        self.assertEqual(sim.fm.mode, TOUCHDOWN)
