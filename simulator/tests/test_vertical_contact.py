"""Known crossings and unresolved forecasts for the vertical-only comparison."""
from types import SimpleNamespace
import unittest

import numpy as np

from f9sim.vertical_contact import held_contact_forecasts, select_contact_command


class TestVerticalContact(unittest.TestCase):
    def predict(self, heights, rates, vz, gravity, level, commands):
        engine = SimpleNamespace(T_vac=10., A_e=0., tau_off=.15, tau_throttle=.2)
        return held_contact_forecasts(np.array(heights), np.array(rates), vz, gravity, 1.,
                                      1., 0., engine, level, np.array(commands), .02, 3.)

    def test_first_moving_pad_sets_time_but_velocity_is_scored_at_cg(self):
        t, sink = self.predict([2., 3.], [0., -2.], -1., 0., 0., [0.])
        self.assertAlmostEqual(t[0], 1.)
        self.assertAlmostEqual(sink[0], 1.)

    def test_no_crossing_and_zero_clearance_are_distinct(self):
        t, sink = self.predict([1.], [0.], -1., 0., 1., [1.])
        self.assertTrue(np.isnan(t[0]) and np.isnan(sink[0]))
        t, sink = self.predict([-.1], [0.], -1., 0., 1., [1.])
        self.assertEqual((t[0], sink[0]), (0., 1.))

    def test_shutdown_tail_delays_contact_and_reduces_sink(self):
        t, sink = self.predict([1.], [0.], -2., -10., .5, [0.])
        no_tail_time, no_tail_sink = self.predict([1.], [0.], -2., -10., 0., [0.])
        self.assertGreater(t[0], no_tail_time[0])
        self.assertLess(sink[0], no_tail_sink[0])

    def test_select_uses_power_while_shutdown_would_land_too_fast(self):
        commands = np.array([0., .6, .9])
        self.assertEqual(select_contact_command(commands, np.array([4., 2., 1.6]), 1.5), 2)
        self.assertEqual(select_contact_command(commands, np.array([4., np.nan, np.nan]), 1.5), 1)
        self.assertEqual(select_contact_command(commands, np.array([1.4, .4, np.nan]), 1.5), 0)
