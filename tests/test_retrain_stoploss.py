"""Pure unit test for the divergence stop-loss helper of step 10 (retrain).

No torch and no numpy: red.caldera.retrain normally imports red.agents.rl (torch) and
red.caldera.experience, so we stub both in sys.modules before importing the module and
test only the pure should_stop() function.
Run from the RED_AGENT folder:  python -B -m unittest tests.test_retrain_stoploss -v
"""
import sys
import types
import unittest

# Stub torch/numpy-pulling imports only if not already loaded, and restore sys.modules afterwards
# so other test modules in the same unittest process are never polluted.
_saved = {}
try:
    for _name, _attr in (('red.agents.rl', 'MultiHeadDDQNAgent'),
                         ('red.caldera.experience', 'CalderaExperienceRecorder')):
        if _name not in sys.modules:
            _saved[_name] = None
            _stub = types.ModuleType(_name)
            setattr(_stub, _attr, object)
            sys.modules[_name] = _stub
    from red.caldera.retrain import should_stop
finally:
    for _name in _saved:
        sys.modules.pop(_name, None)
    if _saved:
        sys.modules.pop('red.caldera.retrain', None)


class ShouldStopTest(unittest.TestCase):
    def test_normal_decreasing_is_false(self):
        losses = [1.0 - i * 0.01 for i in range(60)]  # steadily improving
        self.assertFalse(should_stop(losses))

    def test_wiggling_near_best_is_false(self):
        # noisy but staying close to the best; never > factor * best
        losses = [0.5, 0.45, 0.5, 0.42, 0.47, 0.4] + [0.41, 0.43, 0.4, 0.42] * 10
        self.assertFalse(should_stop(losses))

    def test_nan_is_true(self):
        self.assertTrue(should_stop([0.5, 0.4, 0.3, float('nan')]))

    def test_inf_is_true(self):
        self.assertTrue(should_stop([0.5, 0.4, 0.3, float('inf')]))

    def test_improve_then_inflated_plateau_is_true(self):
        # best 0.1 early, then stuck above 3 * best for well over `patience` steps
        losses = [1.0, 0.5, 0.1] + [0.6] * 30
        self.assertTrue(should_stop(losses))

    def test_too_short_is_false(self):
        # fewer than `patience` losses, all finite -> never stops
        self.assertFalse(should_stop([1.0, 5.0, 10.0]))

    def test_empty_is_false(self):
        self.assertFalse(should_stop([]))


if __name__ == '__main__':
    unittest.main()
