import unittest
from aspectfl.core.base import JoinPoint, Pointcut

class TestPointcut(unittest.TestCase):

    def test_matches_with_wildcard(self):
        jp = JoinPoint(phase="training", event="before_training")
        pc = Pointcut(phase_pattern="*", event_pattern="*")
        self.assertTrue(pc.matches(jp))

    def test_matches_with_specific_patterns(self):
        jp = JoinPoint(phase="training", event="before_training")
        pc = Pointcut(phase_pattern="training", event_pattern="before_training")
        self.assertTrue(pc.matches(jp))

    def test_no_match_with_wrong_phase(self):
        jp = JoinPoint(phase="training", event="before_training")
        pc = Pointcut(phase_pattern="aggregation", event_pattern="before_training")
        self.assertFalse(pc.matches(jp))

if __name__ == '__main__':
    unittest.main()
