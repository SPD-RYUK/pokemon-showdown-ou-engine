import runpy
import unittest

audit = runpy.run_path("scripts/gen5-chronology.py")
check = audit["screen"]
start = audit["START"]

class Chronology(unittest.TestCase):
    def test_prior_alias_and_backfill(self):
        log = '|t:|' + str(start+10)
        self.assertEqual(check(log, start+30, start-10, False), 'earlierAlias')
        self.assertEqual(check('|t:|'+str(start-10), start+30, start+30, False), 'backfill')
        self.assertEqual(check(log, start+30, start+30, False), 'accepted')
        self.assertEqual(check(log, start+30, start+30, True), 'conflict')
        self.assertEqual(check('', start+30, start+30, False), 'missingClock')
        self.assertEqual(check(log, start+30, start+5, False), 'invalidClock')

unittest.main()
