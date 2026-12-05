"""Ce qui se teste sans carte graphique dans worker.py : rejeu du dépôt, suivi, réponses vides."""
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import worker as w  # noqa: E402


class FauxCurl:
    """Rejoue une suite de réponses (code HTTP ou None = coupure réseau) ; le temps avance à chaque essai."""

    def __init__(self, reponses, duree_essai=10):
        self.reponses = list(reponses)
        self.appels = []
        self.t = 0.0
        self.duree_essai = duree_essai

    def run(self, cmd, **_):
        self.appels.append(cmd)
        self.t += self.duree_essai
        r = self.reponses.pop(0)
        if r is None:
            return subprocess.CompletedProcess(cmd, 28, stdout="000", stderr="Operation timed out")
        return subprocess.CompletedProcess(cmd, 0, stdout=str(r), stderr="")

    def dormir(self, s):
        self.t += s

    def horloge(self):
        return self.t


def deposer(faux):
    return w.deposer("/tmp/v.mp4", "https://s3/presigne", executer=faux.run, dormir=faux.dormir, horloge=faux.horloge)


class Depot(unittest.TestCase):
    def test_reussi_du_premier_coup(self):
        f = FauxCurl([200])
        deposer(f)
        self.assertEqual(len(f.appels), 1)
        cmd = f.appels[0]
        self.assertEqual(cmd[cmd.index("-X") + 1], "PUT")
        self.assertIn("Content-Type: video/mp4", cmd)

    def test_rejoue_sur_reseau_408_429_5xx(self):
        f = FauxCurl([None, 503, 429, 200])
        deposer(f)
        self.assertEqual(len(f.appels), 4)

    def test_jamais_sur_un_refus_net(self):
        for code in (400, 403, 404, 413):
            f = FauxCurl([code, 200])
            with self.assertRaises(RuntimeError):
                deposer(f)
            self.assertEqual(len(f.appels), 1, code)

    def test_quatre_essais_au_plus(self):
        f = FauxCurl([500, 500, 500, 500, 200])
        with self.assertRaises(RuntimeError):
            deposer(f)
        self.assertEqual(len(f.appels), 4)

    def test_960_secondes_au_plus(self):
        f = FauxCurl([None] * 10, duree_essai=180)  # chaque essai consomme tout son délai
        with self.assertRaises(RuntimeError):
            deposer(f)
        self.assertLessEqual(f.t, 960)
        for cmd in f.appels:
            self.assertLessEqual(int(cmd[cmd.index("--max-time") + 1]), 180)

    def test_rejouable(self):
        self.assertTrue(w.rejouable(None, 7))
        self.assertTrue(w.rejouable(408, 0))
        self.assertTrue(w.rejouable(429, 0))
        self.assertTrue(w.rejouable(502, 0))
        self.assertFalse(w.rejouable(403, 0))
        self.assertFalse(w.rejouable(404, 0))


class SuiviEtReponses(unittest.TestCase):
    def test_suivi(self):
        t = [0.0]
        s = w.Suivi(horloge=lambda: t[0])
        for i in range(60):
            s.ligne(f"ligne {i}\n")
        s.ligne("gen PROGRESSION images=144/1017\n")
        t[0] = 120
        e = s.etat()
        self.assertEqual((e["framesDone"], e["framesTotal"], e["framesPerMinute"]), (144, 1017, 72.0))
        self.assertEqual(len(e["logTail"].splitlines()), 50)
        self.assertTrue(e["logTail"].endswith("gen PROGRESSION images=144/1017"))

    def test_reponse_vide(self):
        for t in ("", "  ", "{}", "null"):
            self.assertTrue(w.reponse_vide(t))
        self.assertFalse(w.reponse_vide('{"jobId": "1"}'))

    def test_aucun_secret_transmis_au_sous_processus(self):
        os.environ.update({"WORKER_SECRET": "s", "AWS_ACCESS_KEY_ID": "a", "RUNPOD_API_KEY": "r"})
        try:
            env = w.env_sous_processus()
            for v in ("WORKER_SECRET", "AWS_ACCESS_KEY_ID", "RUNPOD_API_KEY"):
                self.assertNotIn(v, env)
        finally:
            for v in ("WORKER_SECRET", "AWS_ACCESS_KEY_ID", "RUNPOD_API_KEY"):
                os.environ.pop(v, None)


if __name__ == "__main__":
    unittest.main()
