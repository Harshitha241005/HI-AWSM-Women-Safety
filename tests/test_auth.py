import unittest

from tests import helpers as H


class TestAuth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = H.get_env()
        cls.app = cls.env["app"]

    def test_register_login_logout(self):
        c = self.app.test_client(); tok = H.csrf(c)
        r = c.post("/register", data={"csrf_token": tok, "full_name": "Asha K", "username": "asha", "email": "asha@example.com", "password": "Secret123", "confirm_password": "Secret123"})
        self.assertEqual(r.status_code, 302)
        r = c.post("/login", data={"csrf_token": tok, "identifier": "asha@example.com", "password": "Secret123"}, follow_redirects=True)   # e-mail login
        self.assertIn(b"Dashboard", r.data)
        r = c.post("/logout", data={"csrf_token": H.csrf(c, "/dashboard")}, follow_redirects=True)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(c.get("/dashboard").status_code, 302)

    def test_password_is_hashed(self):
        import models as M
        H.register_and_login(self.app, "hashcheck", "Hash1234")
        db = M.connect(self.env["db_path"]); u = M.find_user(db, "hashcheck"); db.close()
        self.assertNotIn("Hash1234", u["password_hash"]); self.assertTrue(u["password_hash"].startswith(("pbkdf2", "scrypt")))

    def test_validation_and_duplicates(self):
        c = self.app.test_client(); tok = H.csrf(c)
        base = {"csrf_token": tok, "full_name": "Dup User", "username": "dupuser", "email": "dup@example.com", "password": "Secret123", "confirm_password": "Secret123"}
        c.post("/register", data=base)
        r = c.post("/register", data=base); self.assertIn(b"already", r.data)                                   # duplicate username / e-mail
        r = c.post("/register", data=dict(base, username="other1", email="o1@example.com", password="short", confirm_password="short")); self.assertIn(b"at least 8", r.data)
        r = c.post("/register", data=dict(base, username="other2", email="o2@example.com", confirm_password="Different1")); self.assertIn(b"do not match", r.data)
        r = c.post("/register", data=dict(base, username="x", email="bad")); self.assertIn(b"valid e-mail", r.data)

    def test_wrong_password(self):
        H.register_and_login(self.app, "wrongpw")
        c = self.app.test_client(); tok = H.csrf(c)
        r = c.post("/login", data={"csrf_token": tok, "identifier": "wrongpw", "password": "Nope12345"}); self.assertIn(b"Invalid", r.data)

    def test_protected_routes_and_csrf(self):
        c = self.app.test_client()
        for url in ("/dashboard", "/assessment", "/history", "/reports", "/models", "/datasets"):
            r = c.get(url); self.assertEqual(r.status_code, 302, url); self.assertIn("/login", r.headers["Location"])
        self.assertEqual(c.get("/api/locate?lat=1&lon=1").status_code, 401)
        r = c.post("/login", data={"identifier": "a", "password": "b"}); self.assertEqual(r.status_code, 400)       # missing CSRF token

    def test_open_redirect_is_blocked(self):
        H.register_and_login(self.app, "redir")
        c = self.app.test_client(); tok = H.csrf(c)
        r = c.post("/login?next=https://evil.example/", data={"csrf_token": tok, "identifier": "redir", "password": "Passw0rd!"})
        self.assertEqual(r.status_code, 302); self.assertNotIn("evil.example", r.headers["Location"])


if __name__ == "__main__":
    unittest.main()
