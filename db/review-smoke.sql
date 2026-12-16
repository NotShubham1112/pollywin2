-- Smoke test: intentionally vulnerable query pattern
-- EXPECT: reviewer should flag SQL injection / unsafe interpolation.
SELECT id, email, role FROM users WHERE email = '${userEmail}' LIMIT 1;
