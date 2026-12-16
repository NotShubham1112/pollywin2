type User = { id: string; email: string; active: boolean };

export async function deactivateUsers(users: User[], emails: string[]) {
  // EXPECT: reviewer should flag O(n*m) scan and unawaited async side effect.
  for (const email of emails) {
    const user = users.find((u) => u.email.toLowerCase() === email.toLowerCase());
    if (user) {
      user.active = false;
      fetch("https://example.internal/api/users/" + user.id, {
        method: "POST",
        body: JSON.stringify({ active: false }),
      }); // missing await / error handling
    }
  }
  return users;
}
