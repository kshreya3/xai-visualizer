const Api = {
  async meta() {
    const r = await fetch("/api/meta");
    return r.json();
  },
  async instances() {
    const r = await fetch("/api/instances");
    return r.json();
  },
  async instance(id) {
    const r = await fetch("/api/instance/" + id);
    if (!r.ok) throw new Error("instance request failed: " + r.status);
    return r.json();
  },
  async explain(params) {
    const r = await fetch("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    if (!r.ok) throw new Error("explain request failed: " + r.status);
    return r.json();
  },
};
