// Interactive demo of the project page: nothing heavy is loaded until a scene is chosen (three.js, Spark, Rapier and the scene data
// of 29 to 57 MB come with demo_app.js).
(function () {
  const box = document.getElementById("demo-box");
  if (!box) return;
  const msg = box.querySelector(".demo-msg"), cover = box.querySelector(".demo-cover"), bar = document.getElementById("demo-bar"), btns = document.querySelectorAll("[data-demo-scene]");
  let api = null, busy = false;
  async function load(scene) {
    if (busy) return;
    busy = true; btns.forEach((b) => { b.disabled = true; if (b.dataset.demoScene === scene) b.classList.add("is-loading"); });
    try {
      if (!document.createElement("canvas").getContext("webgl2")) throw new Error("This demo needs WebGL 2.");
      if (api) { api.dispose(); api = null; cover.style.display = ""; box.querySelector(".demo-info").textContent = ""; }
      const app = await import("./demo_app.js");
      api = await app.start(box, "static/demo/" + scene + "/", (t) => { msg.textContent = t; });
      cover.style.display = "none"; bar.style.display = "";
      document.getElementById("demo-reset").onclick = () => api.reset();
      document.querySelectorAll("[data-demo-view]").forEach((b) => { b.onclick = () => api.view(+b.dataset.demoView); });
      document.querySelectorAll("#demo-bar [data-demo-scene]").forEach((b) => { b.style.display = b.dataset.demoScene === scene ? "none" : ""; });
    } catch (e) {
      console.error(e); msg.textContent = "The demo could not start: " + (e && e.message ? e.message : e);
      if (location.protocol === "file:") msg.textContent += " (open the page through a web server, not as a file)";
    }
    busy = false; btns.forEach((b) => { b.disabled = false; b.classList.remove("is-loading"); });
  }
  btns.forEach((b) => b.addEventListener("click", () => load(b.dataset.demoScene)));
  // The cover first shows two notes. Both have to be ticked and confirmed, then the three scene buttons appear
  // (?demo=<scene>&ok=1 skips the notes and starts that scene, for automated tests).
  const q = new URLSearchParams(location.search), checks = [...box.querySelectorAll(".demo-check")], confirm = box.querySelector(".demo-confirm"), panel = box.querySelector(".demo-checks"), scenes = box.querySelector(".demo-scenes");
  const accept = () => { panel.style.display = "none"; scenes.style.display = ""; };
  checks.forEach((c) => c.addEventListener("change", () => { confirm.disabled = !checks.every((x) => x.checked); }));
  confirm.addEventListener("click", accept);
  if (q.get("ok") === "1") { accept(); if (q.has("demo")) load(q.get("demo") || "room0"); }
})();
