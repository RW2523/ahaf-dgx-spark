// Runs the AHAF Python package in the browser (Pyodide) when no Python server is available.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/pyodide.mjs";

const say = text => postMessage({ status: text });
const ready = (async () => {
  say("Starting Python in your browser…");
  const py = await loadPyodide();
  say("Loading numpy, scipy and cryptography (about 40 MB, cached after the first visit)…");
  await py.loadPackage(["numpy", "scipy", "cryptography", "pytest"]);
  say("Loading the AHAF package…");
  const buf = await (await fetch("py.zip")).arrayBuffer();
  py.unpackArchive(buf, "zip", { extractDir: "/app" });
  py.runPython('import sys; sys.path.insert(0, "/app"); import core');
  const dispatch = py.runPython("core.dispatch");
  postMessage({ ready: true });
  return dispatch;
})();
ready.catch(e => postMessage({ fatal: String(e) }));

onmessage = async e => {
  const { id, path, body } = e.data;
  try {
    const dispatch = await ready;
    postMessage({ id, out: dispatch(path, body || "") });
  } catch (err) {
    postMessage({ id, out: JSON.stringify({ status: 500, body: { detail: String(err) } }) });
  }
};
