"""Drive the real app in headless Chromium and fail on anything the Node checks cannot see.

    python3 tools/browser.py            # every page, both themes, every figure control
    python3 tools/browser.py --code     # also run every code block and challenge solution in the lab

Needs:  pip install playwright && playwright install chromium

The app is served from a /ml-atlas/ subpath, as GitHub Pages would, so an absolute URL shows up as a 404.
Exits non-zero on console errors, failed requests, broken figures, NaN readouts, or code that raises.
"""
import argparse, functools, http.server, os, pathlib, sys, tempfile, threading, time

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Exercise every control on the page, open every <details>, and report what broke.
POKE = """async () => {
  const c = document.getElementById('content'), wait = (ms) => new Promise((r) => setTimeout(r, ms));
  let n = 0;
  const fire = (el, type) => { el.dispatchEvent(new Event(type, { bubbles: true })); n++; };
  for (const b of c.querySelectorAll('.controls button')) { b.click(); n++; await wait(15); }
  for (const i of c.querySelectorAll('.controls input[type=range]'))
    for (const v of [i.min, i.max]) { i.value = v; fire(i, 'input'); }
  for (const s of c.querySelectorAll('.controls select'))
    for (const o of s.options) { s.value = o.value; fire(s, 'change'); }
  for (const i of c.querySelectorAll('.controls input[type=checkbox]')) { i.click(); n++; }
  for (const d of c.querySelectorAll('details')) d.open = true;
  await wait(120);
  const problems = [];
  if (c.textContent.length < 100) problems.push('page is empty');
  for (const e of c.querySelectorAll('.math-err')) problems.push('KaTeX: ' + e.textContent);
  for (const e of c.querySelectorAll('.callout-label'))
    if (/^(Missing figure|Figure error)$/.test(e.textContent)) problems.push(e.parentElement.textContent);
  for (const r of c.querySelectorAll('.viz-readout'))
    if (/NaN|Infinity|undefined/.test(r.textContent)) problems.push('readout: ' + r.textContent);
  return { n, figures: c.querySelectorAll('.viz:not(.diagram)').length, problems };
}"""

SNIPPETS = """async (base) => {
  const { LESSONS, CHALLENGES } = await import(base + 'js/content/index.js');
  return LESSONS.flatMap((l) => [
    ...l.sections.filter((s) => s.t === 'code' && (s.lang || 'python') === 'python')
      .map((s, i) => [`${l.id} code block ${i + 1}`, s.code]),
    [`${l.id} challenge solution`, CHALLENGES[l.id].solution]]);
}"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", action="store_true", help="also run all Python in the lab (several minutes)")
    args = ap.parse_args()

    site = tempfile.mkdtemp()
    os.symlink(ROOT, os.path.join(site, "ml-atlas"))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=site))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/ml-atlas/"

    failures, here = [], ["boot"]
    fail = lambda msg: failures.append(f"{here[0]}: {msg}")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        page.on("console", lambda m: m.type == "error" and fail(m.text.split("\n")[0]))
        page.on("pageerror", lambda e: fail(str(e)))
        page.on("response", lambda r: r.status >= 400 and fail(f"{r.status} {r.url}"))
        page.goto(base)

        routes = ["/", "/about", "/library", "/glossary", "/paths"]
        routes += page.evaluate("MLAtlas.TRACKS.map((t) => '/track/' + t.id)")
        routes += page.evaluate("MLAtlas.LESSONS.map((l) => '/l/' + l.id)")
        events = figures = 0
        for theme in ("dark", "light"):
            if page.evaluate("document.documentElement.dataset.theme") != theme:
                page.click("#theme-toggle")
            for r in routes:
                here[0] = f"{theme} {r}"
                page.evaluate("(r) => { location.hash = r; }", r)
                page.wait_for_timeout(120)
                out = page.evaluate(POKE)
                events, figures = events + out["n"], figures + out["figures"]
                for msg in out["problems"]:
                    fail(msg)
        print(f"{len(routes)} pages x 2 themes, {figures // 2} figures per theme, {events} control events")

        if args.code:
            page.goto(base + "#/")
            page.reload()
            page.click("#ide-toggle")
            snippets, t0 = page.evaluate(SNIPPETS, base), time.time()
            for name, code in snippets:
                here[0] = name
                page.fill("#ide-editor", code)
                # click from inside the page: Python runs on the main thread and would stall a driver click
                page.evaluate("setTimeout(() => document.getElementById('ide-run').click())")
                page.wait_for_function("document.querySelector('#ide-output .ok, #ide-output .err')"
                                       " && !document.getElementById('ide-run').disabled", timeout=300_000)
                text = page.inner_text("#ide-output")
                # a teaching snippet may print FAIL on purpose; a reference solution may not
                if "[ok ·" not in text or ("FAIL" in text and name.endswith("solution")):
                    fail(text.strip()[-300:])
                page.evaluate("document.getElementById('ide-clear').click()")
            print(f"{len(snippets)} Python snippets run in the lab in {time.time() - t0:.0f} s")
        browser.close()

    for f in failures:
        print("FAIL", f)
    print(f"{len(failures)} failure(s)" if failures else "No errors.")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
