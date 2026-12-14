"""One entry point: runs Task 2 (forecast) and Task 1 (insights), builds the printable
reports, then starts the dashboard application in the browser.

    python main.py            full run + start the app
    python main.py --no-app   run the analysis only
"""
import base64
import os
import re
import socket
import subprocess
import sys
import time
import webbrowser

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
CSS = """body{font-family:system-ui,'Segoe UI',Arial,sans-serif;color:#191919;margin:0;background:#f4f4f4}
main{max-width:860px;margin:24px auto;padding:36px 44px;background:#fff;line-height:1.5;font-size:14px}
h1{font-size:23px;margin:0 0 10px}h2{font-size:17px;margin:24px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}
table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}
th,td{padding:5px 9px;border-bottom:1px solid #e3e3e3;text-align:left}th{background:#f1f1f1}
img{width:100%}code{background:#f1f1f1;padding:1px 4px;border-radius:3px}
@media print{body{background:#fff}main{margin:0;padding:0;max-width:none;font-size:11.5px}}"""


def run(script: str) -> None:
    print(f"\n=== Running {script} ===", flush=True)
    env = dict(os.environ, FREMONT_NO_BROWSER="1", PYTHONUTF8="1")
    if subprocess.call([sys.executable, os.path.join(BASE, script)], cwd=BASE, env=env) != 0:
        sys.exit(f"\n{script} failed - see the message above.")


def md_to_html(md_name: str, title: str) -> str:
    """Markdown report -> self-contained, printable HTML (images embedded)."""
    import markdown
    text = open(os.path.join(OUT, md_name), encoding="utf-8").read()
    body = markdown.markdown(text, extensions=["tables"])

    def embed(m):
        path = os.path.join(OUT, m.group(1))
        if not os.path.exists(path):
            return m.group(0)
        b64 = base64.b64encode(open(path, "rb").read()).decode()
        return f'src="data:image/png;base64,{b64}"'
    body = re.sub(r'src="([^"]+\.png)"', embed, body)
    html_name = md_name.replace(".md", ".html")
    with open(os.path.join(OUT, html_name), "w", encoding="utf-8") as fh:
        fh.write(f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
                 f"<style>{CSS}</style></head><body><main>{body}</main></body></html>")
    return os.path.join(OUT, html_name)


def free_port(start: int = 8501) -> int:
    for port in range(start, start + 30):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


def start_app(fallback_html: str) -> None:
    port = free_port()
    url = f"http://localhost:{port}"
    cmd = [sys.executable, "-m", "streamlit", "run", os.path.join(BASE, "app.py"),
           "--server.port", str(port), "--server.headless", "true",
           "--browser.gatherUsageStats", "false"]
    try:
        proc = subprocess.Popen(cmd, cwd=BASE)
    except Exception as e:
        proc = None
        print("Could not start the app:", e)
    if proc is not None:
        for _ in range(60):                       # wait until the server answers
            if proc.poll() is not None:
                break
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    print(f"\nApplication is running at {url}\nPress Ctrl+C to stop it.", flush=True)
                    if os.environ.get("FREMONT_NO_BROWSER") != "1":
                        webbrowser.open(url)
                    try:
                        proc.wait()
                    except KeyboardInterrupt:
                        proc.terminate()
                    return
            time.sleep(1)
    print("\nThe dashboard did not start; opening the HTML reports instead.")
    webbrowser.open("file://" + fallback_html)


if __name__ == "__main__":
    run("fremont_forecast.py")        # Task 2 (also downloads the CSV if it is not here)
    run("fremont_insights.py")        # Task 1
    t1 = md_to_html("Task1_Insights_Report.md", "Fremont Bridge - Insights Report")
    md_to_html("Task2_Technical_Report.md", "Fremont Bridge - Forecast Technical Report")
    print("\nReports written to", OUT)
    if "--no-app" not in sys.argv:
        start_app(t1)
